"""Run the streaming-QA benchmark on one match (DESIGN.md §10 phase 5).

    python scripts/run_qa.py --match "2016-09-16 - 22-00 Chelsea 1 - 2 Liverpool" [--run full] [--mode tools]

Each question is asked at its benchmark timestamp, turned into match time (half, second) through the
match's offset table (DESIGN.md §4), and answered from what the live run (scripts/run_live.py,
outputs/live/<match>/<run>/) knew at that moment: memory as known by then, perception and video up
to then. The model sees the question and its options and nothing else from the benchmark (its match
key carries the final score).

Modes: tools and dump_log (qa.mode), and the ablation baselines (docs/results.md §17), one call each
with the squads: blind (nothing else), video (the last qa.current_view s of raw frames), events (the
analyzer's raw output: the event log of a run made with loop.consistency=false, without status tags).
--model swaps the QA model only; the live run's analyzer and arbiter stay what they were.

Writes outputs/qa/<match>/<run>/<mode>[_<tag>][_<model>].jsonl, one line per question, and prints accuracy per
subcategory with the predicted-letter distribution and the always-"A" baseline (dim1's answers
lean to A by construction, docs.md §8).
"""

from __future__ import annotations

import argparse
import json
import pickle
import re
import tempfile
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from matchlive.app.qa import (BLIND_INSTRUCTIONS, EVENTS_INSTRUCTIONS, VIDEO_INSTRUCTIONS,
                             QAAgent, events_tools_instructions, question_text)
from matchlive.common.api import APIClient, NoAPIKey
from matchlive.common.benchmark import load_questions
from matchlive.common.config import REPO_ROOT, load_config, run_overrides
from matchlive.common.match import Match
from matchlive.events.analyzer import clock
from matchlive.memory.store import MatchMemory
from matchlive.runtime.qa_tools import QATools, minute_phrase


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--match", required=True)
    ap.add_argument("--config", default="configs/default.yaml", help="configuration file")
    ap.add_argument("--benchmark-match", help="v2 dataset match_key, e.g. game1 (not the runtime folder name)")
    ap.add_argument("--dataset-id", help="dataset namespace stored with each result sample ID")
    ap.add_argument("--cache-only", action="store_true", help="stop on a cache miss even if credentials exist")
    ap.add_argument("--run", default="full", help="live run name (scripts/run_live.py --name)")
    ap.add_argument("--mode", default=None, choices=["tools", "dump_log", "blind", "video", "events", "events_tools"],
                    help="tools | dump_log (default: qa.mode) | blind | video | events | events_tools")
    ap.add_argument("--model", default=None, help="the QA model (qa.api.model); appended to the result file's name")
    ap.add_argument("--benchmark", default="dataset/streamingqa/part1/benchmark-0926.jsonl",
                    help="a JSONL of both matches' questions (with match_key), or a folder of per-match files named "
                         "after the match (a metadata row, then the questions)")
    ap.add_argument("--tag", default="", help="appended to the result file's name (e.g. the benchmark version)")
    ap.add_argument("--workers", type=int, default=8, help="questions answered at once")
    ap.add_argument("--limit", type=int, default=None, help="only the first N questions (a smoke test)")
    ap.add_argument("--half", type=int, default=None,
                    help="only the questions asked in this half; the first half can be answered while the live "
                         "run is still playing the second (memory as known by a first-half question is complete)")
    args = ap.parse_args()
    if args.dataset_id and (not re.fullmatch(r"[A-Za-z0-9_-]+", args.dataset_id)):
        ap.error("--dataset-id must contain only letters, numbers, underscores and hyphens")
    if args.workers < 1 or (args.limit is not None and args.limit < 1):
        ap.error("--workers and --limit must be positive")

    run_dir = load_config(args.config)["paths"]["outputs"] / "live" / args.match / args.run
    # The run's own settings (e.g. loop.cascade off decides how memory is read).
    config = load_config(args.config, overrides=run_overrides(run_dir) + ([f"qa.api.model={args.model}"] if args.model else []))
    mode = args.mode or config["qa"]["mode"]
    # The events baseline is the analyzer's output unchecked: every candidate its own entry.
    assert mode not in ("events", "events_tools") or not config["loop"]["consistency"], \
        "events and events_tools read a loop.consistency=false run"
    match = Match(config, args.match)
    bench = REPO_ROOT / args.benchmark
    questions = load_questions(bench, args.benchmark_match or match.metadata["match_key"],
                               dataset_id=args.dataset_id, match_time=match.match_time)
    rows = [(q["line"], q) for q in questions if args.half in (None, q["half"])][:args.limit]
    if not rows or any(q["correct_choice"] is None for _, q in rows):
        raise ValueError("scored QA requires a nonempty selection with reference answers")
    # Keep datasets and partial runs separate; refuse to overwrite an existing result.
    namespace = args.dataset_id or (bench.stem if bench.suffix == ".json" else "")
    name = mode + (f"_{args.tag}" if args.tag else "") + (f"_{args.model}" if args.model else "") \
        + (f"_{namespace}" if namespace else "") \
        + (f"_half{args.half}" if args.half else "") \
        + (f"_first{args.limit}" if args.limit else "")
    out_path = config["paths"]["outputs"] / "qa" / args.match / args.run / f"{name}.jsonl"
    if out_path.exists():
        raise FileExistsError(f"result already exists; use a new --tag: {out_path}")
    # Read from a copy of the complete lines: the live run may still be appending to the log.
    lines = open(run_dir / "ops.jsonl").read().split("\n")[:-1]
    snapshot = Path(tempfile.mkdtemp()) / "ops.jsonl"
    snapshot.write_text("".join(line + "\n" for line in lines))
    mem = MatchMemory(match.prematch["players"], log_path=snapshot, cascade=config["loop"]["cascade"])
    perceived = {h: pickle.load(open(run_dir / f"perceived_half{h}.pkl", "rb"))
                 for h in (1, 2) if (run_dir / f"perceived_half{h}.pkl").exists()}
    sources = {f"obs:{r['call_id']}#{i}": {"window": r["window"], "candidate": c}
               for r in map(json.loads, open(run_dir / "windows.jsonl")) for i, c in enumerate(r.get("candidates", []))}
    tools = QATools(config, match, mem, perceived, sources)
    api_config = {**config["api"], **config["qa"]["api"]}
    if args.cache_only:
        # A nonexistent endpoint file makes a miss raise NoAPIKey, without reading credentials.
        endpoint = Path(tempfile.mkdtemp()) / "no-endpoints.yaml"
        api_config["endpoint"] = str(endpoint)
    client = APIClient(api_config, config["paths"]["cache"])
    agent = QAAgent(config["qa"], lambda parts: client.generate(parts, json_output=True))

    teams, kits = match.prematch["teams"], match.prematch["jersey_colors"]
    match_text = (f"The match: {teams['home']} (home, {kits['home'][0]} kit) vs {teams['away']} "
                  f"(away, {kits['away'][0]} kit).")

    def ask(item):
        i, q = item
        now = (q["half"], q["second"])
        text = question_text(q["question"], q["options"],
                             f"half {now[0]}, {clock(now[1])} ({minute_phrase(*now)})", match_text)
        letters = [o.split(".")[0] for o in q["options"]]
        try:
            if mode == "tools":
                a = agent.answer(text, letters, lambda tool, targs: tools.call(now, tool, targs))
            elif mode == "events_tools":
                a = agent.answer(text, letters, lambda tool, targs: tools.call(
                    now, tool, targs, allowed=("get_frames", "get_event_evidence", "get_current_view"), status=False),
                    context=tools.dump_log(now, status=False),
                    instructions_for=lambda r: events_tools_instructions(config["qa"], r))
            elif mode == "dump_log":
                a = agent.answer_from_log(text, letters, tools.dump_log(now))
            elif mode == "events":
                a = agent.answer_once([EVENTS_INSTRUCTIONS, tools.dump_log(now, status=False), text], letters)
            elif mode == "video":
                a = agent.answer_once([VIDEO_INSTRUCTIONS.format(seconds=config["qa"]["current_view"]),
                                       tools.squads(), *tools.raw_view(now), text], letters)
            else:   # blind: the squads only — what the question and options alone give away
                a = agent.answer_once([BLIND_INSTRUCTIONS, tools.squads(), text], letters)
            out = {"choice": a.choice, "calls": a.calls, "latency": a.latency, "tools": a.tools}
        except NoAPIKey:
            raise
        except Exception as e:  # noqa: BLE001 — out of API retries: the question goes unanswered
            out = {"choice": None, "error": f"{type(e).__name__}: {e}"}
        return {"line": i, "sample_id": q["sample_id"], "half": now[0], "second": now[1],
                "category": q["category"], "subcategory": q["subcategory"], "question": q["question"],
                "game_time": q["game_time"], "correct": q["correct_choice"], **out}

    t0 = time.time()
    with ThreadPoolExecutor(args.workers) as pool:
        results = []
        for n, r in enumerate(pool.map(ask, rows), 1):
            results.append(r)
            if n % 50 == 0:
                print(f"{n}/{len(rows)} answered, {time.time() - t0:.0f} s", flush=True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "x") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")

    print(out_path)
    by = defaultdict(list)
    for r in results:
        by[f"{r['category']}/{r['subcategory']}"].append(r)
    print(f"{'subcategory':32s} {'n':>4s} {'acc':>6s} {'always A':>9s}  predicted letters")
    for key, rs in sorted(by.items()) + [("all", results)]:
        acc = sum(r["choice"] == r["correct"] for r in rs) / len(rs)
        base = sum(r["correct"] == "A" for r in rs) / len(rs)
        print(f"{key:32s} {len(rs):4d} {acc:6.3f} {base:9.3f}  {dict(Counter(r['choice'] for r in rs))}")
    errors = sum("error" in r for r in results)
    calls = [r["calls"] for r in results if "calls" in r]
    print(f"unanswered {sum(r['choice'] is None for r in results)} (API errors {errors}); "
          f"calls per question {sum(calls) / max(len(calls), 1):.2f}; tools used "
          f"{dict(Counter(t for r in results for t in r.get('tools', [])).most_common())}")


if __name__ == "__main__":
    main()
