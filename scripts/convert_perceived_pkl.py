"""Convert a live run's perceived_half<h>.pkl (written by run_live before the JSON format) to
perceived_half<h>.json (common.cache.save_perceived), which every reader now uses.

    python scripts/convert_perceived_pkl.py outputs/live/*/full_2xl_window_v5

The pickles are read with an unpickler that only builds Track records and plain containers, so
a file that tries anything else is refused rather than run. The .pkl files are left in place.
"""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path

from matchlive.common.cache import load_perceived, save_perceived
from matchlive.common.types import Track


class TrackUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) == ("matchlive.common.types", "Track"):
            return Track
        raise pickle.UnpicklingError(f"refusing to load {module}.{name}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dirs", nargs="+", type=Path, help="live run directories (outputs/live/<match>/<run>)")
    args = ap.parse_args()
    for run_dir in args.run_dirs:
        for pkl in sorted(run_dir.glob("perceived_half*.pkl")):
            with open(pkl, "rb") as f:
                perceived = TrackUnpickler(f).load()
            out = pkl.with_suffix(".json")
            save_perceived(out, perceived)
            assert load_perceived(out) == perceived, f"{out} does not read back as {pkl}"
            print(f"{pkl} -> {out} ({len(perceived)} frames)")


if __name__ == "__main__":
    main()
