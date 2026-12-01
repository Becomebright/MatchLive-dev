"""Gemini / Vertex AI native TTS backend returning cached MP3 SpeechResult objects.

Drop-in `speech(text, voice, reference, model)` callback for `matchlive.app.tts.Voice`
when `commentary.voice.backend == "gemini_tts"`. Uses the verified `streamGenerateContent`
SSE endpoint returning 24 kHz 16-bit mono PCM, converts to MP3 via ffmpeg, and caches
under `paths.cache/<api.speech_cache>/` just like `APIClient.speech`.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import subprocess
import time
import wave
from pathlib import Path
from typing import Any, Mapping

import requests

from matchlive.common.api import NoAPIKey, SpeechResult, _write

PCM_RATE = 24000

GEMINI_STYLES: dict[str, str] = {
    "calm": "Calm football commentary, measured and reflective.",
    "lively": "Engaged live football commentary, conversational pace.",
    "rising": "Urgent football play-by-play, quick and connected.",
    "excited": "Full-voiced explosive football reaction, rounded emphasis and clear names.",
}


def _iter_sse_json(response: requests.Response):
    buffer = b""
    for chunk in response.iter_content(chunk_size=4096):
        buffer += chunk
        buffer = buffer.replace(b"\r\n", b"\n")
        while b"\n\n" in buffer:
            frame, buffer = buffer.split(b"\n\n", 1)
            data = b"\n".join(line[5:].strip() for line in frame.split(b"\n") if line.startswith(b"data:"))
            if data and data != b"[DONE]":
                yield json.loads(data)
    if buffer.strip():
        data = b"\n".join(line[5:].strip() for line in buffer.splitlines() if line.startswith(b"data:"))
        if data and data != b"[DONE]":
            yield json.loads(data)


def _pcm_to_mp3(pcm: bytes, text: str) -> bytes:
    if not pcm or len(pcm) % 2 != 0:
        raise ValueError("Empty or partial PCM audio from Gemini TTS")
    seconds = len(pcm) / (2 * PCM_RATE)
    if seconds > 0.6 * max(len(text.split()), 1) + 4.0:
        raise ValueError(f"{seconds:.1f} s of audio for {len(text.split())} words")
    wav_buf = io.BytesIO()
    with wave.open(wav_buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(PCM_RATE)
        w.writeframes(pcm)
    return subprocess.run(["ffmpeg", "-v", "error", "-i", "pipe:0", "-f", "mp3", "pipe:1"],
                          input=wav_buf.getvalue(), capture_output=True, check=True).stdout


class GeminiTTSClient:
    """Cached Gemini API / Vertex AI TTS client implementing `Voice`'s `speak` contract."""

    def __init__(self, voice_config: Mapping[str, Any], api_config: Mapping[str, Any], cache_dir: Path):
        self.voice_cfg = voice_config
        self.api_cfg = api_config
        self.provider = str(voice_config.get("provider", "gemini"))
        if self.provider not in ("gemini", "vertex"):
            raise ValueError(f"Unsupported gemini_tts provider: {self.provider!r}")
        self.speech_dir = cache_dir / api_config.get("speech_cache", "tts")
        self.speech_dir.mkdir(parents=True, exist_ok=True)

    def _endpoint_and_headers(self, model: str) -> tuple[str, dict[str, str]]:
        if self.provider == "gemini":
            env_name = str(self.voice_cfg.get("api_key_env", "GEMINI_API_KEY"))
            key = os.environ.get(env_name)
            if not key:
                raise NoAPIKey(f"Gemini TTS cache miss and environment variable {env_name} is not set")
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:streamGenerateContent?alt=sse"
            return url, {"x-goog-api-key": key, "Content-Type": "application/json"}
        project = self.voice_cfg.get("project") or os.environ.get("GOOGLE_CLOUD_PROJECT")
        if not project:
            raise NoAPIKey("Vertex Gemini TTS requires commentary.voice.project or GOOGLE_CLOUD_PROJECT")
        try:
            import google.auth
            from google.auth.transport.requests import Request
            creds, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/cloud-platform"],
                                           quota_project_id=project)
            creds.refresh(Request())
        except Exception as e:  # noqa: BLE001 — surface missing ADC as NoAPIKey for cache-only parity
            raise NoAPIKey(f"Vertex Gemini TTS credentials unavailable: {e}") from e
        location = str(self.voice_cfg.get("location", "global"))
        url = (f"https://aiplatform.googleapis.com/v1/projects/{project}/locations/{location}"
               f"/publishers/google/models/{model}:streamGenerateContent?alt=sse")
        return url, {"Authorization": f"Bearer {creds.token}", "x-goog-user-project": str(project),
                     "Content-Type": "application/json"}

    def speech(self, text: str, voice: str, reference: str, model: str) -> SpeechResult:
        style = GEMINI_STYLES.get(reference, reference) or GEMINI_STYLES["lively"]
        request = {"backend": "gemini_tts", "provider": self.provider, "model": model,
                   "voice": voice, "style": style, "text": text, "format": "mp3"}
        call_id = hashlib.sha256(json.dumps(request).encode()).hexdigest()[:16]
        path = self.speech_dir / f"{call_id}.mp3"
        meta = path.with_suffix(".json")
        if path.exists() and meta.exists():
            return SpeechResult(call_id, path, json.loads(meta.read_text())["latency"], cached=True)

        url, headers = self._endpoint_and_headers(model)
        payload = {
            "contents": [{"role": "user", "parts": [{"text": text, "speechMetadata": {"style": style}}]}],
            "generationConfig": {"responseModalities": ["AUDIO"], "speechConfig": {"voiceConfig": {"voice": voice}}},
        }
        max_attempts = max(1, int(self.voice_cfg.get("max_attempts", self.api_cfg.get("max_attempts", 3))))
        max_backoff = float(self.api_cfg.get("max_backoff", 60))
        timeout = float(self.voice_cfg.get("timeout", 60))

        t0 = time.perf_counter()
        pcm = bytearray()
        for attempt in range(max_attempts):
            pcm.clear()
            response = requests.post(url, headers=headers, json=payload, stream=True, timeout=(20, timeout))
            with response:
                if response.status_code in (429, 500, 502, 503, 504) and attempt + 1 < max_attempts:
                    time.sleep(min(2.0 * 2 ** attempt, max_backoff))
                    continue
                response.raise_for_status()
                for message in _iter_sse_json(response):
                    for cand in message.get("candidates", []):
                        for part in cand.get("content", {}).get("parts", []):
                            inline = part.get("inlineData", {})
                            mime = str(inline.get("mimeType", "")).lower()
                            if not mime.startswith(("audio/l16", "audio/pcm")):
                                continue
                            chunk = base64.b64decode(inline["data"], validate=True)
                            if chunk[:4] == b"RIFF":
                                raise ValueError("Unexpected RIFF header in raw PCM stream")
                            pcm.extend(chunk)
                break

        mp3 = _pcm_to_mp3(bytes(pcm), text)
        latency = time.perf_counter() - t0
        _write(path, mp3)
        _write(meta, json.dumps({"latency": latency, "model": model, "voice": voice,
                                 "backend": "gemini_tts", "provider": self.provider}).encode())
        return SpeechResult(call_id, path, latency, cached=False)
