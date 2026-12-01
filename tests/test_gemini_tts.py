"""Gemini TTS backend caches synthesized MP3s and leaves drama-3 default untouched."""

import base64
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from matchlive.app.tts import Voice
from matchlive.common.api import NoAPIKey
from matchlive.common.config import load_config
from matchlive.common.speech import GEMINI_STYLES, GeminiTTSClient, PCM_RATE


def test_default_voice_keeps_drama3_reference_paths(monkeypatch):
    cfg = load_config()["commentary"]["voice"]
    assert cfg["backend"] == "drama3"
    calls = []
    monkeypatch.setattr("matchlive.app.tts.audio_duration", lambda p: 1.5)
    voice = Voice(cfg, lambda *args: calls.append(args) or SimpleNamespace(path=Path("x.mp3"), latency=0.1))
    utterance = voice.say("Good save!", "excited")
    assert utterance.duration == 1.5
    assert calls == [("Good save!", "default", "checkpoints/tts/fenrir_excited", "fishaudio/drama-3")]


def test_gemini_tts_voice_uses_energy_style_and_caches_mp3(monkeypatch, tmp_path):
    monkeypatch.setenv("GEMINI_API_KEY", "test-placeholder")
    monkeypatch.setattr("matchlive.common.speech._pcm_to_mp3", lambda pcm, text: b"ID3-fake-mp3:" + bytes([len(pcm) > 0]))
    monkeypatch.setattr("matchlive.app.tts.audio_duration", lambda p: 1.2)

    posts = []
    pcm_chunk = b"\x00\x01" * (PCM_RATE // 4)  # 0.25 s of 24 kHz mono s16le PCM
    sse_payload = ("data: " + json.dumps({
        "candidates": [{"content": {"parts": [{"inlineData": {
            "mimeType": "audio/L16;codec=pcm;rate=24000",
            "data": base64.b64encode(pcm_chunk).decode(),
        }}]}}]
    }) + "\n\n").encode()

    class _Resp:
        status_code = 200

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def raise_for_status(self):
            pass

        def iter_content(self, chunk_size=4096):
            yield sse_payload

    def fake_post(url, headers, json, stream, timeout):
        posts.append((url, headers, json))
        return _Resp()

    monkeypatch.setitem(sys.modules, "requests", SimpleNamespace(post=fake_post))

    voice_cfg = {"backend": "gemini_tts", "provider": "gemini", "model": "gemini-3.8-flash-tts",
                 "voice": "Alnilam", "tones": {"excited": "checkpoints/tts/fenrir_excited"}}
    client = GeminiTTSClient(voice_cfg, {"speech_cache": "tts"}, tmp_path)
    voice = Voice(voice_cfg, client.speech)

    first = voice.say("He shoots!", "excited")
    assert len(posts) == 1
    url, headers, body = posts[0]
    assert "gemini-3.8-flash-tts:streamGenerateContent?alt=sse" in url
    assert headers["x-goog-api-key"] == "test-placeholder"
    assert body["contents"][0]["parts"][0]["speechMetadata"]["style"] == GEMINI_STYLES["excited"]
    assert body["generationConfig"]["speechConfig"]["voiceConfig"]["voice"] == "Alnilam"
    assert first.path.exists() and first.path.with_suffix(".json").exists()

    # Second identical call must replay from cache without hitting the network or needing a key.
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    second = voice.say("He shoots!", "excited")
    assert len(posts) == 1 and second.path == first.path

    # A new uncached phrase without credentials must raise NoAPIKey loudly.
    with pytest.raises(NoAPIKey):
        voice.say("Different line.", "calm")
