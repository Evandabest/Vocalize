"""Stage 1 engines: render neutral speech from text, before voice conversion.

Three engines share one entry point, :func:`synthesize`:

  - ``edge``   Microsoft Edge-TTS (online)
  - ``kokoro`` Kokoro-82M (local model)
  - ``system`` the host's built-in voices (local; macOS only for now)

``tts_rate`` is a percent delta for every engine. Kokoro and the system engine
have no useful equivalent of -100%, so they clamp at :data:`MIN_LOCAL_RATE`.
"""

import json
import logging
import re
import subprocess
import sys
import threading
from functools import lru_cache
from pathlib import Path

import edge_tts
from fastapi.concurrency import run_in_threadpool

KOKORO_REPO = "hexgrad/Kokoro-82M"

# The first letter of a voice name is its Kokoro language code. Japanese (j) and
# Mandarin (z) voices are left out: they need extra misaki dependencies.
KOKORO_VOICES = (
    "af_alloy", "af_aoede", "af_bella", "af_heart", "af_jessica", "af_kore",
    "af_nicole", "af_nova", "af_river", "af_sarah", "af_sky",
    "am_adam", "am_echo", "am_eric", "am_fenrir", "am_liam", "am_michael",
    "am_onyx", "am_puck", "am_santa",
    "bf_alice", "bf_emma", "bf_isabella", "bf_lily",
    "bm_daniel", "bm_fable", "bm_george", "bm_lewis",
    "ef_dora", "em_alex", "em_santa",
    "ff_siwis",
    "hf_alpha", "hf_beta", "hm_omega", "hm_psi",
    "if_sara", "im_nicola",
    "pf_dora", "pm_alex", "pm_santa",
)

MIN_LOCAL_RATE = -50
_SAY_DEFAULT_WPM = 175
_SAY_LINE = re.compile(r"^(.+?)\s+[a-z]{2,3}[_-]\w+\s+#")
# Retries after Edge-TTS closes a connection before sending audio. The library
# waits 1, 2, 4 then 8 seconds between attempts.
_EDGE_RETRIES = 4

_EDGE_VOICES_FILE = (
    Path(__file__).resolve().parent.parent / "rvc" / "lib" / "tools" / "tts_voices.json"
)
# Kokoro stand-in for an Edge voice, by locale (or language) and gender.
_FALLBACKS = {
    "en-GB": {"Female": "bf_emma", "Male": "bm_george"},
    "en": {"Female": "af_heart", "Male": "am_michael"},
    "es": {"Female": "ef_dora", "Male": "em_alex"},
    "fr": {"Female": "ff_siwis"},
    "hi": {"Female": "hf_alpha", "Male": "hm_omega"},
    "it": {"Female": "if_sara", "Male": "im_nicola"},
    "pt": {"Female": "pf_dora", "Male": "pm_alex"},
}

_log = logging.getLogger("uvicorn.error")
_kokoro_model = None
_kokoro_pipelines = {}
_kokoro_lock = threading.Lock()


class UnsupportedVoiceError(ValueError):
    """The requested voice or engine is not available on this server."""


class SpeechError(RuntimeError):
    """Text-to-speech failed on one item; ``number`` counts from 1."""

    def __init__(self, number: int, message: str):
        super().__init__(message)
        self.number = number


@lru_cache(maxsize=1)
def _edge_genders() -> dict:
    with open(_EDGE_VOICES_FILE, "r", encoding="utf-8") as f:
        return {v["ShortName"]: v["Gender"] for v in json.load(f)}


def fallback_voice(edge_voice: str):
    """The Kokoro voice closest to an Edge voice, or None if there is none."""
    gender = _edge_genders().get(edge_voice)
    parts = edge_voice.split("-")
    choices = _FALLBACKS.get("-".join(parts[:2])) or _FALLBACKS.get(parts[0], {})
    return choices.get(gender)


def system_voices() -> tuple:
    """Names of the installed macOS voices; empty on other platforms."""
    if sys.platform != "darwin":
        return ()
    result = subprocess.run(
        ["say", "-v", "?"], capture_output=True, text=True, check=True
    )
    matches = (_SAY_LINE.match(line) for line in result.stdout.splitlines())
    return tuple(sorted({m.group(1) for m in matches if m}))


def resolve_voice(engine: str, voice: str) -> str:
    """Return the voice name to synthesize with, before doing any work.

    Raises UnsupportedVoiceError for a bad voice. Edge-TTS rejects unknown
    voices itself. ``say`` silently falls back to another voice, so system names
    must be checked here.
    """
    if engine == "kokoro" and voice not in KOKORO_VOICES:
        raise UnsupportedVoiceError(f"Unknown Kokoro voice '{voice}'.")
    if engine == "system":
        if sys.platform != "darwin":
            raise UnsupportedVoiceError("The system engine is only supported on macOS.")
        installed = system_voices()
        if voice in installed:
            return voice
        # macOS lists some voices as "Name (Language (Region))" and does not do
        # so consistently, so also accept the bare name when it is unambiguous.
        matches = [name for name in installed if name.startswith(f"{voice} (")]
        if len(matches) != 1:
            raise UnsupportedVoiceError(f"Unknown system voice '{voice}'.")
        return matches[0]
    return voice


async def synthesize(engine: str, text: str, voice: str, rate: int, out_base: str) -> str:
    """Render text to ``<out_base>.<ext>`` and return that path."""
    if engine == "edge":
        out_path = f"{out_base}.mp3"
        rate_str = f"+{rate}%" if rate >= 0 else f"{rate}%"
        speech = edge_tts.Communicate(
            text, voice, rate=rate_str, max_retries=_EDGE_RETRIES
        )
        await speech.save(out_path)
        return out_path

    render = {"kokoro": _kokoro, "system": _say}[engine]
    out_path = f"{out_base}.wav"
    speed = 1 + max(rate, MIN_LOCAL_RATE) / 100
    await run_in_threadpool(render, text, voice, speed, out_path)
    return out_path


def is_temporary(error: SpeechError) -> bool:
    """Whether the same request may succeed if it is sent again later."""
    cause = error.__cause__
    # Close code 1007 (invalid data) is what an unknown voice gets.
    return (
        type(cause).__name__ == "ConnectionClosedBeforeAudio"
        and cause.close_code != 1007
    )


async def speak(engine: str, voice: str, items: list, fallback: str = None):
    """Render ``items``, a list of (text, rate, out_base), in one voice.

    If Edge-TTS fails and ``fallback`` names a Kokoro voice, every item is
    rendered again with Kokoro, so one request never mixes two speakers.
    Returns (engine used, paths).
    """

    async def render(engine, voice):
        paths = []
        for number, (text, rate, out_base) in enumerate(items, 1):
            try:
                paths.append(await synthesize(engine, text, voice, rate, out_base))
            except Exception as error:
                raise SpeechError(number, str(error)) from error
        return paths

    try:
        return engine, await render(engine, voice)
    except SpeechError as error:
        if engine != "edge" or not fallback:
            raise
        _log.warning("Edge-TTS failed (%s); using Kokoro voice %s.", error, fallback)
        try:
            return "kokoro", await render("kokoro", fallback)
        except SpeechError as second:
            raise SpeechError(
                second.number, f"Edge: {error}; Kokoro fallback: {second}"
            ) from second


def _say(text: str, voice: str, speed: float, out_path: str) -> None:
    # Text goes through stdin so a leading "-" is never parsed as an option.
    subprocess.run(
        [
            "say", "-v", voice, "-r", str(round(_SAY_DEFAULT_WPM * speed)),
            "-o", out_path, "--data-format=LEI16@24000", "-f", "-",
        ],
        input=text, text=True, check=True, capture_output=True,
    )


def _kokoro(text: str, voice: str, speed: float, out_path: str) -> None:
    # Imported here so the service starts without loading Kokoro.
    global _kokoro_model
    import numpy as np
    import soundfile as sf
    from kokoro import KModel, KPipeline

    with _kokoro_lock:
        # CPU is fast enough for an 82M model and avoids unsupported MPS ops.
        if _kokoro_model is None:
            _kokoro_model = KModel(repo_id=KOKORO_REPO).to("cpu").eval()
        lang = voice[0]
        if lang not in _kokoro_pipelines:
            _kokoro_pipelines[lang] = KPipeline(
                lang_code=lang, repo_id=KOKORO_REPO, model=_kokoro_model
            )
        chunks = [
            result.audio.numpy()
            for result in _kokoro_pipelines[lang](text, voice=voice, speed=speed)
            if result.audio is not None
        ]
    if not chunks:
        raise RuntimeError("Kokoro produced no audio for this text.")
    sf.write(out_path, np.concatenate(chunks), 24000)
