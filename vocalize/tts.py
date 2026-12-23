"""Stage 1 engines: render neutral speech from text, before voice conversion.

Three engines share one entry point, :func:`synthesize`:

  - ``edge``   Microsoft Edge-TTS (online)
  - ``kokoro`` Kokoro-82M (local model)
  - ``system`` the host's built-in voices (local; macOS only for now)

``tts_rate`` is a percent delta for every engine. Kokoro and the system engine
have no useful equivalent of -100%, so they clamp at :data:`MIN_LOCAL_RATE`.
"""

import re
import subprocess
import sys
import threading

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

_kokoro_model = None
_kokoro_pipelines = {}
_kokoro_lock = threading.Lock()


class UnsupportedVoiceError(ValueError):
    """The requested voice or engine is not available on this server."""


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
        await edge_tts.Communicate(text, voice, rate=rate_str).save(out_path)
        return out_path

    render = {"kokoro": _kokoro, "system": _say}[engine]
    out_path = f"{out_base}.wav"
    speed = 1 + max(rate, MIN_LOCAL_RATE) / 100
    await run_in_threadpool(render, text, voice, speed, out_path)
    return out_path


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
