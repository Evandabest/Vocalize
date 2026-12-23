"""FastAPI service: POST text + a voice model name, get back an audio file.

The inference code in ``rvc/`` resolves model paths relative to the working
directory, so we chdir to the project root (and put it on sys.path) before any
rvc import happens.
"""

import json
import os
import sys
import uuid
from functools import lru_cache

from vocalize.config import PROJECT_ROOT, TMP_DIR, VOICES_DIR

os.chdir(PROJECT_ROOT)
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fastapi import FastAPI, HTTPException
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from starlette.background import BackgroundTask

from vocalize import engine, tts as tts_engines
from vocalize.schemas import AddVoiceRequest, AddVoiceResponse, TTSRequest
from vocalize.voice_install import VoiceInstallError, install_voice

app = FastAPI(title="vocalize", summary="Text + voice model -> speech audio.")

_MEDIA_TYPES = {
    "wav": "audio/wav",
    "mp3": "audio/mpeg",
    "flac": "audio/flac",
    "ogg": "audio/ogg",
    "m4a": "audio/mp4",
}


def _cleanup(job: str) -> None:
    """Delete all scratch files for a request once the response is sent."""
    for path in TMP_DIR.glob(f"{job}*"):
        try:
            path.unlink()
        except OSError:
            pass


@lru_cache(maxsize=1)
def _tts_voice_names():
    """Edge-TTS voice shortnames, read once from the bundled voice list."""
    voices_file = PROJECT_ROOT / "rvc" / "lib" / "tools" / "tts_voices.json"
    with open(voices_file, "r", encoding="utf-8") as f:
        return sorted({v["ShortName"] for v in json.load(f)})


@app.get("/health")
def health():
    from rvc.configs.config import Config

    return {"status": "ok", "device": Config().device}


@app.get("/voices")
def voices():
    """List installed voice models and the base voices of each TTS engine."""
    models = sorted({p.stem for p in VOICES_DIR.rglob("*.pth")})
    return {
        "models": models,
        "tts_voices": _tts_voice_names(),
        "kokoro_voices": list(tts_engines.KOKORO_VOICES),
        "system_voices": list(tts_engines.system_voices()),
    }


@app.post("/voices", status_code=201, response_model=AddVoiceResponse)
async def add_voice(req: AddVoiceRequest):
    """Install a voice model from a Hugging Face ZIP download."""
    try:
        return await run_in_threadpool(install_voice, req.url, req.name)
    except VoiceInstallError as error:
        raise HTTPException(status_code=error.status_code, detail=str(error))


@app.post("/tts")
async def tts(req: TTSRequest):
    # Fail fast if the requested voice model isn't installed.
    try:
        engine.resolve_model(req.model)
    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error))
    try:
        voice = await run_in_threadpool(
            tts_engines.resolve_voice, req.engine, req.voice
        )
    except tts_engines.UnsupportedVoiceError as error:
        raise HTTPException(status_code=422, detail=str(error))

    job = uuid.uuid4().hex
    out_wav = str(TMP_DIR / f"{job}.wav")

    # Stage 1 (TTS) is async I/O; stage 2 (conversion) is CPU/GPU-bound and
    # runs in a worker thread so it doesn't block the event loop.
    try:
        tts_path = await tts_engines.synthesize(
            req.engine, req.text, voice, req.tts_rate, str(TMP_DIR / f"{job}_tts")
        )
    except Exception as error:
        _cleanup(job)
        raise HTTPException(status_code=500, detail=f"Text-to-speech failed: {error}")
    try:
        final = await run_in_threadpool(engine.convert, tts_path, out_wav, req)
    except Exception as error:
        _cleanup(job)
        raise HTTPException(status_code=500, detail=f"Conversion failed: {error}")

    ext = req.export_format.lower()
    return FileResponse(
        final,
        media_type=_MEDIA_TYPES.get(ext, "application/octet-stream"),
        filename=f"{req.model}.{ext}",
        background=BackgroundTask(_cleanup, job),
    )
