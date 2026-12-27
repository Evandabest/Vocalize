"""FastAPI service: POST text + a voice model name, get back an audio file.

The inference code in ``rvc/`` resolves model paths relative to the working
directory, so we chdir to the project root (and put it on sys.path) before any
rvc import happens.
"""

import json
import os
import sys
import uuid
import zipfile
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
from vocalize.stitch import stitch
from vocalize.schemas import (
    AddVoiceRequest,
    AddVoiceResponse,
    BatchRequest,
    TTSRequest,
    VoiceSettings,
)
from vocalize.voice_install import VoiceInstallError, install_voice

app = FastAPI(title="vocalize", summary="Text + voice model -> speech audio.")

_MEDIA_TYPES = {
    "wav": "audio/wav",
    "mp3": "audio/mpeg",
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


async def _resolve(req: VoiceSettings):
    """Fail fast on a bad model or voice; return (voice, fallback voice)."""
    try:
        engine.resolve_model(req.model)
    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error))
    try:
        voice = await run_in_threadpool(
            tts_engines.resolve_voice, req.engine, req.voice
        )
        if req.fallback_voice:
            tts_engines.resolve_voice("kokoro", req.fallback_voice)
    except tts_engines.UnsupportedVoiceError as error:
        raise HTTPException(status_code=422, detail=str(error))
    fallback = None
    if req.fallback and req.engine == "edge":
        fallback = req.fallback_voice or tts_engines.fallback_voice(req.voice)
    return voice, fallback


async def _convert(tts_path: str, base: str, req: VoiceSettings) -> str:
    # Conversion is CPU/GPU-bound, so it runs in a worker thread.
    try:
        return await run_in_threadpool(engine.convert, tts_path, f"{base}.wav", req)
    except Exception as error:
        raise HTTPException(status_code=500, detail=f"Conversion failed: {error}")


def _send(path: str, job: str, filename: str, media_type: str, used: str) -> FileResponse:
    return FileResponse(
        path,
        media_type=media_type,
        filename=filename,
        headers={"X-TTS-Engine": used},
        background=BackgroundTask(_cleanup, job),
    )


@app.post("/tts")
async def tts(req: TTSRequest):
    voice, fallback = await _resolve(req)
    job = uuid.uuid4().hex
    base = str(TMP_DIR / job)
    try:
        try:
            used, paths = await tts_engines.speak(
                req.engine, voice, [(req.text, req.tts_rate, f"{base}_tts")], fallback
            )
        except tts_engines.SpeechError as error:
            status = 503 if tts_engines.is_temporary(error) else 500
            raise HTTPException(status_code=status, detail=f"Text-to-speech failed: {error}")
        final = await _convert(paths[0], base, req)
    except BaseException:
        _cleanup(job)
        raise
    ext = req.export_format
    return _send(final, job, f"{req.model}.{ext}", _MEDIA_TYPES[ext], used)


def _write_zip(zip_path: str, files: list, manifest: dict) -> None:
    # Audio barely compresses, so the files are only stored.
    with zipfile.ZipFile(zip_path, "w") as archive:
        for path, name in files:
            archive.write(path, name)
        archive.writestr("manifest.json", json.dumps(manifest, indent=2))


@app.post("/tts/batch")
async def tts_batch(req: BatchRequest):
    """Speak a script line by line and return it stitched into one file."""
    voice, fallback = await _resolve(req)
    job = uuid.uuid4().hex
    base = str(TMP_DIR / job)
    ext = req.export_format
    # Lines are always converted to WAV so stitching is lossless.
    settings = req.model_copy(update={"export_format": "wav"})
    try:
        items = [
            (line.text, line.rate, f"{base}_{number}_tts")
            for number, line in enumerate(req.lines, 1)
        ]
        # Every line is spoken before any is converted, so a fallback is cheap.
        try:
            used, spoken = await tts_engines.speak(req.engine, voice, items, fallback)
        except tts_engines.SpeechError as error:
            detail = f"Line {error.number}: Text-to-speech failed: {error}"
            status = 503 if tts_engines.is_temporary(error) else 500
            raise HTTPException(status_code=status, detail=detail)

        takes, line_files = [], []
        for number, (line, tts_path) in enumerate(zip(req.lines, spoken), 1):
            try:
                wav = await _convert(tts_path, f"{base}_{number}", settings)
            except HTTPException as error:
                detail = f"Line {number}: {error.detail}"
                raise HTTPException(status_code=error.status_code, detail=detail)
            takes.append((wav, line.gap_after, line.max_pause))

            if req.output == "zip":
                if ext == "mp3":
                    wav = await run_in_threadpool(
                        engine.encode_mp3, wav, f"{base}_{number}.mp3"
                    )
                label = f"_{line.id}" if line.id else ""
                line_files.append((wav, f"lines/{number:03d}{label}.{ext}"))

        final = f"{base}.wav"
        spans = await run_in_threadpool(stitch, takes, final)
        if ext == "mp3":
            final = await run_in_threadpool(engine.encode_mp3, final, f"{base}.mp3")
        if req.output == "audio":
            return _send(final, job, f"{req.model}.{ext}", _MEDIA_TYPES[ext], used)

        zip_path = f"{base}.zip"
        files = [(final, f"{req.model}.{ext}"), *line_files]
        manifest = {
            "file": f"{req.model}.{ext}",
            "engine": used,
            "sample_rate": await run_in_threadpool(engine.sample_rate, final),
            "lines": [
                {
                    "id": line.id,
                    "file": name,
                    "start": round(start, 4),
                    "end": round(end, 4),
                }
                for line, (_, name), (start, end) in zip(req.lines, line_files, spans)
            ],
        }
        await run_in_threadpool(_write_zip, zip_path, files, manifest)
        return _send(zip_path, job, f"{req.model}.zip", "application/zip", used)
    except HTTPException:
        _cleanup(job)
        raise
    except BaseException as error:
        _cleanup(job)
        if not isinstance(error, Exception):
            raise
        raise HTTPException(status_code=500, detail=f"Stitching failed: {error}")
