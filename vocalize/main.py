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


async def _resolve(req: VoiceSettings) -> str:
    """Fail fast on a missing model or voice; return the voice name to use."""
    try:
        engine.resolve_model(req.model)
    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error))
    try:
        return await run_in_threadpool(
            tts_engines.resolve_voice, req.engine, req.voice
        )
    except tts_engines.UnsupportedVoiceError as error:
        raise HTTPException(status_code=422, detail=str(error))


async def _render(req: TTSRequest, voice: str, base: str) -> str:
    """Speak and convert one piece of text; scratch files start with ``base``."""
    # Stage 1 (TTS) is async I/O; stage 2 (conversion) is CPU/GPU-bound and
    # runs in a worker thread so it doesn't block the event loop.
    try:
        tts_path = await tts_engines.synthesize(
            req.engine, req.text, voice, req.tts_rate, f"{base}_tts"
        )
    except Exception as error:
        raise HTTPException(status_code=500, detail=f"Text-to-speech failed: {error}")
    try:
        return await run_in_threadpool(engine.convert, tts_path, f"{base}.wav", req)
    except Exception as error:
        raise HTTPException(status_code=500, detail=f"Conversion failed: {error}")


def _send(path: str, job: str, filename: str, media_type: str) -> FileResponse:
    return FileResponse(
        path,
        media_type=media_type,
        filename=filename,
        background=BackgroundTask(_cleanup, job),
    )


@app.post("/tts")
async def tts(req: TTSRequest):
    voice = await _resolve(req)
    job = uuid.uuid4().hex
    try:
        final = await _render(req, voice, str(TMP_DIR / job))
    except BaseException:
        _cleanup(job)
        raise
    ext = req.export_format
    return _send(final, job, f"{req.model}.{ext}", _MEDIA_TYPES[ext])


def _write_zip(zip_path: str, files: list, manifest: dict) -> None:
    # Audio barely compresses, so the files are only stored.
    with zipfile.ZipFile(zip_path, "w") as archive:
        for path, name in files:
            archive.write(path, name)
        archive.writestr("manifest.json", json.dumps(manifest, indent=2))


@app.post("/tts/batch")
async def tts_batch(req: BatchRequest):
    """Speak a script line by line and return it stitched into one file."""
    voice = await _resolve(req)
    job = uuid.uuid4().hex
    base = str(TMP_DIR / job)
    ext = req.export_format
    settings = req.model_dump(exclude={"lines", "output"})
    try:
        takes, line_files = [], []
        for number, line in enumerate(req.lines, 1):
            # Lines are always converted to WAV so stitching is lossless.
            single = TTSRequest(
                **{**settings, "export_format": "wav"},
                text=line.text,
                tts_rate=line.rate,
            )
            try:
                wav = await _render(single, voice, f"{base}_{number}")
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
            return _send(final, job, f"{req.model}.{ext}", _MEDIA_TYPES[ext])

        zip_path = f"{base}.zip"
        files = [(final, f"{req.model}.{ext}"), *line_files]
        manifest = {
            "file": f"{req.model}.{ext}",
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
        return _send(zip_path, job, f"{req.model}.zip", "application/zip")
    except HTTPException:
        _cleanup(job)
        raise
    except BaseException as error:
        _cleanup(job)
        if not isinstance(error, Exception):
            raise
        raise HTTPException(status_code=500, detail=f"Stitching failed: {error}")
