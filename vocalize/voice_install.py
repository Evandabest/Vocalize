"""Download and atomically install a voice from a Hugging Face ZIP archive."""

import os
import re
import shutil
import stat
import tempfile
import threading
import zipfile
from pathlib import Path, PurePosixPath
from urllib.parse import urldefrag, urljoin, urlsplit

import requests

from vocalize.config import VOICES_DIR

MAX_DOWNLOAD_BYTES = 1024 ** 3
MAX_EXTRACTED_BYTES = 2 * 1024 ** 3
MAX_FILES = 1000
_install_lock = threading.Lock()
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,99}")


class VoiceInstallError(Exception):
    def __init__(self, status_code: int, detail: str):
        super().__init__(detail)
        self.status_code = status_code


def _validate_url(url: str, *, redirect: bool = False) -> str:
    try:
        url = urldefrag(url)[0]
        parsed = urlsplit(url)
        host = parsed.hostname or ""
        allowed = host == "huggingface.co" or host.endswith(".huggingface.co")
        if redirect:
            allowed = allowed or host == "hf.co" or host.endswith(".hf.co")
        if (parsed.scheme != "https" or not allowed or parsed.username
                or parsed.password or parsed.port not in (None, 443)):
            raise ValueError
    except ValueError:
        raise VoiceInstallError(400, "Use an HTTPS huggingface.co download URL; redirects must stay on Hugging Face hosts.")
    return url


def _download(url: str, destination: Path) -> None:
    url = _validate_url(url)
    try:
        with requests.Session() as session:
            for _ in range(6):
                with session.get(url, stream=True, timeout=(10, 60), allow_redirects=False) as response:
                    if response.status_code in (301, 302, 303, 307, 308):
                        location = response.headers.get("Location")
                        if not location:
                            raise VoiceInstallError(502, "Download redirect has no location.")
                        url = _validate_url(urljoin(url, location), redirect=True)
                        continue
                    response.raise_for_status()
                    total = 0
                    with destination.open("wb") as output:
                        for chunk in response.iter_content(chunk_size=1024 * 1024):
                            total += len(chunk)
                            if total > MAX_DOWNLOAD_BYTES:
                                raise VoiceInstallError(413, "Voice download exceeds the 1 GiB limit.")
                            output.write(chunk)
                    return
            raise VoiceInstallError(502, "Too many download redirects.")
    except requests.RequestException as error:
        raise VoiceInstallError(502, "Could not download the voice archive from Hugging Face.") from error


def install_voice(url: str, name: str | None = None) -> dict:
    """Stage files privately, then publish a complete model directory in one rename."""
    _validate_url(url)
    VOICES_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".voice-install-", dir=VOICES_DIR.parent) as scratch:
        staging = Path(scratch)
        archive_path = staging / "download.zip"
        _download(url, archive_path)
        try:
            with zipfile.ZipFile(archive_path) as archive:
                entries = archive.infolist()
                if len(entries) > MAX_FILES or sum(e.file_size for e in entries) > MAX_EXTRACTED_BYTES:
                    raise VoiceInstallError(413, "Voice archive exceeds the 1000-file or 2 GiB unpacked limit.")
                for entry in entries:
                    path = PurePosixPath(entry.filename)
                    if (path.is_absolute() or ".." in path.parts or "\\" in entry.filename
                            or stat.S_ISLNK(entry.external_attr >> 16)):
                        raise VoiceInstallError(400, "Voice archive contains unsafe paths or symbolic links.")
                files = [e for e in entries if not e.is_dir() and "__MACOSX" not in PurePosixPath(e.filename).parts]
                models = [e for e in files if Path(e.filename).suffix.lower() == ".pth"]
                indexes = [e for e in files if Path(e.filename).suffix.lower() == ".index"]
                if len(models) != 1 or len(indexes) > 1:
                    raise VoiceInstallError(400, "Archive must contain exactly one .pth model and at most one .index file.")
                model = name if name is not None else Path(models[0].filename).stem
                if not _NAME.fullmatch(model):
                    raise VoiceInstallError(400, "Model name must be 1–100 letters, digits, underscores or hyphens, starting with a letter or digit. Supply 'name' to rename it.")
                # Use temporary suffixes so /voices cannot discover incomplete models.
                payload = staging / "payload"
                payload.mkdir()
                for entry, suffix in [(models[0], ".pth")] + [(e, ".index") for e in indexes]:
                    if entry.file_size == 0:
                        raise VoiceInstallError(400, "Model and index files must not be empty.")
                    with archive.open(entry) as source, (payload / f"{model}{suffix}.part").open("wb") as target:
                        shutil.copyfileobj(source, target)
        except (zipfile.BadZipFile, RuntimeError, NotImplementedError, EOFError) as error:
            raise VoiceInstallError(400, "Download must be a valid, unencrypted ZIP archive.") from error

        with _install_lock:
            target = VOICES_DIR / model
            if target.exists() or any(VOICES_DIR.rglob(f"{model}.pth")):
                raise VoiceInstallError(409, f"Voice '{model}' is already installed.")
            # Staging is outside the voices tree and on the same filesystem.
            for part in payload.iterdir():
                part.rename(part.with_suffix(""))
            try:
                os.rename(payload, target)
            except FileExistsError as error:
                raise VoiceInstallError(409, f"Voice '{model}' is already installed.") from error
        return {"model": model, "has_index": bool(indexes)}
