"""Download the support models the inference engine needs.

These are NOT the voice models (you supply those in voices/). They are the
shared building blocks every conversion uses:

  - the ContentVec speaker embedder (transformers format)
  - the RMVPE pitch predictor (default f0 method)

Each file is fetched from its canonical Hugging Face repository. Edit the URLs
below, or pre-place the files yourself, to source them elsewhere.

Usage:
    python scripts/download_models.py
    python scripts/download_models.py --kokoro   # also pre-fetch Kokoro

Without --kokoro, Kokoro downloads its files into the Hugging Face cache the
first time each is used.
"""

import sys
from pathlib import Path

import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent

CONTENTVEC_BASE = "https://huggingface.co/lengyue233/content-vec-best/resolve/main"
RMVPE_URL = "https://huggingface.co/lj1995/VoiceConversionWebUI/resolve/main/rmvpe.pt"

# (source URL, local path relative to project root)
FILES = [
    (RMVPE_URL, "rvc/models/predictors/rmvpe.pt"),
    (
        f"{CONTENTVEC_BASE}/pytorch_model.bin",
        "rvc/models/embedders/contentvec/pytorch_model.bin",
    ),
    (f"{CONTENTVEC_BASE}/config.json", "rvc/models/embedders/contentvec/config.json"),
]


def download(url: str, local: str) -> None:
    dest = PROJECT_ROOT / local
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  ok  {local} (already present)")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"  get {local}  <-  {url}")
    with requests.get(url, stream=True, timeout=60) as resp:
        resp.raise_for_status()
        tmp = dest.with_suffix(dest.suffix + ".part")
        with open(tmp, "wb") as f:
            for chunk in resp.iter_content(chunk_size=1 << 20):
                f.write(chunk)
        tmp.rename(dest)
    print(f"  done {local}")


def download_kokoro() -> None:
    from huggingface_hub import snapshot_download

    sys.path.insert(0, str(PROJECT_ROOT))
    from vocalize.tts import KOKORO_REPO, KOKORO_VOICES

    print(f"  get {KOKORO_REPO} (model + voices)")
    snapshot_download(
        KOKORO_REPO,
        allow_patterns=["config.json", "kokoro-v1_0.pth"]
        + [f"voices/{name}.pt" for name in KOKORO_VOICES],
    )


def main() -> int:
    for url, local in FILES:
        download(url, local)
    if "--kokoro" in sys.argv[1:]:
        download_kokoro()
    print("All support models are in place.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
