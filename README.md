# Vocalize

A small HTTP service that turns **text + a voice model** into a **speech audio file**.

Send some text and the name of a voice model; get back an MP3 (or WAV)
of that text spoken in the target voice. A whole script can also be sent line by line
and returned as one file with the pauses you set. No training, no UI — just inference.

## How it works

Two stages behind each request:

1. **Text-to-speech** — one of three engines renders neutral speech from your text:
   [Edge-TTS](https://github.com/rany2/edge-tts) (default, online),
   [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) (local model) or the
   built-in macOS voices (local).
2. **Voice conversion** — a Retrieval-based Voice Conversion (RVC) model (`.pth`) converts that speech into the target voice, then the result is exported to your chosen format.

The heavy compute (speaker embedder, pitch extraction, synthesizer) runs on **PyTorch**;
an optional FAISS retrieval index sharpens timbre if you provide one.

## Layout

```
vocalize/            API package (FastAPI app, engine, schema, config)
rvc/                 inference-only RVC engine (see Credits)
voices/              your voice models: <name>.pth (+ optional <name>.index)
scripts/             model downloader + Metal FAISS build
docs/                API reference
tests/               tests
```

## Setup

Requires Python 3.12 (the pinned `scipy` needs at least 3.12; `kokoro` does not support 3.13).

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Verify MP3 export support (needs libsndfile >= 1.1.0):
python -c "import soundfile as sf; print(sf.__libsndfile_version__)"

# Fetch the shared support models (ContentVec embedder + RMVPE pitch predictor):
python scripts/download_models.py

# Optional: pre-fetch the Kokoro model and voices (otherwise fetched on first use):
python scripts/download_models.py --kokoro
```

Put your voice models in `voices/`, e.g. `voices/alice.pth` (and, if you have one,
`voices/alice.index`). They are referenced by name (`"model": "alice"`).

### TTS engines

Pick the base voice with `engine` and `voice` on `/tts` or `/tts/batch`:

| `engine` | Runs | Example `voice` | Notes |
|----------|------|-----------------|-------|
| `edge` (default) | Microsoft's online service | `en-US-AriaNeural` | your text is sent to Microsoft |
| `kokoro` | locally, on CPU | `af_heart` | English, Spanish, French, Hindi, Italian, Portuguese |
| `system` | locally, via `say` | `Daniel` | macOS hosts only; uses the voices installed on the server |

If Edge-TTS fails, the request is spoken by a similar Kokoro voice instead, and the
`X-TTS-Engine` response header says which engine was used. Send `"fallback": false`
to get an error instead.

With `kokoro` or `system`, synthesis works offline once the models are downloaded.
More macOS voices, including higher-quality ones, can be added under
System Settings → Accessibility → Spoken Content.

### Apple Silicon GPU

Both compute paths use the GPU out of the box, no extra setup:

- **PyTorch** (embedder, pitch, synthesizer) runs on the **Metal (MPS)** backend automatically.
- **FAISS** index search runs on Metal too — the `faiss-cpu` wheel on macOS arm64 ships
  the Metal backend, so the service offloads the index automatically. Disable with `FAISS_USE_GPU=0`.

If you ever land on a FAISS build without Metal (`faiss.get_num_gpus()` returns 0), you can
build it from source as a fallback:

```bash
xcode-select --install
brew install cmake swig libomp
scripts/build_faiss_metal.sh                 # builds from a sibling ../faiss checkout
```

## Run

```bash
uvicorn vocalize.main:app --host 0.0.0.0 --port 8000
```

## API

Full endpoint and parameter reference: [docs/API.md](docs/API.md).

### `POST /tts`
JSON body. Only `text`, `voice`, and `model` are required; every other field is optional
and falls back to a default. Returns the audio file directly.

```bash
curl -X POST localhost:8000/tts \
  -H 'Content-Type: application/json' \
  -d '{"text":"Hello world","voice":"en-US-AriaNeural","model":"alice"}' \
  --output out.mp3
```

The same request with a Kokoro base voice:

```bash
curl -X POST localhost:8000/tts \
  -H 'Content-Type: application/json' \
  -d '{"text":"Hello world","engine":"kokoro","voice":"af_heart","model":"alice"}' \
  --output out.mp3
```

Key parameters (defaults in parentheses):

| Field | Default | Notes |
|-------|---------|-------|
| `text` | — | required |
| `engine` | `edge` | `edge` / `kokoro` / `system` |
| `voice` | — | required; a voice of the chosen engine (see `GET /voices`) |
| `model` | — | required; resolves to `voices/<model>.pth` |
| `tts_rate` | `0` | speech rate %, -100..100 (`kokoro` / `system` stop at -50) |
| `pitch` | `0` | semitones |
| `f0_method` | `rmvpe` | `rmvpe` / `crepe` / `crepe-tiny` / `fcpe` |
| `index_rate` | `0.75` | retrieval blend (needs a `.index`) |
| `volume_envelope` | `1.0` | |
| `protect` | `0.5` | |
| `clean_audio` / `clean_strength` | `false` / `0.5` | noise reduction |
| `f0_autotune` / `f0_autotune_strength` | `false` / `1.0` | |
| `export_format` | `mp3` | `wav` / `mp3` |
| `sid` | `0` | speaker id for multi-speaker models |
| `post_process` + `effects` | `false` / — | pedalboard effects (reverb, delay, …) |

### `POST /tts/batch`
Speaks a script line by line and returns it stitched into one WAV or MP3, with the
pauses you set. Takes the same voice settings as `/tts`, with `lines` instead of
`text` and `tts_rate`.

```bash
curl -X POST localhost:8000/tts/batch \
  -H 'Content-Type: application/json' \
  -d '{"engine":"kokoro","voice":"am_michael","model":"alice","lines":[
        {"text":"Copper wires. More wires.","rate":10,"gap_after":0.3},
        {"text":"Not one switch."}]}' \
  --output script.mp3
```

Add `"output":"zip"` to get each line's file alongside the stitched one, plus a
`manifest.json` saying where each line starts and ends.

### `POST /voices`
Installs a voice from a Hugging Face ZIP link containing one `.pth` and an optional
`.index`. Returns the installed model name for use with `/tts`.

```bash
curl -X POST localhost:8000/voices \
  -H 'Content-Type: application/json' \
  -d '{"url":"https://huggingface.co/Hazza1/DonaldTrump/resolve/main/Trump.zip#?download=true","name":"trump"}'
```

Returns `201` with `{"model":"trump","has_index":true}` when the archive includes
an index. Omit `name` to use the `.pth` filename. Existing voices are not overwritten.

### `GET /voices`
Lists installed voice models and the base voices of each TTS engine.

### `GET /health`
Reports status and the selected compute device (`cuda` / `mps` / `cpu`).

## Credits

The `rvc/` engine builds on the open-source Retrieval-based Voice Conversion (RVC)
ecosystem (MIT-licensed), adapted here for inference-only use with Apple Silicon
device selection and GPU index offload.

Support models are the standard RVC building blocks, fetched by
`scripts/download_models.py`:

- ContentVec embedder — https://huggingface.co/lengyue233/content-vec-best
- RMVPE pitch predictor — https://huggingface.co/lj1995/VoiceConversionWebUI
