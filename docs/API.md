# Vocalize API

The service exposes five endpoints. The core one is `POST /tts`: you send text, a
base voice, and a voice-conversion model name, and you get back an audio file.
`POST /tts/batch` does the same for a whole script, stitched into one file.

Base URL in the examples below is `http://localhost:8000` (see the root README for how
to run the server).

---

## `POST /tts`

Renders text to speech in a base voice, converts it to the target voice with your `.pth`
model, and returns the audio file directly (binary body, not JSON).

- **Request:** `Content-Type: application/json`
- **Response:** the audio file bytes, with `Content-Type` matching `export_format`
  (`audio/mpeg` for MP3, `audio/wav` for WAV) and a `Content-Disposition` filename of
  `<model>.<ext>`.

Only `text`, `voice`, and `model` are required. Every other field is optional and falls
back to the default shown below — send just the three required fields for a standard
conversion.

### Minimal example

```bash
curl -X POST localhost:8000/tts \
  -H 'Content-Type: application/json' \
  -d '{"text":"Hello world","voice":"en-US-GuyNeural","model":"alice"}' \
  --output out.mp3
```

### Full example

```bash
curl -X POST localhost:8000/tts \
  -H 'Content-Type: application/json' \
  -d '{
        "text": "Hello world",
        "voice": "en-US-GuyNeural",
        "model": "alice",
        "pitch": -2,
        "index_rate": 0.6,
        "protect": 0.33,
        "export_format": "wav"
      }' \
  --output out.wav
```

### Local engines

```bash
# Kokoro
curl -X POST localhost:8000/tts \
  -H 'Content-Type: application/json' \
  -d '{"text":"Hello world","engine":"kokoro","voice":"am_michael","model":"alice"}' \
  --output out.mp3

# macOS system voice
curl -X POST localhost:8000/tts \
  -H 'Content-Type: application/json' \
  -d '{"text":"Hello world","engine":"system","voice":"Daniel","model":"alice"}' \
  --output out.mp3
```

---

## Parameter reference

### Required

| Field | Type | Description |
|-------|------|-------------|
| `text` | string | The text to speak. Must be non-empty. Long multi-paragraph text is fine. |
| `voice` | string | The **base** voice that first speaks the text; the model then converts its timbre. Its format depends on `engine` (below). Pick the gender/accent closest to your target for the best result. See `GET /voices` for the full list. |
| `model` | string | Voice-conversion model name. Resolves to `voices/<model>.pth` (searched recursively), with an optional sibling `.index`. |

### Text-to-speech

| Field | Type | Default | Range | What it does |
|-------|------|---------|-------|--------------|
| `engine` | string | `edge` | `edge` \| `kokoro` \| `system` | Which text-to-speech engine renders the base voice. |
| `tts_rate` | int | `0` | -100…100 | Speaking rate of the base voice, as a percent delta. `-50` = half-speed-ish (slower), `+50` = faster. `kokoro` and `system` treat anything below `-50` as `-50`. Affects pacing only, before conversion. |

| `fallback` | bool | `true` | — | With `engine: "edge"`, use Kokoro if Edge-TTS fails. |
| `fallback_voice` | string \| null | `null` | a Kokoro voice | Voice to fall back to. Picked from `voice` when omitted. |

#### Fallback

If Edge-TTS fails (offline, service rejecting requests), the text is spoken by Kokoro instead and the request still succeeds. Without `fallback_voice`, the Kokoro voice matches the language and gender of `voice`: for example `en-US-AndrewNeural` becomes `am_michael` and `en-GB-SoniaNeural` becomes `bf_emma`. There is no automatic match for unsupported languages, French male voices or unknown voice names, so those return the Edge error. In a batch, all lines are redone with Kokoro, so one file never mixes speakers. The response header `X-TTS-Engine` names the engine used (`edge`, `kokoro` or `system`), as does `engine` in a batch `manifest.json`. Pre-fetch Kokoro with `python scripts/download_models.py --kokoro` so the fallback also works offline.

#### Engines

- **`edge`** — Microsoft Edge-TTS. Online: the text is sent to Microsoft. `voice` is a shortname such as `en-US-GuyNeural`.
- **`kokoro`** — the Kokoro-82M model, run locally on CPU. `voice` is a name such as `af_heart`: the first letter is the language (`a` US English, `b` British English, `e` Spanish, `f` French, `h` Hindi, `i` Italian, `p` Brazilian Portuguese) and the second is `f`emale or `m`ale. Use `text` in the voice's language. Japanese and Mandarin voices are not supported. Model files download on first use, or ahead of time with `python scripts/download_models.py --kokoro`.
- **`system`** — the voices built into the server, through the macOS `say` command. macOS only. `voice` is a name from `system_voices`, such as `Daniel`. Names listed as `Eddy (English (US))` can be shortened to the part before the parenthesis only when a single voice matches. Names vary between machines and macOS versions.

### Core voice conversion

| Field | Type | Default | Range | What it does |
|-------|------|---------|-------|--------------|
| `pitch` | int | `0` | semitones | Transposes the converted voice up/down. `12` = one octave up, `-12` = one octave down. Use small values (±1–4) to fit a model to a base voice of a different register (e.g. a male base into a female model). Large shifts sound artificial. |
| `f0_method` | string | `rmvpe` | `rmvpe` \| `crepe` \| `crepe-tiny` \| `fcpe` | Pitch-detection algorithm. `rmvpe` is the most robust and is recommended. `crepe` can be smoother but slower; `crepe-tiny` is faster/lower-quality; `fcpe` is fast but requires the `fcpe.pt` model to be present. |
| `index_rate` | float | `0.75` | 0.0…1.0 | How strongly the retrieval `.index` is blended in. Higher = closer to the model's training timbre (more "accurate" to the target voice) but can introduce artifacts; lower = cleaner but less like the target. Ignored if the model has no `.index`. |
| `volume_envelope` | float | `1.0` | 0.0…1.0 | Mixes the output loudness contour toward the original TTS envelope. `1.0` keeps the model's own dynamics; lower values follow the input's volume shape more closely (useful to tame uneven loudness). |
| `protect` | float | `0.5` | 0.0…0.5 | Protects voiceless consonants and breaths from being over-converted (reduces artifacts on `s`, `t`, `f`, etc.). `0.5` = maximum protection (safest); lower values let the model transform more of those sounds. Drop toward `0.2–0.33` if the voice sounds too "protected"/uncanny. |
| `hop_length` | int | `128` | ≥1 | Pitch-analysis granularity (samples between F0 estimates). Smaller = finer pitch tracking at higher CPU cost; larger = faster, coarser. Mostly relevant to `crepe`. `128` is a good default. |
| `f0_autotune` | bool | `false` | — | Snaps the detected pitch to the nearest semitones (autotune effect). Useful for singing; usually leave off for speech. |
| `f0_autotune_strength` | float | `1.0` | 0.0…1.0 | How hard autotune pulls toward the note grid (only when `f0_autotune` is on). |
| `proposed_pitch` | bool | `false` | — | Auto-shifts pitch to better match the target speaker's typical range, using `proposed_pitch_threshold` as the reference. An alternative to setting `pitch` manually. |
| `proposed_pitch_threshold` | float | `155.0` | Hz | Reference median pitch used by `proposed_pitch`. Rough guides: ~155 Hz female, ~120 Hz male. Only used when `proposed_pitch` is on. |
| `sid` | int | `0` | — | Speaker ID, for multi-speaker models. Leave `0` for single-speaker models. |
| `embedder_model` | string | `contentvec` | — | Which speaker-embedding model extracts content features. `contentvec` is the standard and what `download_models.py` fetches. Change only if you've installed an alternative embedder. |
| `embedder_model_custom` | string \| null | `null` | — | Path to a custom embedder, used when `embedder_model` is set to `custom`. |

### Cleanup & output

| Field | Type | Default | Range | What it does |
|-------|------|---------|-------|--------------|
| `clean_audio` | bool | `false` | — | Runs noise reduction on the output. Helps with hissy/noisy models; can dull a clean result. |
| `clean_strength` | float | `0.5` | 0.0…1.0 | Aggressiveness of `clean_audio` (only when enabled). Higher removes more noise but risks artifacts. |
| `split_audio` | bool | `false` | — | Splits long input into chunks for conversion, then stitches them. Can help very long inputs; usually unnecessary. |
| `resample_sr` | int | `0` | Hz | Force an output sample rate. `0` keeps the model's native rate (recommended). |
| `export_format` | string | `mp3` | `wav` \| `mp3` | Output format. MP3 is encoded via libsndfile (needs ≥ 1.1). |

### Post-processing effects (optional)

Set `post_process: true` and pass an `effects` object to apply a chain of studio
effects (via [pedalboard](https://github.com/spotify/pedalboard)) to the converted audio.
Each effect is toggled by a boolean key; its parameters use the keys below (all optional,
defaults shown). Omit `effects` entirely for none.

| Effect toggle | Parameters (default) |
|---------------|----------------------|
| `reverb` | `reverb_room_size` (0.5), `reverb_damping` (0.5), `reverb_wet_level` (0.33), `reverb_dry_level` (0.4), `reverb_width` (1.0), `reverb_freeze_mode` (0) |
| `pitch_shift` | `pitch_shift_semitones` (0) — post-conversion pitch shift, independent of `pitch` |
| `limiter` | `limiter_threshold` (-6 dB), `limiter_release` (0.05 ms) |
| `gain` | `gain_db` (0) |
| `distortion` | `distortion_gain` (25 dB drive) |
| `chorus` | `chorus_rate` (1.0 Hz), `chorus_depth` (0.25), `chorus_delay` (7 ms), `chorus_feedback` (0.0), `chorus_mix` (0.5) |
| `bitcrush` | `bitcrush_bit_depth` (8) |
| `clipping` | `clipping_threshold` (0 dB) |
| `compressor` | `compressor_threshold` (0 dB), `compressor_ratio` (1), `compressor_attack` (1.0 ms), `compressor_release` (100 ms) |
| `delay` | `delay_seconds` (0.5), `delay_feedback` (0.0), `delay_mix` (0.5) |

Example — add a touch of reverb and a limiter:

```json
{
  "text": "Hello world",
  "voice": "en-US-GuyNeural",
  "model": "alice",
  "post_process": true,
  "effects": {
    "reverb": true, "reverb_wet_level": 0.25,
    "limiter": true, "limiter_threshold": -3
  }
}
```

### Errors

| Status | When |
|--------|------|
| `404` | The `model` name doesn't resolve to a `voices/<model>.pth`. |
| `422` | `voice` isn't available for `kokoro` or `system`, or `system` is requested on a non-macOS server. |
| `422` | A field fails validation (e.g. `index_rate` outside 0–1, empty `text`). |
| `500` | Text-to-speech or conversion failed (details in the response body). An unknown `edge` voice is reported here. |

---

## `POST /tts/batch`

Speaks a script one line at a time and returns a single stitched file. Each line is
trimmed of silence, has its long inner pauses shortened and is brought to the same
level, then the lines are joined in order with the gap you set after each. Those
pauses set the cadence; intonation does not carry from one line to the next, so
keep sentences that should flow together in one line.

```bash
curl -X POST localhost:8000/tts/batch \
  -H 'Content-Type: application/json' \
  -d '{
        "voice": "en-US-AndrewNeural",
        "model": "alice",
        "pitch": -2,
        "lines": [
          {"id": "wires", "text": "Copper wires. More wires.", "rate": 14, "gap_after": 0.3},
          {"id": "switch", "text": "Not one switch.", "rate": 4, "max_pause": 0.2}
        ]
      }' \
  --output script.mp3
```

The body takes every `/tts` field except `text` and `tts_rate` (those settings apply
to all lines), plus:

| Field | Type | Default | Range | What it does |
|-------|------|---------|-------|--------------|
| `lines` | array | — | 1…200 items | The script, in order. |
| `output` | string | `audio` | `audio` \| `zip` | `audio` returns the stitched file. `zip` also includes each line's file and a `manifest.json`. |

Each item of `lines`:

| Field | Type | Default | Range | What it does |
|-------|------|---------|-------|--------------|
| `text` | string | — | non-empty | Required. |
| `rate` | int | `0` | -100…100 | Speaking rate for this line, as `tts_rate` on `/tts`. |
| `gap_after` | float | `0.15` | 0…10 s | Silence added after the line. |
| `max_pause` | float | `0.12` | 0.02…10 s | Pauses inside the line longer than this are shortened to it. |
| `id` | string \| null | `null` | letters, digits, `_`, `-`; up to 64 | Used in the line's filename inside a ZIP. |

The stitched file starts with 0.06 s of silence and ends with 0.3 s after the last
line's `gap_after`.

A ZIP holds `<model>.<ext>` (stitched) and `lines/001_<id>.<ext>`, `lines/002_<id>.<ext>`
and so on (just the number when there is no `id`). The line files are the converted
takes as `/tts` would return them, before trimming and levelling.

`manifest.json` says where each line landed in the stitched file:

```json
{
  "file": "alice.mp3",
  "engine": "edge",
  "sample_rate": 44100,
  "lines": [
    {"id": "wires", "file": "lines/001_wires.mp3", "start": 0.06, "end": 1.83},
    {"id": "switch", "file": "lines/002_switch.mp3", "start": 2.13, "end": 3.02}
  ]
}
```

`start` and `end` are seconds in the stitched file, covering the line after trimming
and pause shortening, without the gap that follows. `sample_rate` is that of the
stitched file. `id` is `null` for lines sent without one. There are no word timings,
and the plain `audio` output carries no positions.

Errors are as for `/tts`; a failure while rendering names the line number, and no
partial result is returned. The request stays open until every line is done, so
allow a generous client timeout for long scripts.

---

## `POST /voices`

Downloads and installs a voice from an HTTPS Hugging Face ZIP download URL.
The request waits for installation to finish; success returns `201 Created`.

```bash
curl -X POST localhost:8000/voices \
  -H 'Content-Type: application/json' \
  -d '{"url":"https://huggingface.co/Hazza1/DonaldTrump/resolve/main/Trump.zip#?download=true"}'
```

```json
{"model": "Trump", "has_index": true}
```

- `url` (required): direct ZIP download URL on `huggingface.co`. URL fragments
  such as `#?download=true` are ignored. HTTPS redirects to Hugging Face CDN
  hosts (`*.huggingface.co` and `*.hf.co`) are supported. Private/gated
  repositories requiring authentication are not supported.
- `name` (optional): override the installed model name, e.g. `"name": "trump"`.
  Defaults to the `.pth` filename without its extension. Names must start with a
  letter or digit and contain only letters, digits, underscores or hyphens
  (1–100 characters).

The ZIP must contain exactly one nonempty `.pth` model and at most one nonempty
`.index`, including files in nested folders. Other files are ignored. Files are
installed as `voices/<name>/<name>.pth` and optionally `<name>.index`. The returned
`model` appears in `GET /voices` and can be passed directly to `POST /tts`.
Existing model names cannot be overwritten.

Limits: 1 GiB download, 2 GiB total unpacked size, and 1000 archive entries.
Unsafe archive paths and symbolic links are rejected. Installation is staged so
failed downloads and invalid archives do not leave partially installed voices.

Errors: `400` invalid URL/archive/model name, `409` existing voice, `413` size or
file-count limit, `422` invalid request fields, `502` upstream download failure.
This endpoint follows the service's existing unauthenticated access model;
install models only from sources you trust, since `.pth` files are model data
loaded by the inference engine.

---

## `GET /voices`

Lists what's installed and available.

```bash
curl localhost:8000/voices
```

```json
{
  "models": ["alice", "bob"],
  "tts_voices": ["af-ZA-AdriNeural", "...", "zu-ZA-ThembaNeural"],
  "kokoro_voices": ["af_alloy", "...", "pm_santa"],
  "system_voices": ["Albert", "...", "Zuzana"]
}
```

- `models` — voice-conversion models found under `voices/` (by `.pth` stem).
- `tts_voices` — base voices for `engine: "edge"`.
- `kokoro_voices` — base voices for `engine: "kokoro"`.
- `system_voices` — base voices for `engine: "system"`; empty on servers that aren't macOS.

---

## `GET /health`

Liveness plus the compute device that was selected.

```bash
curl localhost:8000/health
```

```json
{ "status": "ok", "device": "mps" }
```

`device` is `cuda`, `mps` (Apple Metal), or `cpu`.

---

## Notes

- **Requests are processed one at a time.** The underlying converter holds per-call
  state and is guarded by a lock, so concurrent `POST /tts` and `/tts/batch` conversions queue rather than run
  in parallel. Run multiple workers/instances if you need throughput.
- **The base voice shapes prosody; the model shapes timbre.** Cadence and intonation come
  from the base `voice`; the `.pth` model changes *who* it sounds like, not *how* it's
  phrased. Choosing a base voice close to the target (and nudging `pitch`) gives the best
  match.
- **GPU is automatic** on Apple Silicon (PyTorch MPS) and CUDA; the optional FAISS index
  search also uses the GPU (disable with `FAISS_USE_GPU=0`).
