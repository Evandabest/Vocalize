"""Core wrapper: text -> TTS speech -> RVC voice conversion -> audio file.

Two stages: a TTS engine (see ``vocalize.tts``) renders neutral speech from the
text, then a ``VoiceConverter`` applies the voice model and exports the audio file. The
``VoiceConverter`` is created once and reused (it caches the last-loaded model);
because it holds mutable per-call state it is guarded by a lock so conversions
run one at a time.
"""

import os
import threading

from vocalize.config import VOICES_DIR
from vocalize.schemas import VoiceSettings

_converter = None
_converter_lock = threading.Lock()


def _get_converter():
    """Lazily build and cache the shared VoiceConverter.

    The import is deferred so the (heavy) torch/rvc load happens after the
    service has ``chdir``d to the project root.
    """
    global _converter
    if _converter is None:
        with _converter_lock:
            if _converter is None:
                from rvc.infer.infer import VoiceConverter

                _converter = VoiceConverter()
    return _converter


def resolve_model(model_name: str):
    """Resolve a model name to its .pth path and optional .index path.

    Looks for ``<name>.pth`` directly in voices/, and falls back to a recursive
    search so models distributed inside their own subfolder work too. The index
    is the sibling ``<name>.index`` if present, otherwise any ``*.index`` in the
    same directory (RVC ships indexes with names like ``added_..._v2.index``).

    Raises FileNotFoundError if the .pth is missing.
    """
    pth = VOICES_DIR / f"{model_name}.pth"
    if not pth.exists():
        matches = sorted(VOICES_DIR.rglob(f"{model_name}.pth"))
        if not matches:
            raise FileNotFoundError(
                f"Voice model '{model_name}' not found under {VOICES_DIR}."
            )
        pth = matches[0]

    index = pth.with_name(f"{model_name}.index")
    if not index.exists():
        siblings = sorted(pth.parent.glob("*.index"))
        index = siblings[0] if siblings else None
    return str(pth), (str(index) if index and index.exists() else "")


def encode_mp3(wav_path: str, mp3_path: str) -> str:
    """Encode a WAV the same way single conversions are encoded."""
    _get_converter().convert_audio_format(wav_path, mp3_path, "MP3")
    if not os.path.isfile(mp3_path):
        raise RuntimeError("Could not encode mp3 audio.")
    return mp3_path


def sample_rate(path: str) -> int:
    """Sample rate of an audio file."""
    import soundfile as sf

    return sf.info(path).samplerate


def convert(tts_path: str, out_wav_path: str, req: VoiceSettings) -> str:
    """Stage 2: apply the voice model to the TTS audio and export the file.

    Returns the path to the final exported file (extension per req.export_format).
    Serialized via a lock because VoiceConverter mutates instance state per call.
    """
    model_path, index_path = resolve_model(req.model)
    converter = _get_converter()

    with _converter_lock:
        converter.convert_audio(
            audio_input_path=tts_path,
            audio_output_path=out_wav_path,
            model_path=model_path,
            index_path=index_path,
            pitch=req.pitch,
            f0_method=req.f0_method,
            index_rate=req.index_rate,
            volume_envelope=req.volume_envelope,
            protect=req.protect,
            hop_length=req.hop_length,
            split_audio=req.split_audio,
            f0_autotune=req.f0_autotune,
            f0_autotune_strength=req.f0_autotune_strength,
            embedder_model=req.embedder_model,
            embedder_model_custom=req.embedder_model_custom,
            clean_audio=req.clean_audio,
            clean_strength=req.clean_strength,
            export_format=req.export_format.upper(),
            post_process=req.post_process,
            resample_sr=req.resample_sr,
            sid=req.sid,
            proposed_pitch=req.proposed_pitch,
            proposed_pitch_threshold=req.proposed_pitch_threshold,
            **(req.effects or {}),
        )

    # convert_audio always writes the WAV, then a formatted copy for non-WAV.
    if req.export_format.lower() == "wav":
        return out_wav_path
    final_path = out_wav_path[:-4] + f".{req.export_format.lower()}"
    # The converter only logs some encoding errors, so check the file exists.
    if not os.path.isfile(final_path):
        raise RuntimeError(f"Could not encode {req.export_format} audio.")
    return final_path
