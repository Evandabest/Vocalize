"""Request schema for the /tts endpoint.

Every voice-conversion knob is exposed as an optional field; omit any of them to
get the default. Only ``text``, ``voice`` and ``model`` are required.
"""

from typing import Literal, Optional

from pydantic import BaseModel, Field


class AddVoiceRequest(BaseModel):
    url: str = Field(..., description="HTTPS Hugging Face ZIP download URL.")
    name: Optional[str] = Field(
        None, pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,99}$",
        description="Optional model name; otherwise uses the .pth filename.",
    )


class AddVoiceResponse(BaseModel):
    model: str
    has_index: bool


class TTSRequest(BaseModel):
    # --- required ---
    text: str = Field(..., min_length=1, description="Text to synthesize.")
    voice: str = Field(
        ...,
        description=(
            "Base voice for the chosen engine, e.g. 'en-US-AriaNeural' (edge), "
            "'af_heart' (kokoro) or 'Samantha' (system)."
        ),
    )
    model: str = Field(
        ..., description="Voice model name; resolves to voices/<model>.pth."
    )

    # --- text-to-speech ---
    engine: Literal["edge", "kokoro", "system"] = "edge"
    tts_rate: int = Field(0, ge=-100, le=100, description="Speech rate percent.")

    # --- core voice conversion ---
    pitch: int = Field(0, description="Pitch shift in semitones.")
    f0_method: Literal["rmvpe", "crepe", "crepe-tiny", "fcpe"] = "rmvpe"
    index_rate: float = Field(0.75, ge=0.0, le=1.0)
    volume_envelope: float = Field(1.0, ge=0.0, le=1.0)
    protect: float = Field(0.5, ge=0.0, le=0.5)
    hop_length: int = Field(128, ge=1)
    split_audio: bool = False
    f0_autotune: bool = False
    f0_autotune_strength: float = Field(1.0, ge=0.0, le=1.0)
    clean_audio: bool = False
    clean_strength: float = Field(0.5, ge=0.0, le=1.0)
    export_format: Literal["wav", "mp3", "flac", "ogg", "m4a"] = "mp3"
    resample_sr: int = Field(0, ge=0)
    sid: int = Field(0, description="Speaker ID for multi-speaker models.")
    proposed_pitch: bool = False
    proposed_pitch_threshold: float = 155.0
    embedder_model: str = "contentvec"
    embedder_model_custom: Optional[str] = None

    # --- optional post-processing (pedalboard) ---
    post_process: bool = False
    effects: Optional[dict] = Field(
        None,
        description=(
            "Pedalboard effect params passed through when post_process=True, "
            "e.g. {'reverb': true, 'reverb_wet_level': 0.3}."
        ),
    )
