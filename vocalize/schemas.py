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


class VoiceSettings(BaseModel):
    """Settings shared by /tts and /tts/batch."""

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
    fallback: bool = Field(True, description="Use Kokoro if Edge-TTS fails.")
    fallback_voice: Optional[str] = Field(
        None, description="Kokoro voice to fall back to; picked from 'voice' if omitted."
    )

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
    export_format: Literal["wav", "mp3"] = "mp3"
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


class TTSRequest(VoiceSettings):
    text: str = Field(..., min_length=1, description="Text to synthesize.")
    tts_rate: int = Field(0, ge=-100, le=100, description="Speech rate percent.")


class BatchLine(BaseModel):
    text: str = Field(..., min_length=1, description="One thought to speak.")
    id: Optional[str] = Field(
        None, pattern=r"^[A-Za-z0-9_-]{1,64}$", description="Names the line's file in a ZIP."
    )
    rate: int = Field(0, ge=-100, le=100, description="Speech rate percent.")
    gap_after: float = Field(0.15, ge=0.0, le=10.0, description="Seconds of silence after.")
    max_pause: float = Field(0.12, ge=0.02, le=10.0, description="Longest pause inside.")


class BatchRequest(VoiceSettings):
    lines: list[BatchLine] = Field(..., min_length=1, max_length=200)
    output: Literal["audio", "zip"] = "audio"
