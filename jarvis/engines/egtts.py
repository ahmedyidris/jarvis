"""Optional Egyptian Arabic TTS via EGTTS-V0.1 (lazy-loaded XTTS-v2 port from jarvis-x)."""

from __future__ import annotations

import io
import os
from pathlib import Path
import threading
import time
from typing import Any

DEFAULT_EGTTS_MODEL_DIR = "/mnt/chromeos/MyFiles/egtts-v0.1"
DEFAULT_EGTTS_REFERENCE_AUDIO = "~/jarvis/models/egtts/reference_ahmed.wav"
DEFAULT_IDLE_TIMEOUT_SEC = 10 * 60
GENERATION_PARAMS = {
    "temperature": 0.3,
    "top_k": 20,
    "top_p": 0.7,
    "repetition_penalty": 8.0,
}
SAMPLE_RATE = 24000

_lock = threading.Lock()
_state: dict[str, Any] = {
    "model": None,
    "gpt_cond_latent": None,
    "speaker_embedding": None,
    "last_used": 0.0,
    "model_dir": None,
    "reference_audio": None,
}


def resolve_egtts_paths(
    cfg: dict[str, Any] | None = None,
    *,
    model_dir: Path | str | None = None,
    reference_audio: Path | str | None = None,
) -> tuple[Path, Path]:
    """Resolve EGTTS checkpoint dir and reference WAV without touching model weights."""
    voice_cfg = (cfg or {}).get("voice", {})
    raw_model = (
        model_dir
        or os.getenv("EGTTS_MODEL_DIR")
        or voice_cfg.get("egtts_model_dir")
        or DEFAULT_EGTTS_MODEL_DIR
    )
    raw_ref = (
        reference_audio
        or os.getenv("EGTTS_REFERENCE_AUDIO")
        or voice_cfg.get("egtts_reference_audio")
        or DEFAULT_EGTTS_REFERENCE_AUDIO
    )
    return Path(os.path.expanduser(str(raw_model))), Path(os.path.expanduser(str(raw_ref)))


def is_available(
    cfg: dict[str, Any] | None = None,
    *,
    model_dir: Path | str | None = None,
    reference_audio: Path | str | None = None,
) -> tuple[bool, str]:
    """Check cleanly whether EGTTS model config and reference audio exist on disk."""
    mdir, ref_path = resolve_egtts_paths(cfg, model_dir=model_dir, reference_audio=reference_audio)
    if not (mdir.is_dir() and (mdir / "config.json").is_file()):
        return False, f"EGTTS model directory or config.json missing ({mdir})"
    if not ref_path.is_file():
        return False, f"EGTTS reference audio missing ({ref_path})"
    return True, "ready"


def unload() -> None:
    """Release cached EGTTS model weights from memory."""
    with _lock:
        _state["model"] = None
        _state["gpt_cond_latent"] = None
        _state["speaker_embedding"] = None
        _state["last_used"] = 0.0
        _state["model_dir"] = None
        _state["reference_audio"] = None


def is_loaded() -> bool:
    """Return True if the EGTTS model is currently loaded in memory."""
    with _lock:
        return _state["model"] is not None


def _maybe_expire_idle(idle_timeout_sec: int) -> None:
    """Unload stale model state lazily without running a background daemon thread."""
    with _lock:
        if _state["model"] is not None and (time.time() - float(_state["last_used"])) > idle_timeout_sec:
            _state["model"] = None
            _state["gpt_cond_latent"] = None
            _state["speaker_embedding"] = None
            _state["model_dir"] = None
            _state["reference_audio"] = None


def _patch_torchaudio() -> None:
    """Redirect torchaudio.load() through soundfile to avoid torchcodec/FFmpeg shared-lib issues."""
    import soundfile as sf
    import torch
    import torchaudio

    def _load_via_soundfile(path: str, *args: Any, **kwargs: Any) -> tuple[Any, int]:
        data, sr = sf.read(path, dtype="float32", always_2d=True)
        return torch.from_numpy(data.T), int(sr)

    torchaudio.load = _load_via_soundfile


def _load(model_dir: Path, reference_audio: Path) -> tuple[Any, Any, Any]:
    """Lazily import XTTS-v2 dependencies, load checkpoint, and compute speaker latents."""
    import torch

    torch.set_num_threads(int(os.getenv("EGTTS_NUM_THREADS", "4")))
    _patch_torchaudio()

    from TTS.tts.configs.xtts_config import XttsConfig
    from TTS.tts.models.xtts import Xtts

    config = XttsConfig()
    config.load_json(str(model_dir / "config.json"))
    model = Xtts.init_from_config(config)
    model.load_checkpoint(config, checkpoint_dir=str(model_dir), use_deepspeed=False)
    model.cpu()
    model.eval()

    gpt_cond_latent, speaker_embedding = model.get_conditioning_latents(
        audio_path=[str(reference_audio)]
    )
    return model, gpt_cond_latent, speaker_embedding


def synthesize(
    text: str,
    cfg: dict[str, Any] | None = None,
    *,
    model_dir: Path | str | None = None,
    reference_audio: Path | str | None = None,
) -> bytes | None:
    """Synthesize Arabic `text` to WAV bytes cleanly, or return None if unavailable."""
    clean = (text or "").strip()
    if not clean:
        return None

    ready, _ = is_available(cfg, model_dir=model_dir, reference_audio=reference_audio)
    if not ready:
        return None

    mdir, ref_path = resolve_egtts_paths(cfg, model_dir=model_dir, reference_audio=reference_audio)
    idle_sec = int(os.getenv("EGTTS_IDLE_TIMEOUT_SEC", str(DEFAULT_IDLE_TIMEOUT_SEC)))
    trim_sec = float(os.getenv("EGTTS_TRIM_SECONDS", "1.8"))
    _maybe_expire_idle(idle_sec)

    try:
        with _lock:
            if (
                _state["model"] is None
                or _state["model_dir"] != str(mdir)
                or _state["reference_audio"] != str(ref_path)
            ):
                model, gpt_cond_latent, speaker_embedding = _load(mdir, ref_path)
                _state["model"] = model
                _state["gpt_cond_latent"] = gpt_cond_latent
                _state["speaker_embedding"] = speaker_embedding
                _state["model_dir"] = str(mdir)
                _state["reference_audio"] = str(ref_path)

            out = _state["model"].inference(
                text=clean,
                language="ar",
                gpt_cond_latent=_state["gpt_cond_latent"],
                speaker_embedding=_state["speaker_embedding"],
                **GENERATION_PARAMS,
            )
            _state["last_used"] = time.time()

        import numpy as np
        import soundfile as sf

        wav = np.array(out["wav"])
        trim_samples = int(trim_sec * SAMPLE_RATE)
        if len(wav) > trim_samples:
            wav = wav[trim_samples:]

        buffer = io.BytesIO()
        sf.write(buffer, wav, SAMPLE_RATE, format="WAV")
        return buffer.getvalue()
    except Exception:
        return None


def synthesize_wav(
    text: str,
    out_wav_path: Path,
    cfg: dict[str, Any] | None = None,
    *,
    model_dir: Path | str | None = None,
    reference_audio: Path | str | None = None,
) -> dict[str, Any]:
    """Synthesize Arabic speech to `out_wav_path`; return a clean status dict if unavailable."""
    ready, reason = is_available(cfg, model_dir=model_dir, reference_audio=reference_audio)
    if not ready:
        return {"ok": False, "engine": "egtts", "wav_path": None, "reason": reason}

    wav_bytes = synthesize(text, cfg, model_dir=model_dir, reference_audio=reference_audio)
    if not wav_bytes or len(wav_bytes) <= 44:
        return {
            "ok": False,
            "engine": "egtts",
            "wav_path": None,
            "reason": "EGTTS synthesis unavailable or failed cleanly",
        }

    out_wav_path.parent.mkdir(parents=True, exist_ok=True)
    out_wav_path.write_bytes(wav_bytes)
    return {
        "ok": True,
        "engine": "egtts",
        "voice": "egtts-ahmed-ar",
        "wav_path": str(out_wav_path),
    }
