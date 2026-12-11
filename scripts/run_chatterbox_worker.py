#!/usr/bin/env python3
"""Local Chatterbox-Egyptian TTS worker bound to 127.0.0.1:8001 using ~/jarvis/voices/ahmed/ref.wav."""

from __future__ import annotations

import io
import os
from pathlib import Path
import sys
import time

import soundfile as sf
import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
from jarvis.arabic_text import prepare  # noqa: E402

DEFAULT_CKPT = Path(os.getenv("CHATTERBOX_CKPT_DIR", str(Path.home() / "jarvis-x" / "voices" / "chatterbox-eg")))
DEFAULT_REF = Path(os.getenv("CHATTERBOX_REF_WAV", str(Path.home() / "jarvis" / "voices" / "ahmed" / "ref.wav")))

app = FastAPI(title="Jarvis Arabic Clone TTS")
_model = None


def get_model():
    global _model
    if _model is None:
        from chatterbox.mtl_tts import ChatterboxMultilingualTTS

        orig = torch.nn.Module.load_state_dict
        torch.nn.Module.load_state_dict = (
            lambda s, sd, strict=True, assign=False: orig(s, sd, strict=False, assign=assign)
        )
        t0 = time.time()
        _model = ChatterboxMultilingualTTS.from_local(str(DEFAULT_CKPT), "cpu")
        torch.nn.Module.load_state_dict = orig
        print(f"[chatterbox_worker] model loaded in {time.time() - t0:.1f}s", flush=True)
    return _model


class SynthRequest(BaseModel):
    text: str
    clone: bool = True


@app.get("/health")
def health():
    return {
        "loaded": _model is not None,
        "ckpt_exists": DEFAULT_CKPT.exists(),
        "ref_exists": DEFAULT_REF.is_file(),
        "ref_path": str(DEFAULT_REF),
    }


@app.post("/synthesize")
def synthesize(req: SynthRequest):
    m = get_model()
    clean = prepare(req.text)
    t0 = time.time()
    try:
        kwargs = {"audio_prompt_path": str(DEFAULT_REF)} if (req.clone and DEFAULT_REF.is_file()) else {}
        wav = m.generate(text=clean, language_id=0, **kwargs)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"synthesis failed: {exc}") from exc
    buf = io.BytesIO()
    sf.write(buf, wav.squeeze(0).cpu().numpy(), m.sr, format="WAV")
    print(f"[chatterbox_worker] {len(clean)} chars in {time.time() - t0:.1f}s", flush=True)
    return Response(buf.getvalue(), media_type="audio/wav")


if __name__ == "__main__":
    import uvicorn

    host = os.getenv("CHATTERBOX_HOST", "127.0.0.1")
    port = int(os.getenv("CHATTERBOX_PORT", "8001"))
    try:
        get_model()
    except Exception as exc:
        print(f"[chatterbox_worker] degraded — model unavailable: {exc}", flush=True)
    uvicorn.run(app, host=host, port=port)
