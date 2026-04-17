#!/usr/bin/env python3
"""타치코마 TTS 서버 — Qwen3-TTS 모델 상주, FastAPI"""
import os
import tempfile
import torch
import soundfile as sf
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel
from qwen_tts import Qwen3TTSModel

MODEL_PATH = "/Users/dante/qwen3-tts/models/Qwen3-TTS-12Hz-1.7B-Base"
REF_AUDIO = "/Users/dante/qwen3-tts/ref_tachikoma_mid.wav"
REF_TEXT = "コミュニケーションは会話!言葉からだということを忘れてはいないかね?いつもいつも優先ばかりで、たまには言葉を使ってみようという気にはならんのか!"

MODEL = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global MODEL
    print("[tachi-tts] 모델 로딩 중...")
    MODEL = Qwen3TTSModel.from_pretrained(
        MODEL_PATH,
        device_map="mps",
        dtype=torch.float32,
        attn_implementation="sdpa",
    )
    # 워밍업 2회 — MPS 커널 준비
    for i in range(2):
        print(f"[tachi-tts] 워밍업 {i+1}/2...")
        MODEL.generate_voice_clone(
            text="워밍업",
            language="Korean",
            ref_audio=REF_AUDIO,
            ref_text=REF_TEXT,
            temperature=0.7,
        )
    torch.mps.empty_cache()
    import logging
    logging.getLogger("uvicorn").info("[tachi-tts] 서버 준비 완료!")
    yield
    del MODEL
    torch.mps.empty_cache()


app = FastAPI(lifespan=lifespan)


class SpeakRequest(BaseModel):
    text: str
    output_path: str | None = None
    temperature: float = 0.7


@app.post("/speak")
async def speak(req: SpeakRequest):
    if not req.text.strip():
        raise HTTPException(status_code=400, detail="텍스트가 비어있습니다")

    wavs, sr = MODEL.generate_voice_clone(
        text=req.text,
        language="Korean",
        ref_audio=REF_AUDIO,
        ref_text=REF_TEXT,
        temperature=req.temperature,
    )

    out = req.output_path or tempfile.mktemp(suffix=".wav", prefix="tachi_speak_")
    sf.write(out, wavs[0], sr)
    return {"path": out, "sample_rate": sr}


@app.post("/speak/file")
async def speak_file(req: SpeakRequest):
    """wav 파일을 직접 반환"""
    result = await speak(req)
    return FileResponse(result["path"], media_type="audio/wav")


@app.get("/health")
async def health():
    return {"status": "ok", "model": "Qwen3-TTS-1.7B-Base", "device": "mps"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8791, log_level="info")
