#!/usr/bin/env python3
"""타치코마 로컬 TTS — 서버 모드 우선, 직접 로드 폴백"""
import sys
import json
import subprocess
import tempfile
import urllib.request
import urllib.error

SERVER_URL = "http://127.0.0.1:8791"


def speak_via_server(text: str, output_path: str = None, play: bool = True) -> str:
    """상주 서버에 요청"""
    payload = json.dumps({"text": text, "output_path": output_path}).encode()
    req = urllib.request.Request(
        f"{SERVER_URL}/speak",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    resp = urllib.request.urlopen(req, timeout=300)
    result = json.loads(resp.read())
    path = result["path"]
    if play:
        subprocess.run(["afplay", path], check=True)
    return path


def speak_direct(text: str, output_path: str = None, play: bool = True) -> str:
    """서버 없을 때 직접 모델 로드 (느림)"""
    import torch
    import soundfile as sf
    from qwen_tts import Qwen3TTSModel

    MODEL_PATH = "/Users/dante/qwen3-tts/models/Qwen3-TTS-12Hz-1.7B-Base"
    REF_AUDIO = "/Users/dante/qwen3-tts/ref_tachikoma_mid.wav"
    REF_TEXT = "コミュニケーションは会話!言葉からだということを忘れてはいないかね?いつもいつも優先ばかりで、たまには言葉を使ってみようという気にはならんのか!"

    model = Qwen3TTSModel.from_pretrained(
        MODEL_PATH, device_map="mps", dtype=torch.float32, attn_implementation="sdpa",
    )
    wavs, sr = model.generate_voice_clone(
        text=text, language="Korean",
        ref_audio=REF_AUDIO, ref_text=REF_TEXT, temperature=0.7,
    )
    if not output_path:
        output_path = tempfile.mktemp(suffix=".wav", prefix="tachi_speak_")
    sf.write(output_path, wavs[0], sr)
    if play:
        subprocess.run(["afplay", output_path], check=True)
    return output_path


def speak(text: str, output_path: str = None, play: bool = True) -> str:
    """서버 우선, 실패 시 직접 로드"""
    try:
        urllib.request.urlopen(f"{SERVER_URL}/health", timeout=2)
        return speak_via_server(text, output_path, play)
    except (urllib.error.URLError, TimeoutError, OSError):
        print("[tachi-tts] 서버 미응답, 직접 모델 로드...")
        return speak_direct(text, output_path, play)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        text = " ".join(sys.argv[1:])
    else:
        text = sys.stdin.read().strip()
    if not text:
        print("텍스트를 입력해주세요")
        sys.exit(1)
    path = speak(text)
    print(f"Generated: {path}")
