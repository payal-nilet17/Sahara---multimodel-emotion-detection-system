import os
from groq import Groq

def transcribe_audio(file_path: str, model: str | None = None) -> str:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY missing. Add it to .env")
    client = Groq(api_key=api_key)
    model = model or os.getenv("GROQ_STT_MODEL", "whisper-large-v3")
    with open(file_path, "rb") as f:
        resp = client.audio.transcriptions.create(model=model, file=f, language="en")
    return getattr(resp, "text", "").strip()
