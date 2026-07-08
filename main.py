import os, tempfile
from typing import Optional
from fastapi import FastAPI, UploadFile, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, HTMLResponse, FileResponse
from dotenv import load_dotenv

load_dotenv()

from tools.audio_to_text import transcribe_audio
from tools.text_emotion import analyze_text_emotion
from tools.video_emotion import analyze_video_emotion
from tools.rag_context import query_rag, build_or_load_store
from tools.response_generator import generate_supportive_reply

app = FastAPI(title="Sahaara – LangChain RAG (Light)")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# Build vector store at startup
@app.on_event("startup")
def _startup():
    build_or_load_store(os.path.join(os.path.dirname(__file__), "kb"))
    print("🔎 RAG vector store ready")

@app.get("/health")
def health():
    key = os.getenv("GROQ_API_KEY")
    return {"status":"ok","groq_key_loaded": bool(key)}

def fuse_emotions(text_label: Optional[str], audio_label: Optional[str], video_label: Optional[str]) -> str:
    weights = []
    if text_label:  weights.append((text_label.lower(), 0.5))
    if audio_label: weights.append((audio_label.lower(), 0.3))
    if video_label: weights.append((video_label.lower(), 0.2))
    if not weights: return "neutral"
    from collections import defaultdict
    score = defaultdict(float)
    for lab, w in weights: score[lab] += w
    return sorted(score.items(), key=lambda x: x[1], reverse=True)[0][0]

def cbt_tip(label: str) -> str:
    tips = {
        "joy":"Savor the moment—take a deep, grateful breath.",
        "happy":"Share your happiness with someone you trust.",
        "sadness":"A short walk and a 5‑minute journal can help.",
        "anger":"Try box breathing: 4‑4‑4‑4 for 1 minute.",
        "fear":"Name one small step that’s in your control.",
        "surprise":"Pause and observe what changed.",
        "disgust":"Notice the value being violated and how to protect it kindly.",
        "neutral":"Take a mindful minute with three slow breaths.",
    }
    return tips.get(label.lower(), "Take a mindful minute with three slow breaths.")

@app.get("/ui")
def ui():
    # serve the index.html from frontend
    html_path = os.path.join(os.path.dirname(__file__), "..", "frontend", "index.html")
    return FileResponse(html_path)

@app.post("/analyze")
async def analyze(text: Optional[str] = Form(None),
                  audio: Optional[UploadFile] = None,
                  video: Optional[UploadFile] = None):
    input_text = (text or "").strip()
    text_label = None
    if input_text:
        t = analyze_text_emotion(input_text)
        text_label = t["label"]

    transcript = None
    audio_label = None
    if audio is not None:
        suffix = os.path.splitext(audio.filename or ".wav")[1] or ".wav"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(await audio.read()); apath = tmp.name
        try:
            transcript = transcribe_audio(apath)
            t = analyze_text_emotion(transcript)
            audio_label = t["label"]
        except Exception as e:
            transcript = f"Transcription failed: {e}"
        finally:
            try: os.remove(apath)
            except: pass

    video_label = None
    if video is not None:
        suffix = os.path.splitext(video.filename or ".mp4")[1] or ".mp4"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(await video.read()); vpath = tmp.name
        try:
            vres = analyze_video_emotion(vpath)
            if vres: video_label = vres["label"]
        except Exception:
            video_label = None
        finally:
            try: os.remove(vpath)
            except: pass

    final_emotion = fuse_emotions(text_label, audio_label, video_label)

    # Build a RAG query based on whatever text we have
    query_seed = input_text or (transcript or "")
    if not query_seed:
        query_seed = f"tips for {final_emotion} emotion"
    ctx = query_rag(query_seed, k=3)

    # Generate a supportive reply grounded in RAG
    prompt_for_llm = input_text or transcript or f"I feel {final_emotion}."
    reply = ""
    try:
        reply = generate_supportive_reply(prompt_for_llm, final_emotion, ctx)
    except Exception as e:
        reply = f"(LLM unavailable) Based on the context: {ctx[:1]} — Tip: {cbt_tip(final_emotion)}"

    return JSONResponse({
        "input_text": input_text,
        "audio_transcript": transcript,
        "text_emotion": text_label,
        "audio_emotion": audio_label,
        "video_emotion": video_label,
        "final_emotion": final_emotion,
        "rag_chunks": ctx,
        "response": reply,
        "coping_tip": cbt_tip(final_emotion)
    })
