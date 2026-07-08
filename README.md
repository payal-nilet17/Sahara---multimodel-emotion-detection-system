# 🌿 SAHARA – Multimodal Emotion Detection Chatbot

> **An AI-powered emotional wellbeing assistant that understands users through text, voice, and facial expressions, then provides safe, empathetic, and evidence-based support using Retrieval-Augmented Generation (RAG).**

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-green)
![LangChain](https://img.shields.io/badge/LangChain-RAG-orange)
![Groq](https://img.shields.io/badge/Groq-Llama3.1-red)
![License](https://img.shields.io/badge/License-MIT-yellow)

---

## 📖 Overview

SAHARA is a **multimodal AI chatbot** designed to provide emotional wellbeing support by analyzing user emotions through:

- 📝 Text messages
- 🎤 Voice recordings
- 📹 Facial expressions (video)

The detected emotion is combined using a weighted fusion strategy. The chatbot then retrieves relevant Cognitive Behavioral Therapy (CBT), grounding exercises, and wellbeing techniques using a **Retrieval-Augmented Generation (RAG)** pipeline before generating a safe and empathetic response with **Groq Llama-3.1**.

---

## ✨ Features

- 📝 Emotion Detection from Text
- 🎤 Speech-to-Text using Whisper
- 😊 Facial Emotion Recognition
- 🧠 Multimodal Emotion Fusion
- 📚 Retrieval-Augmented Generation (RAG)
- ❤️ Safe CBT-based Emotional Support
- ⚡ Real-Time AI Responses using Groq
- 🌐 FastAPI REST API
- 💻 Simple Frontend Interface

---

# 🏗️ System Architecture

```
            User
              │
     ┌────────┼────────┐
     │        │        │
   Text     Audio    Video
     │        │        │
     ▼        ▼        ▼
Emotion   Whisper    FER
Analysis Transcription Emotion Detection
     │        │        │
     └────────┼────────┘
              ▼
      Emotion Fusion Engine
              │
              ▼
      FAISS + LangChain RAG
              │
              ▼
      Groq Llama-3.1 (8B)
              │
              ▼
     Supportive AI Response
```

---

# 🛠️ Tech Stack

## Backend

- FastAPI
- Python
- LangChain
- FAISS
- Sentence Transformers

## AI Models

- Groq Llama-3.1 (8B)
- DistilRoBERTa Emotion Classifier
- Whisper Large-v3
- FER (Facial Emotion Recognition)

## Frontend

- HTML
- CSS
- JavaScript

---

# 📂 Project Structure

```
SAHARA_GENAI_PROJECT/
│
├── frontend/
│   └── index.html
│
├── kb/
│   ├── breathing_techniques.txt
│   ├── grounding_methods.txt
│   ├── positive_journaling.txt
│   └── sleep_hygiene.txt
│
├── tools/
│   ├── audio_to_text.py
│   ├── rag_context.py
│   ├── response_generator.py
│   ├── text_emotion.py
│   └── video_emotion.py
│
├── main.py
├── requirements.txt
└── README.md
```

---

# ⚙️ Installation

## 1. Clone Repository

```bash
git clone https://github.com/yourusername/SAHARA_GENAI_PROJECT.git

cd SAHARA_GENAI_PROJECT
```

---

## 2. Create Virtual Environment

Windows

```bash
python -m venv venv

venv\Scripts\activate
```

Linux / Mac

```bash
python3 -m venv venv

source venv/bin/activate
```

---

## 3. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## 4. Configure Environment Variables

Create a `.env` file.

```
GROQ_API_KEY=your_groq_api_key
```

---

## 5. Run the Application

```bash
uvicorn main:app --reload
```

---

# 🌐 API Endpoints

## Health Check

```
GET /health
```

Returns server status and API key availability.

---

## Frontend

```
GET /ui
```

Launches the chatbot interface.

---

## Analyze Emotion

```
POST /analyze
```

Supports:

- Text
- Audio
- Video

Returns

- Detected emotions
- Final fused emotion
- CBT tip
- AI-generated supportive response

---

# 🧠 Emotion Fusion Strategy

The chatbot combines emotions from multiple modalities using weighted voting.

| Input | Weight |
|--------|--------|
| Text | 0.5 |
| Audio | 0.3 |
| Video | 0.2 |

The emotion with the highest cumulative score becomes the final detected emotion.

---

# 📚 Retrieval-Augmented Generation (RAG)

The chatbot uses a curated knowledge base containing:

- Breathing Exercises
- Grounding Techniques
- Positive Journaling
- Sleep Hygiene

Documents are converted into embeddings using Sentence Transformers and stored in a FAISS vector database for semantic retrieval.

---

# ❤️ Supported Emotions

- Happy
- Joy
- Sadness
- Anger
- Fear
- Surprise
- Disgust
- Neutral

---

# 📊 Workflow

```
User Input
      │
      ▼
Text / Audio / Video
      │
      ▼
Emotion Detection
      │
      ▼
Emotion Fusion
      │
      ▼
RAG Retrieval
      │
      ▼
Groq Llama-3.1
      │
      ▼
Safe Emotional Support
```

---

# 🚀 Future Improvements

- User authentication
- Emotion history dashboard
- Personalized wellbeing recommendations
- Multi-language support
- Mobile application
- Therapist integration
- Mood analytics and progress tracking
- Voice-based conversational assistant

---

# 📸 Sample Output

The chatbot provides:

- 😊 Detected Emotion
- 💬 Supportive AI Response
- 🧘 CBT Coping Tip
- 📚 Retrieved Wellbeing Advice

---

# 📈 Project Highlights

- Multimodal Emotion Detection
- Speech-to-Text Processing
- Facial Emotion Recognition
- Retrieval-Augmented Generation
- Evidence-based Emotional Support
- Real-Time AI Responses
- Lightweight FastAPI Backend

---

# 📦 Requirements

Major packages used:

- FastAPI
- Uvicorn
- LangChain
- FAISS
- Sentence Transformers
- Transformers
- Torch
- Groq
- Whisper
- OpenCV
- FER
- Pillow
- NumPy

Install using:

```bash
pip install -r requirements.txt
```

---

# 👨‍💻 Authors

**Payal Battu**

AI/ML Project

---

# 📄 License

This project is developed for educational and research purposes.

---

## ⭐ If you found this project useful, don't forget to star the repository!