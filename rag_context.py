import os, glob
from typing import List
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

_store = None

def _load_docs(folder: str) -> List[str]:
    texts = []
    for fp in glob.glob(os.path.join(folder, "*")):
        try:
            with open(fp, "r", encoding="utf-8", errors="ignore") as f:
                texts.append(f.read())
        except Exception:
            pass
    return texts

def build_or_load_store(folder: str) -> FAISS:
    global _store
    if _store is not None:
        return _store
    texts = _load_docs(folder)
    if not texts:
        texts = ["This is an empty knowledge base. Add .txt files in /kb."]
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    _store = FAISS.from_texts(texts, embedding=embeddings)
    return _store

def query_rag(question: str, k: int = 3) -> List[str]:
    store = build_or_load_store(os.path.join(os.path.dirname(__file__), "..", "kb"))
    docs = store.similarity_search(question, k=k)
    return [d.page_content for d in docs]
