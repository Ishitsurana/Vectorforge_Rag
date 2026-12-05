import os
from typing import Literal
import requests
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from retriever import get_retriever, hybrid_search, keyword_search, semantic_search

GROQ_MODEL = os.getenv("GROQ_MODEL")
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODELS_URL = "https://api.groq.com/openai/v1/models"
_RESOLVED_MODEL = None


def _get_groq_model(groq_key: str) -> str:
    global _RESOLVED_MODEL
    if GROQ_MODEL:
        return GROQ_MODEL
    if _RESOLVED_MODEL:
        return _RESOLVED_MODEL
    resp = requests.get(
        GROQ_MODELS_URL,
        headers={"Authorization": f"Bearer {groq_key}"},
        timeout=15,
    )
    resp.raise_for_status()
    ids = [m["id"] for m in resp.json().get("data", []) if "whisper" not in m["id"].lower()]
    for preferred in ("llama-3.3-70b-versatile", "llama-3.1-8b-instant", "openai/gpt-oss-20b"):
        if preferred in ids:
            _RESOLVED_MODEL = preferred
            return preferred
    _RESOLVED_MODEL = ids[0]
    return _RESOLVED_MODEL

app = FastAPI(title="CampusHelp AI API")


class AskRequest(BaseModel):
    query: str
    search_mode: Literal["keyword", "semantic", "hybrid", "none"] = "hybrid"


class ChunkSource(BaseModel):
    id: str
    text: str


class AskResponse(BaseModel):
    answer: str
    sources: list[ChunkSource]


@app.on_event("startup")
def startup_event():
    get_retriever()


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    groq_key = os.getenv("GROQ_API_KEY")
    if not groq_key:
        raise HTTPException(status_code=500, detail="GROQ_API_KEY environment variable is not set.")

    sources: list[dict] = []
    if req.search_mode == "keyword":
        sources = keyword_search(req.query, k=3)
    elif req.search_mode == "semantic":
        sources = semantic_search(req.query, k=3)
    elif req.search_mode == "hybrid":
        sources = hybrid_search(req.query, k=3)

    if req.search_mode == "none":
        messages = [
            {"role": "system", "content": "You are CampusHelp AI, a helpful college assistant."},
            {"role": "user", "content": req.query},
        ]
    else:
        context_block = "\n\n".join(f"[{s['id']}]\n{s['text']}" for s in sources)
        system_prompt = (
            "You are CampusHelp AI. Answer the student's question using ONLY the provided context. "
            "Cite the Chunk ID(s) used. If the answer is not in the context, reply: "
            "'I could not find this information in the campus handbook.'"
        )
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Context:\n{context_block}\n\nQuestion: {req.query}"},
        ]

    try:
        model_id = _get_groq_model(groq_key)
        resp = requests.post(
            GROQ_URL,
            headers={"Authorization": f"Bearer {groq_key}", "Content-Type": "application/json"},
            json={
                "model": model_id,
                "messages": messages,
                "max_tokens": 400,
                "temperature": 0.2,
            },
            timeout=30,
        )
        resp.raise_for_status()
        answer = resp.json()["choices"][0]["message"]["content"].strip()
    except Exception as exc:
        detail = exc.response.text if getattr(exc, "response", None) is not None else repr(exc)
        raise HTTPException(
            status_code=502,
            detail=f"LLM inference failed ({type(exc).__name__}): {detail}",
        ) from exc

    return AskResponse(
        answer=answer,
        sources=[ChunkSource(id=s["id"], text=s["text"]) for s in sources],
    )
