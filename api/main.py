"""
main.py — API HTTP del RAG con FastAPI.

Endpoint principal:
    POST /ask   recibe {"question": "..."} → devuelve {"answer": "...", "sources": [...]}

La lógica de negocio vive en `rag.generation`; acá sólo está la capa HTTP.
Levantar en local:
    uvicorn api.main:app --reload
Docs interactivas (Swagger): http://127.0.0.1:8000/docs
"""
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from rag import generation

app = FastAPI(
    title="RAG Portfolio API",
    description="Responde preguntas usando documentos propios como fuente de verdad.",
    version="0.1.0",
)


class Pregunta(BaseModel):
    question: str


@app.get("/health")
def health() -> dict:
    """Chequeo simple de que la API está viva."""
    return {"status": "ok"}


@app.post("/ask")
def ask(payload: Pregunta) -> dict:
    """Recibe una pregunta, busca contexto y responde con Gemini (grounded)."""
    pregunta = payload.question.strip()
    if not pregunta:
        raise HTTPException(status_code=400, detail="La pregunta no puede estar vacía.")
    try:
        return generation.answer(pregunta)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error generando la respuesta: {e}")
