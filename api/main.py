"""
main.py — API HTTP del RAG con FastAPI.

Endpoint principal:
    POST /ask   recibe {"question": "..."} → devuelve {"answer": "...", "sources": [...]}

La lógica de negocio vive en `rag.generation`; acá sólo está la capa HTTP.
Levantar en local:
    uvicorn api.main:app --reload
Docs interactivas (Swagger): http://127.0.0.1:8000/docs
"""
import logging
import time
from collections import defaultdict, deque
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

from rag import config, generation

from . import ratelimit

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("rag-api")

app = FastAPI(
    title="RAG Portfolio API",
    description="Responde preguntas usando documentos propios como fuente de verdad.",
    version="0.1.0",
)


# ─── Observabilidad: loguea cada request con su latencia (se ve en Cloud Run) ─
@app.middleware("http")
async def log_requests(request: Request, call_next):
    inicio = time.perf_counter()
    respuesta = await call_next(request)
    ms = (time.perf_counter() - inicio) * 1000
    logger.info("%s %s -> %s (%.0f ms)", request.method, request.url.path,
                respuesta.status_code, ms)
    return respuesta


# ─── Rate limiting por IP: protege la demo pública sin cerrarla ───────────────
# En memoria y por instancia (para una demo alcanza): evita que alguien queme la
# cuota gratis de Gemini con miles de requests.
RATE_LIMIT = 20          # peticiones...
RATE_WINDOW = 60         # ...por minuto, por IP
_hits: dict = defaultdict(deque)


def _rate_ok(ip: str) -> bool:
    ahora = time.time()
    q = _hits[ip]
    while q and q[0] < ahora - RATE_WINDOW:
        q.popleft()
    if len(q) >= RATE_LIMIT:
        return False
    q.append(ahora)
    return True


def _limite_ok(ip: str) -> bool:
    """Dispatch de backend: distribuido (Firestore) si está configurado, si no memoria."""
    if config.RATE_LIMIT_BACKEND == "firestore":
        return ratelimit.allow_firestore(ip, limit=RATE_LIMIT, window=RATE_WINDOW)
    return _rate_ok(ip)


class Turno(BaseModel):
    pregunta: str
    respuesta: str


class Pregunta(BaseModel):
    question: str
    historial: list[Turno] = []


# Carpeta con el frontend estático. Se sirve desde la MISMA API, así la página y
# el endpoint /ask comparten origen y no hace falta configurar CORS.
STATIC_DIR = Path(__file__).parent / "static"


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    """Sirve la página web de demo (mismo origen que /ask → sin CORS)."""
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health() -> dict:
    """Chequeo simple de que la API está viva."""
    return {"status": "ok"}


@app.post("/ask")
def ask(payload: Pregunta, request: Request) -> dict:
    """Recibe una pregunta, busca contexto y responde con Gemini (grounded)."""
    if not _limite_ok(request.client.host if request.client else "?"):
        raise HTTPException(status_code=429, detail="Demasiadas peticiones, probá en un minuto.")
    pregunta = payload.question.strip()
    if not pregunta:
        raise HTTPException(status_code=400, detail="La pregunta no puede estar vacía.")
    try:
        return generation.answer(pregunta)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error generando la respuesta: {e}")


@app.post("/ask/stream")
def ask_stream(payload: Pregunta, request: Request) -> StreamingResponse:
    """Igual que /ask pero en streaming (SSE): el texto llega token a token."""
    if not _limite_ok(request.client.host if request.client else "?"):
        raise HTTPException(status_code=429, detail="Demasiadas peticiones, probá en un minuto.")
    pregunta = payload.question.strip()
    if not pregunta:
        raise HTTPException(status_code=400, detail="La pregunta no puede estar vacía.")
    historial = [t.model_dump() for t in payload.historial]
    return StreamingResponse(
        generation.answer_stream(pregunta, historial), media_type="text/event-stream"
    )
