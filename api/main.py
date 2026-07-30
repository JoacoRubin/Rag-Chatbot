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
import secrets
import time
from collections import defaultdict, deque
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException, Request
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


# ─── Token de servicio: separa al backend de un visitante de la demo ──────────
# Ver `config.RAG_API_KEY` para el por qué. En corto: el backend llama desde una
# sola IP, así que meterlo en el rate limit por IP hace que sus propios usuarios
# compitan entre sí por un bucket compartido.


def _token_valido(authorization: str | None) -> bool:
    """True si la cabecera trae el token de servicio configurado."""
    # Sin token configurado NADIE es cliente de servicio. Si no, un deploy que
    # se olvidó la env var dejaría el rate limit desactivado para cualquiera que
    # mandara un Bearer inventado.
    if not config.RAG_API_KEY or not authorization:
        return False

    esquema, _, valor = authorization.partition(" ")
    # El RFC 7235 declara el esquema insensible a mayúsculas, y los clientes HTTP
    # no se ponen de acuerdo en cómo capitalizarlo.
    if esquema.lower() != "bearer":
        return False

    # compare_digest y NO `==`: comparar strings corta en el primer byte distinto,
    # y esa diferencia de tiempo permite reconstruir el token carácter por
    # carácter desde afuera.
    return secrets.compare_digest(valor, config.RAG_API_KEY)


def controlar_acceso(
    request: Request, authorization: str | None = Header(default=None)
) -> bool:
    """
    Portero de /ask y /ask/stream. Devuelve True si es cliente de servicio.

    Dos carriles:
      - servicio (token válido): pasa sin tocar el rate limit por IP.
      - público (la demo): pasa con el rate limit de siempre.

    Con `RAG_REQUIRE_AUTH` en true el carril público desaparece y sin token es 401.
    """
    de_servicio = _token_valido(authorization)

    # El 401 se levanta ANTES de tocar el limitador, a propósito: si consumiera
    # cupo, alguien sin token podría vaciar el bucket de una IP legítima a fuerza
    # de peticiones rechazadas.
    if config.RAG_REQUIRE_AUTH and not de_servicio:
        raise HTTPException(status_code=401, detail="Falta el token de servicio.")

    if de_servicio:
        return True

    if not _limite_ok(request.client.host if request.client else "?"):
        raise HTTPException(
            status_code=429, detail="Demasiadas peticiones, probá en un minuto."
        )
    return False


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
def ask(payload: Pregunta, _acceso: bool = Depends(controlar_acceso)) -> dict:
    """Recibe una pregunta, busca contexto y responde con Gemini (grounded)."""
    pregunta = payload.question.strip()
    if not pregunta:
        raise HTTPException(status_code=400, detail="La pregunta no puede estar vacía.")
    try:
        return generation.answer(pregunta)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error generando la respuesta: {e}")


@app.post("/ask/stream")
def ask_stream(
    payload: Pregunta, _acceso: bool = Depends(controlar_acceso)
) -> StreamingResponse:
    """Igual que /ask pero en streaming (SSE): el texto llega token a token."""
    pregunta = payload.question.strip()
    if not pregunta:
        raise HTTPException(status_code=400, detail="La pregunta no puede estar vacía.")
    historial = [t.model_dump() for t in payload.historial]
    return StreamingResponse(
        generation.answer_stream(pregunta, historial), media_type="text/event-stream"
    )
