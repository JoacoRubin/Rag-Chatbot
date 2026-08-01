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
from pydantic import BaseModel, Field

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
    # La IP va en el log a propósito: es la única forma de comprobar en producción
    # que el limitador distingue visitantes de verdad y no está agrupando a todos
    # bajo la IP del proxy de Cloud Run.
    logger.info("%s %s -> %s (%.0f ms) ip=%s", request.method, request.url.path,
                respuesta.status_code, ms, _ip_cliente(request))
    return respuesta


# ─── Rate limiting por IP: protege la demo pública sin cerrarla ───────────────
# En memoria y por instancia (para una demo alcanza): evita que alguien queme la
# cuota gratis de Gemini con miles de requests.
RATE_LIMIT = 20          # peticiones...
RATE_WINDOW = 60         # ...por minuto, por IP
_hits: dict = defaultdict(deque)

# Cada cuántas peticiones se barren las IPs vencidas. `_hits` crece con cada IP
# nueva y sus entradas solo se limpiaban si ESA misma IP volvía: un escaneo desde
# miles de IPs distintas inflaba la memoria hasta que Cloud Run mataba la
# instancia. La purga va acá y no en un cron porque el proceso tiene que
# sostenerse solo, sin infraestructura extra.
PURGA_CADA_N = 500
_desde_ultima_purga = 0


def _ip_cliente(request) -> str:
    """
    IP real del visitante, mirando detrás del proxy.

    En Cloud Run el contenedor NO ve al visitante: ve al frontend de Google. Sin
    leer `X-Forwarded-For`, TODAS las visitas comparten un único bucket y el
    "rate limit por IP" es en realidad un límite global.

    Se toma la ÚLTIMA entrada, no la primera, y eso es a propósito: la cabecera
    la puede empezar el cliente, y la infraestructura AGREGA al final. Confiar en
    la primera dejaría que un atacante rote IPs falsas y esquive el limitador
    entero. (Si algún día se pone un balanceador delante, hay que correr el
    índice tantos saltos como proxies confiables haya.)
    """
    reenviada = (getattr(request, "headers", {}) or {}).get("x-forwarded-for", "")
    saltos = [t.strip() for t in reenviada.split(",") if t.strip()]
    if saltos:
        return saltos[-1]
    return request.client.host if getattr(request, "client", None) else "desconocida"


def _purgar_hits() -> None:
    """Saca del contador las IPs cuya ventana ya venció (cota la memoria)."""
    corte = time.time() - RATE_WINDOW
    for ip in [ip for ip, q in _hits.items() if not q or q[-1] < corte]:
        del _hits[ip]


def _rate_ok(ip: str, limite: int = RATE_LIMIT) -> bool:
    global _desde_ultima_purga

    _desde_ultima_purga += 1
    if _desde_ultima_purga >= PURGA_CADA_N:
        _desde_ultima_purga = 0
        _purgar_hits()

    ahora = time.time()
    q = _hits[ip]
    while q and q[0] < ahora - RATE_WINDOW:
        q.popleft()
    if len(q) >= limite:
        return False
    q.append(ahora)
    return True


def _limite_ok(ip: str, limite: int = RATE_LIMIT) -> bool:
    """
    Dispatch de backend: distribuido (Firestore) si está configurado, si no memoria.

    Si Firestore falla se DEGRADA al limitador en memoria, no se deja pasar todo.
    La diferencia importa: quedarse sin límite es exactamente lo que el límite
    existe para evitar, así que ante la duda conviene el mecanismo más débil
    antes que ninguno. Y no es teórico — hoy la API de Firestore ni siquiera está
    habilitada en el proyecto: sin esto, poner `RATE_LIMIT_BACKEND=firestore`
    tiraba una excepción en CADA petición y devolvía 500 a todo el mundo.
    """
    if config.RATE_LIMIT_BACKEND == "firestore":
        try:
            return ratelimit.allow_firestore(ip, limit=limite, window=RATE_WINDOW)
        except Exception:
            logger.warning("Firestore no disponible: se degrada al limitador "
                           "en memoria (por instancia)", exc_info=True)
    return _rate_ok(ip, limite)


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

    # El carril de servicio tiene su PROPIO bucket, mucho más alto. No está
    # exento: exento e ilimitado no son lo mismo, y un token filtrado sin techo
    # vacía la cuota gratis de Gemini de una sentada. Bucket aparte para que el
    # backend no compita con sus usuarios por el cupo de una sola IP.
    if de_servicio:
        if not _limite_ok("__servicio__", config.RATE_LIMIT_SERVICIO):
            raise HTTPException(
                status_code=429, detail="Demasiadas peticiones, probá en un minuto."
            )
        return True

    if not _limite_ok(_ip_cliente(request)):
        raise HTTPException(
            status_code=429, detail="Demasiadas peticiones, probá en un minuto."
        )
    return False


# ─── Límites del payload ──────────────────────────────────────────────────────
# En una API REST común un string largo es solo un string largo. Acá TODO lo que
# entra viaja al prompt de Gemini, así que un texto sin tope es cuota quemada.
# Los límites se declaran en el modelo: FastAPI los rechaza con un 422 en el
# borde, antes de que el texto toque el retrieval, el LLM o un log.


class Turno(BaseModel):
    pregunta: str = Field(max_length=config.MAX_TURNO_CHARS)
    respuesta: str = Field(max_length=config.MAX_TURNO_CHARS)


class Pregunta(BaseModel):
    question: str = Field(max_length=config.MAX_QUESTION_CHARS)
    # Se acotan las DOS dimensiones: pocos turnos pero gigantes es el mismo
    # ataque que muchos turnos chicos, con otra forma.
    historial: list[Turno] = Field(default=[], max_length=config.MAX_HISTORIAL_TURNOS)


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
        # El historial se REENVÍA. Antes se descartaba acá en silencio: el modelo
        # `Pregunta` lo declaraba y lo validaba, Swagger lo publicaba, el cliente
        # lo mandaba y `/ask` lo tiraba. Un endpoint que acepta un campo y no lo
        # usa miente en su contrato, y encima sin dejar rastro para el que integra.
        return generation.answer(pregunta, [t.model_dump() for t in payload.historial])
    except Exception as e:
        # El texto de la excepción NO sale al cliente. Los SDKs meten en sus
        # errores URLs internas, IDs de proyecto y fragmentos de la request; eso
        # es un mapa del sistema regalado a cualquiera que sepa romperlo. Se
        # loguea entero del lado del servidor —donde sí hace falta para
        # diagnosticar— y afuera va un mensaje genérico.
        logger.exception("Fallo generando la respuesta")
        estado, mensaje = _clasificar_falla(e)
        raise HTTPException(status_code=estado, detail=mensaje)


def _clasificar_falla(e: Exception) -> tuple[int, str]:
    """
    Traduce una excepción a (código HTTP, mensaje para la persona).

    Quedarse sin cuota NO es un 500: el servidor no se rompió, llegó a su tope.
    Es un 503, y la diferencia le importa a cualquier cliente que reintente
    solo. Y si el tope es DIARIO, el mensaje no puede decir "probá en un
    momento": faltan horas, no minutos.
    """
    if generation.es_falla_de_capacidad(e):
        if generation.es_cuota_diaria(e):
            return 503, generation.MENSAJE_CUOTA_DIARIA
        return 503, generation.MENSAJE_CAPACIDAD
    return 500, "No se pudo generar la respuesta. Probá de nuevo en un momento."


@app.post("/ask/stream")
def ask_stream(
    payload: Pregunta, _acceso: bool = Depends(controlar_acceso)
) -> StreamingResponse:
    """Igual que /ask pero en streaming (SSE): el texto llega token a token."""
    pregunta = payload.question.strip()
    if not pregunta:
        raise HTTPException(status_code=400, detail="La pregunta no puede estar vacía.")
    historial = [t.model_dump() for t in payload.historial]
    return StreamingResponse(_stream_protegido(pregunta, historial),
                             media_type="text/event-stream")


def _stream_protegido(pregunta: str, historial: list[dict]):
    """
    Envuelve el generador para que una excepción no viaje cruda por el socket.

    En streaming las cabeceras ya salieron cuando aparece el error, así que no
    hay 500 posible: lo único que se puede hacer es emitir un evento de error
    prolijo y cerrar. Sin esto, el cliente ve la conexión cortarse sin motivo —o
    peor, el texto de la excepción— y el front se queda colgado esperando.
    """
    import json

    try:
        yield from generation.answer_stream(pregunta, historial)
    except Exception as e:
        logger.exception("Fallo generando la respuesta (streaming)")
        _, mensaje = _clasificar_falla(e)
        yield f"data: {json.dumps({'type': 'error', 'message': mensaje})}\n\n"
        yield 'data: {"type": "done"}\n\n'
