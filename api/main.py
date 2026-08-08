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
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from rag import catalog, config, embeddings, generation, retrieval, telemetria

from . import ratelimit

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("rag-api")


# ─── Precalentado: la carga pesada la paga el arranque, no el primer visitante ─
def precalentar() -> None:
    """
    Carga por adelantado todo lo que está detrás de `lru_cache`.

    Medido en Cloud Run: el contenedor levantaba y `GET /health` respondía en
    **3 ms**, pero el primer `POST /ask` tardaba **10.685 ms** — ~9,9 s de esa
    inicialización perezosa. Y el keepalive no ayudaba: mantenía la instancia viva
    pero VACÍA, porque `/health` no toca ninguna de estas piezas. Se pagaba por
    mantener despierto a alguien que seguía durmiendo.

    Hacerlo en el arranque aprovecha que Cloud Run asigna CPU durante el startup
    (este servicio tiene `--cpu-boost`), que el contenedor no recibe tráfico hasta
    estar listo, y que el keepalive pasa a sostener una instancia COMPLETA.

    **Ninguna etapa puede tumbar el arranque.** Precalentar es una optimización,
    no un requisito: si Chroma está corrupta o Gemini sin cuota, el servicio tiene
    que levantar igual y volver al comportamiento perezoso. Un warmup que propaga
    la excepción convierte una degradación de latencia en una caída total.

    Las etapas se resuelven acá adentro y no en una constante de módulo a
    propósito: así se leen del módulo en cada llamada y los tests pueden sustituir
    una para comprobar justamente que su fallo no rompe nada.
    """
    etapas = (
        ("modelo ONNX", embeddings._sesion),
        ("coleccion Chroma", retrieval._corpus),
        ("indice BM25", retrieval._bm25),
        ("huella del corpus", retrieval.huella_corpus),
        ("cliente Gemini", generation._cliente),
        # El catálogo es el único que sale a la red (API externa en Render). Va
        # último porque es el que más puede tardar y el único cuyo fallo es
        # esperable en operación normal.
        ("catalogo", catalog.fetch),
    )

    t_total = time.perf_counter()
    for nombre, cargar in etapas:
        t0 = time.perf_counter()
        try:
            cargar()
            logger.info("warmup: %s listo (%.0f ms)", nombre,
                        (time.perf_counter() - t0) * 1000)
        except Exception as e:
            # Se loguea el detalle del lado del servidor y se sigue. Sin esta
            # línea el warmup podría dejar de funcionar y el único síntoma sería
            # latencia: nadie lo notaría hasta medir el cold start de nuevo.
            logger.warning("warmup: %s FALLO (%.0f ms): %s — queda perezoso",
                           nombre, (time.perf_counter() - t0) * 1000, e)

    logger.info("warmup: completo (%.0f ms)", (time.perf_counter() - t_total) * 1000)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    El flag se consulta ACÁ y no dentro de `precalentar()` para que los tests
    puedan invocar el precalentado de verdad mientras el arranque de la app —el
    que usa `TestClient` como context manager— no cargue 465 MB en cada test.
    """
    if config.WARMUP_AL_ARRANCAR:
        precalentar()
    else:
        logger.info("warmup: desactivado (WARMUP_ON_STARTUP=false)")
    yield


app = FastAPI(
    title="RAG Portfolio API",
    description="Responde preguntas usando documentos propios como fuente de verdad.",
    version="0.1.0",
    lifespan=lifespan,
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


# ─── La evaluación, visible desde el link ─────────────────────────────────────
# Un revisor externo miró la superficie pública —landing, Swagger, OpenAPI— y
# concluyó "no hay evaluación", con un golden set de 35 casos y la volatilidad
# medida a tres pasos adentro del repo. La conclusión era falsa y aun así era la
# correcta con lo que se veía: quien decide mira el link, no clona el repositorio.
#
# Las dos rutas son ESTÁTICAS. Correr el eval de verdad contra un click cuesta ~70
# consultas de las 500 diarias: un visitante curioso dejaría la demo muda para el
# resto del día. Lo que se sirve es el snapshot que publicó la última corrida.
#
# Van en el esquema de OpenAPI a propósito (a diferencia de `/`): el camino por el
# que se llegó a "no hay evaluación" pasaba justamente por Swagger.


@app.get("/eval")
def pagina_eval() -> FileResponse:
    """Página con las métricas del golden set: qué se mide y qué no alcanza a medir."""
    return FileResponse(STATIC_DIR / "eval.html")


@app.get("/eval/datos.json")
def datos_eval() -> FileResponse:
    """
    Las métricas publicadas, en crudo. Las genera `eval/run_eval.py --reporte`.

    Se sirve como archivo y no como un dict armado en Python para que exista UNA
    sola copia del dato: la que escribe el harness. Un endpoint que rearmara el
    JSON sería una segunda versión de la verdad, lista para desincronizarse.
    """
    return FileResponse(STATIC_DIR / "eval.json", media_type="application/json")


@app.post("/ask")
def ask(payload: Pregunta, _acceso: bool = Depends(controlar_acceso)) -> dict:
    """Recibe una pregunta, busca contexto y responde con Gemini (grounded)."""
    pregunta = payload.question.strip()
    if not pregunta:
        raise HTTPException(status_code=400, detail="La pregunta no puede estar vacía.")
    # El registro viaja con la request: nada de estado global, así dos peticiones
    # concurrentes no se pisan los tiempos.
    tel = telemetria.nueva(ruta="/ask", turnos=len(payload.historial))
    try:
        # El historial se REENVÍA. Antes se descartaba acá en silencio: el modelo
        # `Pregunta` lo declaraba y lo validaba, Swagger lo publicaba, el cliente
        # lo mandaba y `/ask` lo tiraba. Un endpoint que acepta un campo y no lo
        # usa miente en su contrato, y encima sin dejar rastro para el que integra.
        return generation.answer(pregunta,
                                 [t.model_dump() for t in payload.historial],
                                 tel=tel)
    except Exception as e:
        # El texto de la excepción NO sale al cliente. Los SDKs meten en sus
        # errores URLs internas, IDs de proyecto y fragmentos de la request; eso
        # es un mapa del sistema regalado a cualquiera que sepa romperlo. Se
        # loguea entero del lado del servidor —donde sí hace falta para
        # diagnosticar— y afuera va un mensaje genérico.
        logger.exception("Fallo generando la respuesta")
        estado, mensaje = _clasificar_falla(e)
        tel["error"] = type(e).__name__
        tel["status"] = estado
        # `from e` encadena la causa para el rastro del servidor. NO contradice lo
        # que dice el comentario de arriba: al cliente le llega `detail=mensaje` y
        # nada más — la cadena de excepciones vive del lado de acá, que es
        # justamente donde hace falta para diagnosticar.
        raise HTTPException(status_code=estado, detail=mensaje) from e
    finally:
        # En el `finally` a propósito: una request que FALLA es la que más ganas
        # da de mirar después, y es justo la que un log en el camino feliz no
        # deja. Acá quedan igual el desglose de etapas y los tokens que alcanzó
        # a gastar antes de romperse.
        logger.info(telemetria.linea(tel))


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
    tel = telemetria.nueva(ruta="/ask/stream", turnos=len(payload.historial))
    return StreamingResponse(_stream_protegido(pregunta, historial, tel),
                             media_type="text/event-stream")


def _stream_protegido(pregunta: str, historial: list[dict], tel: dict):
    """
    Envuelve el generador para que una excepción no viaje cruda por el socket.

    En streaming las cabeceras ya salieron cuando aparece el error, así que no
    hay 500 posible: lo único que se puede hacer es emitir un evento de error
    prolijo y cerrar. Sin esto, el cliente ve la conexión cortarse sin motivo —o
    peor, el texto de la excepción— y el front se queda colgado esperando.

    Es TAMBIÉN el lugar donde se loguea la telemetría, y tiene que ser acá: el
    registro se termina de llenar recién cuando el stream se agota, así que
    loguear en `ask_stream` dejaría una línea con el catálogo y el retrieval y
    sin un solo token — los contadores viajan en el último chunk.
    """
    import json

    try:
        yield from generation.answer_stream(pregunta, historial, tel=tel)
    except Exception as e:
        logger.exception("Fallo generando la respuesta (streaming)")
        _, mensaje = _clasificar_falla(e)
        tel["error"] = type(e).__name__
        yield f"data: {json.dumps({'type': 'error', 'message': mensaje})}\n\n"
        yield 'data: {"type": "done"}\n\n'
    finally:
        # El `finally` de un generador corre también cuando el cliente CORTA a
        # mitad del stream (ahí llega un GeneratorExit). Eso no es un efecto
        # colateral molesto: es la única forma de enterarse de las conversaciones
        # que la gente abandona antes de que el bot termine de responder.
        logger.info(telemetria.linea(tel))
