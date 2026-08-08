"""
config.py — Configuración central del pipeline RAG.

Único lugar donde viven los parámetros compartidos por la ingesta, el retrieval
y la generación. Antes estaban duplicados en ingest.py y query.py; al aparecer
el tercer consumidor (generation.py) se centralizan acá — regla de tres.
"""
import os
from pathlib import Path

from dotenv import load_dotenv

# Raíz del proyecto = la carpeta que contiene al paquete `rag/`.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Cargamos el .env del proyecto con ruta EXPLÍCITA. Así funciona sin importar
# desde qué carpeta se ejecute el script (evita el bug de `load_dotenv()` a secas,
# que busca el .env relativo al script y no al proyecto).
load_dotenv(PROJECT_ROOT / ".env")


def _resolver(ruta: str) -> Path:
    """Resuelve una ruta relativa contra la raíz del proyecto (no contra el cwd)."""
    p = Path(ruta)
    return p if p.is_absolute() else (PROJECT_ROOT / p)


# ─── Rutas ────────────────────────────────────────────────────────────────────
# El default apunta al corpus ACTIVO (la mueblería). No es un detalle cosmético:
# mientras el default fue `docs/`, correr la ingesta sin variables de entorno
# reconstruía en silencio un corpus que ya nadie consultaba, y el golden set
# medía ese corpus fantasma. El default tiene que ser lo que corre en producción.
DOCS_DIR = _resolver(os.getenv("DOCS_DIR", "docs-hermanos-jota"))
CHROMA_PERSIST_DIR = str(_resolver(os.getenv("CHROMA_PERSIST_DIR", "chroma_db")))

# Origen de documentos (Camino B — Cloud Storage). Si GCS_BUCKET tiene valor,
# la ingesta lee los documentos de ese bucket; si está vacío, lee de DOCS_DIR
# (local). Así se desarrolla gratis en local y se usa el bucket en el deploy,
# sin cambiar una línea de código: solo cambia una variable de entorno.
GCS_BUCKET = os.getenv("GCS_BUCKET", "").strip()

# ─── Base vectorial ───────────────────────────────────────────────────────────
# Nombre de la colección, parametrizable por env. Permite tener varias colecciones
# separadas por dominio (p. ej. 'faq' vs 'catalogo') sin tocar código: se ingesta
# y se consulta cada una seteando COLLECTION_NAME.
# El default es el de producción, en pareja con DOCS_DIR: corpus y colección se
# mueven juntos o el retrieval busca en un índice que no corresponde al corpus.
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "hermanos-jota")

# ─── Embeddings ───────────────────────────────────────────────────────────────
# Multilingüe (español incluido), 384 dims, corre en CPU. DEBE ser el mismo
# modelo en la ingesta y en el retrieval, o los vectores no serían comparables.
#
# OJO: es multilingüe y eso NO es negociable — el corpus está en español. La
# familia "MiniLM" tiene varios modelos y el más conocido, `all-MiniLM-L6-v2`
# (el que trae chromadb por defecto en su embedding function ONNX), es SOLO
# INGLÉS. Son nombres parecidos y modelos incomparables: 6 capas contra 12,
# vocabulario de 30k contra 250k. Cambiar a ese no bajaría el arranque, destruiría
# el retrieval.
EMBEDDING_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"

# Tope de tokens del modelo. Los textos más largos se truncan acá.
#
# Vive en la config y no dentro del encoder porque el ONNX exportado NO lo
# incluye: es una decisión del pipeline de sentence-transformers, no del grafo.
# Si el encoder trunca en otro punto, los textos largos dan vectores distintos y
# los cortos siguen coincidiendo — o sea que el bug pasa los tests fáciles.
EMBEDDING_MAX_SEQ = 128

# Carpeta del modelo exportado a ONNX. El runtime usa ESTO, no
# sentence-transformers: importar torch costaba 1,49 s y cargar el modelo 5,56 s,
# contra 0,08 s del encode. Se genera con `python scripts/export_onnx.py`.
ONNX_MODEL_DIR = Path(os.getenv("ONNX_MODEL_DIR", "./models/onnx")).resolve()

# ─── Precalentado ─────────────────────────────────────────────────────────────
# Si está en true, el arranque carga el modelo, Chroma, BM25 y el cliente de Gemini
# ANTES de aceptar tráfico, en vez de dejarlo para la primera petición real.
#
# Medido en Cloud Run: el contenedor levantaba y `/health` respondía en 3 ms, pero
# el primer `POST /ask` tardaba 10.685 ms —~9,9 s eran esa carga perezosa—. Peor
# todavía con el keepalive: mantenía la instancia viva pero VACÍA, porque `/health`
# no toca nada de eso, así que el primer visitante real pagaba igual.
#
# Se apaga en los tests (ver `tests/conftest.py`) y conviene apagarlo en local con
# `--reload`: recargar 465 MB en cada cambio de código hace insufrible iterar.
WARMUP_AL_ARRANCAR = os.getenv("WARMUP_ON_STARTUP", "true").strip().lower() == "true"

# ─── Chunking ─────────────────────────────────────────────────────────────────
CHUNK_SIZE_WORDS = 80
CHUNK_OVERLAP_WORDS = 15

# Piso de palabras para el ÚLTIMO chunk de una sección. Debajo de esto se pega al
# anterior de la misma sección en vez de quedar suelto.
#
# No es cosmético: un fragmento corto que cierra una sección casi siempre es un
# MATIZ del bloque de arriba ("los plazos se cuentan sobre productos en stock…"),
# y suelto pierde la señal que lo hacía encontrable. Medido en este corpus — el
# plazo de fabricación a medida quedaba en una cola de 22 palabras que rankeaba
# 9ª con una ventana de 5: el dato estaba ingestado y era irrecuperable igual.
# Ampliar la ventana a 8 no lo arreglaba; recomponer el chunk sí.
CHUNK_MIN_WORDS = 30

# ─── Retrieval ────────────────────────────────────────────────────────────────
# Cuántos chunks trae la búsqueda semántica por pregunta.
RETRIEVAL_N_RESULTS = 5

# Umbral mínimo de similitud (coseno, 0..1) entre la pregunta y el MEJOR chunk.
# Si ningún chunk lo supera, la pregunta se considera fuera del alcance de los
# documentos: no se llama al LLM y se responde el mensaje de "no disponible".
#
# CALIBRADO con el golden set (`python eval/run_eval.py --calibrar-umbral`, no
# gasta cuota). El resultado obliga a corregir lo que este comentario decía antes:
#
#     preguntas EN alcance   → mejor similitud: mínimo 0.357, máximo 0.771
#     preguntas FUERA        → 0.308 · 0.310 · 0.568
#
# Los conjuntos SE SOLAPAN. "¿Me recomendás un restaurante cerca del showroom de
# San Cristóbal?" puntúa 0.568 —más alto que 14 de las 22 preguntas legítimas—
# porque menciona el showroom y el barrio. NINGÚN umbral separa esos dos grupos.
#
# Conclusión, y es importante no confundirse: este umbral NO es lo que evita las
# alucinaciones. Lo que las evita es el grounding del prompt (`INSTRUCCION_SISTEMA`),
# comprobado en producción. El umbral es un filtro barato de primera línea que
# ahorra alguna llamada; tratarlo como red de seguridad es creerse protegido por
# algo que la medición dice que casi no frena.
#
# Se deja en 0.3 a propósito: subirlo a 0.33 atajaría dos negativos más, pero
# dejaría apenas 0.027 de margen contra la peor pregunta legítima — una pregunta
# nueva lo rompe. Un umbral que corta consultas válidas es peor que uno flojo.
RETRIEVAL_MIN_SIMILARITY = 0.3

# Reranking con MMR (Maximal Marginal Relevance): se recuperan N * MMR_POOL_FACTOR
# candidatos y se eligen N maximizando relevancia Y penalizando redundancia, para
# que una pregunta multi-tema traiga contexto de CADA tema (no 5 del dominante).
# MMR_LAMBDA balancea: 1.0 = solo relevancia (sin diversidad); 0.0 = solo diversidad.
MMR_POOL_FACTOR = 3
MMR_LAMBDA = 0.6

# ─── Rate limiting ────────────────────────────────────────────────────────────
# Backend del limitador: 'memory' (por instancia, gratis, default) o 'firestore'
# (distribuido entre instancias). Se elige por env RATE_LIMIT_BACKEND para no
# atar el local a GCP: en local queda en memoria; el deploy puede optar a Firestore.
#
# ⚠️ INVARIANTE QUE NO VIVE EN ESTE REPO: con 'memory', el límite es exacto SOLO
# si Cloud Run corre UNA instancia. El servicio está fijado en `maxScale=1` justo
# por eso. Si alguien lo sube sin pasar este backend a 'firestore', el límite por
# IP se multiplica por la cantidad de instancias EN SILENCIO —cada una lleva su
# propia cuenta— y ningún test lo ve, porque la config de escalado no está acá.
# Se eligió arreglar el supuesto (una instancia) antes que el contador: no hace
# falta un sistema distribuido para sostener una escala que este servicio no tiene.
RATE_LIMIT_BACKEND = os.getenv("RATE_LIMIT_BACKEND", "memory").strip().lower()

# ─── Token de servicio ────────────────────────────────────────────────────────
# Secreto compartido con el backend que consume esta API (el Express de la
# mueblería, que la usa como gateway). NO cierra /ask: lo que hace es DISTINGUIR
# a ese backend de un visitante de la demo pública.
#
# El motivo es concreto y se veía en producción: el backend llama desde UNA sola
# IP —la de su servidor—, así que bajo el rate limit por IP TODOS sus usuarios
# comparten un único bucket de RATE_LIMIT/minuto y se bloquean entre ellos. Con
# el token queda exento, porque ese backend ya aplica su propio rate limiting
# antes de reenviar la pregunta.
#
# Si queda vacío no hay canal de servicio y todo cliente cae en el carril
# público. Nunca un default: un token por defecto es un token público.
RAG_API_KEY = os.getenv("RAG_API_KEY", "").strip()

# En 'true', /ask EXIGE el token y la demo pública deja de responder. Queda en
# 'false' porque esa demo es parte de lo que el portfolio muestra; se pasa a
# true el día que la API deje de ser una vidriera y sea solo infraestructura.
RAG_REQUIRE_AUTH = os.getenv("RAG_REQUIRE_AUTH", "false").strip().lower() == "true"

# ─── Generación ───────────────────────────────────────────────────────────────
# Máximo de respuestas cacheadas en memoria. Una pregunta repetida no vuelve a
# llamar a Gemini (ahorra cuota). Acotado para no crecer sin límite.
GENERATION_CACHE_MAX = 256

# Cuántas preguntas de seguimiento sugiere el bot al final de cada respuesta.
# Se piden DENTRO de la misma llamada a Gemini → no gastan cuota adicional.
SUGERENCIAS_N = 3

# ─── Catálogo de productos (segunda fuente de contexto) ───────────────────────
# URL de la API de productos. Si está vacía, la feature queda APAGADA y el RAG
# responde solo con los documentos: un despliegue sobre otro corpus (uno que no
# tenga tienda detrás) sigue funcionando sin tocar código.
# En el deploy de la mueblería: CATALOG_API_URL=https://<backend>/api/productos
CATALOG_API_URL = os.getenv("CATALOG_API_URL", "").strip()

# Base para resolver las imágenes de producto. La API devuelve `imagenUrl`
# RELATIVA ("/images/Sillón Copacabana.png"), y esa ruta NO se resuelve contra la
# API sino contra el SITIO PÚBLICO de la tienda — comprobado: contra el host de
# la API da 404, contra el del sitio da 200. Por eso es una variable aparte y no
# se deriva del origen de CATALOG_API_URL: son dos hosts distintos.
# Vacía = no se exponen imágenes absolutas (mejor sin foto que con foto rota).
CATALOG_IMAGE_BASE = os.getenv("CATALOG_IMAGE_BASE", "").strip()

# Segundos que vale el catálogo cacheado antes de volver a pedirlo. Los precios
# no cambian entre dos preguntas seguidas; 5 min es un balance sano entre
# frescura y no martillar la API de productos.
CATALOG_TTL_SECONDS = int(os.getenv("CATALOG_TTL_SECONDS", "300"))

# Timeout del GET al catálogo. 15s y no 5s por un motivo medido en producción: los
# backends de tier gratuito (Render, Fly) SE DUERMEN tras ~15 min sin tráfico y
# tardan decenas de segundos en despertar. Con 5s se cortaba siempre en el primer
# pedido del día. Sigue siendo un techo: si el backend está frío de verdad, se
# responde sin catálogo (y el prompt lo prohíbe inventar, ver AVISO_SIN_CATALOGO).
CATALOG_TIMEOUT = float(os.getenv("CATALOG_TIMEOUT", "15"))

# ─── Límites del payload (defensa de cuota) ───────────────────────────────────
# En una API REST común un string largo es solo un string largo. Acá TODO lo que
# entra termina adentro de un prompt que se paga, así que un texto sin tope es
# cuota de Gemini quemada. Estos límites son la primera línea de defensa, y se
# aplican en el borde HTTP (Pydantic) antes de tocar nada.
MAX_QUESTION_CHARS = int(os.getenv("MAX_QUESTION_CHARS", "2000"))

# Cuántos turnos previos se aceptan y cuánto puede pesar cada uno. Pocos turnos
# pero gigantes es el mismo ataque con otra forma: hay que acotar las dos cosas.
MAX_HISTORIAL_TURNOS = int(os.getenv("MAX_HISTORIAL_TURNOS", "8"))
MAX_TURNO_CHARS = int(os.getenv("MAX_TURNO_CHARS", "2000"))

# ─── Contextualización de la consulta (multi-turno) ───────────────────────────
# Cuántas preguntas previas se anteponen a la CONSULTA DE BÚSQUEDA (no al prompt)
# para que una pregunta de seguimiento tenga tema. "¿Y para la tapicería?" sin la
# palabra "garantía" recupera la sección equivocada; con la pregunta anterior
# adelante, no. Es 1 por default: más turnos diluyen el embedding.
CONTEXTO_QUERY_TURNOS = int(os.getenv("CONTEXTO_QUERY_TURNOS", "1"))

# Tope del contexto que se antepone. Una consulta enorme deja de parecerse a
# nada: el embedding promedia tanto que pierde el tema.
MAX_QUERY_CONTEXTO_CHARS = int(os.getenv("MAX_QUERY_CONTEXTO_CHARS", "200"))

# Tope por campo del catálogo. Es la única fuente del prompt que NO controlamos
# (viene de una API externa): si ese backend se compromete, su texto entra crudo.
CATALOG_MAX_CAMPO_CHARS = int(os.getenv("CATALOG_MAX_CAMPO_CHARS", "600"))

# Techo del carril de servicio. Antes estaba EXENTO del limitador, y exento no es
# lo mismo que ilimitado: si el token se filtra, alguien vacía la cuota gratis de
# una sentada. Un techo generoso da el mismo beneficio (que el backend no compita
# con sus propios usuarios por el bucket de una IP) sin dejar la puerta abierta.
RATE_LIMIT_SERVICIO = int(os.getenv("RATE_LIMIT_SERVICIO", "300"))

# ─── LLM (Google Gemini, tier gratis) ─────────────────────────────────────────
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")

# Timeout de la llamada a Gemini, en MILISEGUNDOS (lo que espera el SDK). Sin
# esto, una llamada colgada retiene el worker hasta el tope de Cloud Run (300s):
# un worker tomado es un usuario menos atendido.
GEMINI_TIMEOUT_MS = int(os.getenv("GEMINI_TIMEOUT_MS", "60000"))

# Temperatura del modelo. En 0 por dos motivos que van juntos:
#   1. Producción: un RAG grounded no quiere creatividad, quiere que repita la
#      fuente. La variación libre es exactamente por donde se cuela una invención.
#   2. Medición: sin temperatura explícita se usa el default del modelo (alto), y
#      dos corridas idénticas del golden set daban veredictos distintos. Con ese
#      ruido, una diferencia chica en el promedio no significa nada — se detectó
#      al arreglar un bug real y ver que el número agregado no se movía.
GEMINI_TEMPERATURE = float(os.getenv("GEMINI_TEMPERATURE", "0"))
# Alias '-latest': apunta siempre al flash-lite actual, así no se jubila de golpe
# como los modelos de versión fija (ver bitácora, Sprint 3).
GEMINI_MODEL = "gemini-flash-lite-latest"

# ─── Router / tool calling (ver rag/router.py) ────────────────────────────────
# Con esto en true, el catálogo SALE del prompt y se le ofrece al modelo como una
# herramienta que pide solo cuando la pregunta la necesita.
#
# MEDIDO sobre el golden set completo (no estimado — leyendo usage_metadata):
#   tokens de entrada  104.842 -> 87.221  (-17%)
#   llamadas al LLM         41 -> 49      (+20%)
# El saldo es NEGATIVO en el recurso que escasea: el tier gratis limita
# PETICIONES (500/día), no tokens. Ver la tabla completa en rag/router.py.
#
# Default FALSE, y no es timidez: el router cambia el camino de generación, así
# que prenderlo por defecto haría que la próxima corrida del eval mida un sistema
# distinto del que produjo el baseline. Se prende para medir (`ROUTER_ENABLED=true
# python eval/run_eval.py`), se compara contra el número viejo, y recién ahí se
# decide. El mismo criterio que se usó con los modos de retrieval.
ROUTER_ENABLED = os.getenv("ROUTER_ENABLED", "false").strip().lower() == "true"

# ─── Tarifas para el costo estimado por request (ver rag/telemetria.py) ───────
# En 0 por default, y ES LA RESPUESTA CORRECTA acá: este servicio corre en el
# tier GRATIS de Gemini, sin tarjeta. El costo real de una request es cero.
#
# No se hardcodea la lista de precios del proveedor a propósito. Cambia sin
# avisar, y un número desactualizado en un tablero es peor que un campo vacío:
# el vacío se nota, el número viejo se cree. Vive en el entorno, que es donde
# vive todo lo que depende del plan contratado y no del código.
#
# El día que el servicio pase a un tier pago se setean estas dos variables y el
# campo `costo_usd` de los logs empieza a valer, sin tocar una línea de código.
GEMINI_USD_POR_MILLON_IN = float(os.getenv("GEMINI_USD_POR_MILLON_IN", "0"))
GEMINI_USD_POR_MILLON_OUT = float(os.getenv("GEMINI_USD_POR_MILLON_OUT", "0"))
