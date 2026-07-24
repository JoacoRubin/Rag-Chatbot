# ==============================================================================
# Dockerfile — API RAG (FastAPI + Chroma + sentence-transformers + Gemini)
#
# Estrategia: imagen autocontenida con INGESTA DESACOPLADA. El modelo de
# embeddings se hornea en el build; la base vectorial (chroma_db) se construye
# APARTE —corriendo la ingesta, que lee los documentos de Cloud Storage— y se
# copia ya generada. Así el build no necesita credenciales de GCS, queda más
# rápido y barato, y refleja un patrón real: el pipeline de datos separado del
# deploy. Pensado para Cloud Run (disco efímero, arranque ágil).
# ==============================================================================

# Python 3.11 slim: liviano y con wheels estables en Linux.
FROM python:3.11-slim

# PYTHONUNBUFFERED  -> logs en tiempo real (para ver logs en Cloud Run)
# PYTHONDONTWRITEBYTECODE -> no genera .pyc, imagen más limpia
# PIP_NO_CACHE_DIR  -> pip no guarda su cache, imagen más chica
# HF_HOME           -> ruta FIJA donde se hornea el modelo de embeddings, para
#                      que el build lo deje cacheado y el runtime lo lea de ahí
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.hf_cache

WORKDIR /app

# ─── 1) torch CPU-only ────────────────────────────────────────────────────────
# La dependencia más pesada. La versión por defecto trae CUDA (GPU), inútil en
# Cloud Run e infla ~1.5 GB. La CPU va en su propia capa: Docker la cachea.
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu

# ─── 2) Código + dependencias ─────────────────────────────────────────────────
# Solo lo que sirve en runtime: el paquete rag/ y la API. La ingesta (scripts/)
# y los documentos (docs/) NO viajan a la imagen — la base ya viene construida.
COPY pyproject.toml ./
COPY rag/ ./rag/
COPY api/ ./api/
RUN pip install -e .

# ─── 3) Hornear el modelo de embeddings ───────────────────────────────────────
# Antes lo cacheaba la ingesta al correr en el build. Como ahora la ingesta va
# por fuera, descargamos el modelo explícitamente para que quede en HF_HOME y el
# runtime no tenga que bajarlo (sería lento y dependería de red en Cloud Run).
RUN python -c "from rag import config; from sentence_transformers import SentenceTransformer; SentenceTransformer(config.EMBEDDING_MODEL)"

# ─── 4) Copiar la base vectorial YA generada ──────────────────────────────────
# Ingesta desacoplada: la base se construye afuera (leyendo de Cloud Storage) y
# acá solo se empaqueta el artefacto. El bucket es la fuente de verdad de los
# documentos; esta imagen empaqueta el resultado de haberlos ingestado.
COPY chroma_db/ ./chroma_db/

# ─── 5) Arranque ──────────────────────────────────────────────────────────────
# Cloud Run inyecta el puerto en $PORT (default 8080). Forma JSON (exec form) con
# `exec` para que uvicorn reciba SIGTERM directo y haga shutdown ordenado.
EXPOSE 8080
CMD ["sh", "-c", "exec uvicorn api.main:app --host 0.0.0.0 --port ${PORT:-8080}"]
