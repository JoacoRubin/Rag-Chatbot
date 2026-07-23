# ==============================================================================
# Dockerfile — API RAG (FastAPI + Chroma + sentence-transformers + Gemini)
#
# Estrategia: imagen autocontenida. El modelo de embeddings y la base vectorial
# quedan HORNEADOS dentro de la imagen durante el build, así el contenedor
# arranca sin depender de internet ni de un volumen externo. Pensado para correr
# en Cloud Run (Sprint 5), donde el disco es efímero y el arranque debe ser ágil.
# ==============================================================================

# Python 3.11 slim: liviano y con wheels estables en Linux. Usamos 3.11 (no la
# 3.14 de la máquina local) para no pelear con wheels de torch/chromadb.
FROM python:3.11-slim

# PYTHONUNBUFFERED  -> los logs salen en tiempo real (clave para ver logs en Cloud Run)
# PYTHONDONTWRITEBYTECODE -> no genera .pyc, imagen más limpia
# PIP_NO_CACHE_DIR  -> pip no guarda su cache, imagen más chica
# HF_HOME           -> ruta FIJA donde se cachea el modelo de embeddings, para
#                      que el build lo hornee y el runtime lo lea del mismo lugar
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.hf_cache

WORKDIR /app

# ─── 1) torch CPU-only ────────────────────────────────────────────────────────
# torch es, de lejos, la dependencia más pesada. La versión por defecto trae
# librerías de CUDA (GPU) que NO sirven en Cloud Run (no hay GPU) e inflan la
# imagen ~1.5 GB. Instalamos la variante CPU desde el índice oficial de PyTorch.
# Va en su propia capa: mientras no cambie, Docker la cachea entre builds.
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu

# ─── 2) Código + dependencias ─────────────────────────────────────────────────
# Copiamos el proyecto e instalamos en modo editable (-e), igual que en local.
# Es intencional: config.py resuelve las rutas (docs/, chroma_db/) contra la
# raíz del paquete; el modo editable mantiene esa raíz en /app y los paths
# siguen funcionando idénticos a como corren en tu máquina.
COPY pyproject.toml ./
COPY rag/ ./rag/
COPY api/ ./api/
COPY scripts/ ./scripts/
COPY docs/ ./docs/
RUN pip install -e .

# ─── 3) Hornear la base vectorial ─────────────────────────────────────────────
# Corremos la ingesta EN EL BUILD. Esto hace dos cosas de una: descarga y cachea
# el modelo de embeddings en HF_HOME, y genera chroma_db/ con los documentos de
# docs/. La ingesta NO usa el LLM, así que no necesita GEMINI_API_KEY acá.
RUN python scripts/run_ingest.py

# ─── 4) Arranque ──────────────────────────────────────────────────────────────
# Cloud Run inyecta el puerto en la variable $PORT (default 8080). host 0.0.0.0
# para aceptar conexiones desde fuera del contenedor.
#
# Forma JSON (exec form) para que las señales del sistema (SIGTERM que Cloud Run
# manda al apagar) lleguen directo a uvicorn y haga un shutdown ordenado. Como la
# exec form NO expande variables, envolvemos en `sh -c`; el `exec` hace que
# uvicorn REEMPLACE al shell y reciba la señal él mismo (sin exec, uvicorn queda
# como hijo del shell y nunca se entera del SIGTERM).
EXPOSE 8080
CMD ["sh", "-c", "exec uvicorn api.main:app --host 0.0.0.0 --port ${PORT:-8080}"]
