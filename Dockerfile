# ==============================================================================
# Dockerfile — API RAG (FastAPI + Chroma + ONNX Runtime + Gemini)
#
# Estrategia: build MULTI-ETAPA con ingesta desacoplada.
#   · etapa `builder`: instala torch + transformers SOLO para exportar el modelo
#     de embeddings a ONNX. Nada de esto viaja a la imagen final.
#   · etapa final: onnxruntime + el .onnx exportado. Sin torch.
#
# Por qué. El runtime usaba `sentence-transformers`, que arrastra torch: medido en
# caliente, arrancar costaba 10,97 s (1,49 s import torch + 3,84 s import
# sentence_transformers + 5,56 s cargar el modelo) contra 0,08 s del encode. El
# modelo nunca fue lento — era lento de ARRANCAR, y ese arranque lo paga entero el
# primer visitante que llega después de que Cloud Run escala a cero. Con ONNX:
# **1,50 s**. De paso, la imagen baja de ~880 MB a ~460 MB porque los 418 MB
# comprimidos de torch se quedan en la etapa `builder`.
#
# La base vectorial (chroma_db) se sigue construyendo APARTE y se copia ya
# generada: el build no necesita credenciales de GCS y refleja un patrón real —el
# pipeline de datos separado del deploy—.
# ==============================================================================

# ─── Etapa 1: builder — exporta el modelo a ONNX ──────────────────────────────
FROM python:3.11-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /build

# torch CPU-only: la dependencia más pesada de todas, y la razón de ser de esta
# etapa. Va en su propia capa para que Docker la cachee entre builds locales.
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu

# Lo mínimo para correr el export: transformers trae los pesos, onnx serializa el
# grafo, python-dotenv lo necesita `rag/config.py` al importarse.
RUN pip install "transformers>=5" "onnx>=1.16" "python-dotenv>=1"

# `export_onnx.py` lee el nombre del modelo y el max_seq_length de `rag/config.py`:
# una sola fuente de verdad para el export y para el runtime.
COPY rag/config.py ./rag/config.py
COPY rag/__init__.py ./rag/__init__.py
COPY scripts/export_onnx.py ./scripts/export_onnx.py

RUN python scripts/export_onnx.py --destino /build/models/onnx


# ─── Etapa 2: runtime — sin torch ─────────────────────────────────────────────
FROM python:3.11-slim

# PYTHONUNBUFFERED       -> logs en tiempo real (para verlos en Cloud Run)
# PYTHONDONTWRITEBYTECODE-> no genera .pyc, imagen más limpia
# PIP_NO_CACHE_DIR       -> pip no guarda su cache, imagen más chica
# ONNX_MODEL_DIR         -> ruta ABSOLUTA del modelo exportado. Explícita a
#                           propósito: el default de config.py es relativo al CWD
#                           y bastaría con arrancar desde otro directorio para que
#                           el encoder no encuentre los pesos.
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    ONNX_MODEL_DIR=/app/models/onnx

WORKDIR /app

# ─── 1) Código + dependencias de runtime ──────────────────────────────────────
# Solo lo que sirve en runtime: el paquete rag/ y la API. La ingesta (scripts/) y
# los documentos NO viajan — la base ya viene construida.
# `pip install -e .` instala onnxruntime y tokenizers, NO torch: quedó en el
# extra `[export]`, que solo usa la etapa builder.
COPY pyproject.toml ./
COPY rag/ ./rag/
COPY api/ ./api/
RUN pip install -e .

# ─── 2) Modelo ONNX exportado en la etapa builder ─────────────────────────────
# 465 MB de pesos que llegan YA convertidos. Nada de descargarlos en runtime:
# eso metería una dependencia de red en el cold start, justo lo que se vino a
# eliminar.
COPY --from=builder /build/models/onnx ./models/onnx

# ─── 3) Base vectorial YA generada ────────────────────────────────────────────
# Ingesta desacoplada: la base se construye afuera y acá solo se empaqueta.
# `tests/test_base_vectorial_coherente.py` vigila que corresponda al chunking.
COPY chroma_db/ ./chroma_db/

# ─── 4) Arranque ──────────────────────────────────────────────────────────────
# Cloud Run inyecta el puerto en $PORT (default 8080). Forma exec con `exec` para
# que uvicorn reciba SIGTERM directo y haga shutdown ordenado.
EXPOSE 8080
CMD ["sh", "-c", "exec uvicorn api.main:app --host 0.0.0.0 --port ${PORT:-8080}"]
