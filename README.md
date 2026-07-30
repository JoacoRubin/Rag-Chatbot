# RAG Pipeline sobre documentos propios

API de **Retrieval-Augmented Generation**: responde preguntas en lenguaje natural usando
documentos propios como fuente de verdad (*grounded*), no el conocimiento general del LLM.
Si la respuesta no está en los documentos, lo dice — no inventa. Proyecto de portfolio que
integra **Data Engineering**, **AI Engineering** y **Cloud / DevOps**.

## 🚀 Demo en vivo

**Chat web:** https://rag-api-505192322875.southamerica-east1.run.app/
· **Swagger:** [`/docs`](https://rag-api-505192322875.southamerica-east1.run.app/docs)

El corpus cargado es el de **Hermanos Jota**, una mueblería: políticas de envíos, garantía,
pagos y devoluciones. Probá con *"¿Qué cubre la garantía?"* o *"¿Cuál es el sillón más caro
del catálogo?"*. Cada respuesta incluye las **fuentes** de las que salió (trazabilidad).

## Arquitectura

```
docs (Cloud Storage) ──▶ ingest ──▶ Chroma ──┐
                   chunk+embeddings          ├──▶ FastAPI /ask ──▶ Gemini ──▶ respuesta
API de productos ────────────────────────────┘      retrieval      (grounded)   + fuentes
        (catálogo en vivo)
```

- **Ingesta desacoplada** — lee documentos desde **Cloud Storage** (o la carpeta local de
  `DOCS_DIR`), los divide en chunks respetando líneas, genera embeddings con
  `sentence-transformers` y los persiste en **Chroma**. El pipeline de datos corre separado
  del deploy.
- **Retrieval híbrido** — combina similitud semántica (embeddings) con BM25 (palabras
  exactas) vía *Reciprocal Rank Fusion*, y reordena con **MMR** para que una pregunta de
  varios temas traiga contexto de cada uno, no cinco fragmentos del dominante.
- **Dos fuentes de contexto** — los documentos resuelven *"¿qué dice la política sobre X?"*;
  el **catálogo en vivo** (API de productos, completo en el prompt) resuelve *"¿cuál es el
  más caro?"*, que el retrieval no puede contestar: trae los K más parecidos, no el máximo
  de una columna. Si la API de productos se cae, el bot sigue respondiendo políticas.
- **LLM grounded** — `POST /ask` arma el prompt con ese contexto y llama a **Gemini**.
  Responde SOLO desde las fuentes; si algo no está, lo dice. `POST /ask/stream` devuelve lo
  mismo token a token (SSE), más los productos recomendados y preguntas de seguimiento.
- **Deploy** — imagen Docker en **Cloud Run** (São Paulo), buildeada con **Cloud Build**,
  API key gestionada en **Secret Manager**.

## Stack

| Capa         | Tecnología                                              |
|--------------|---------------------------------------------------------|
| Embeddings   | `sentence-transformers` (multilingüe, local, gratis)    |
| Vector store | `chromadb`                                              |
| API          | `fastapi` + `uvicorn`                                    |
| LLM          | Google Gemini (`gemini-flash-lite-latest`, tier gratis) |
| Contenedor   | Docker (torch CPU-only)                                  |
| Cloud        | GCP — Cloud Storage · Cloud Run · Cloud Build · Secret Manager |

## Setup local

```bash
python -m venv .venv && .venv\Scripts\activate     # Windows PowerShell
pip install -e .
cp .env.example .env                                # completar GEMINI_API_KEY
python scripts/run_ingest.py                        # ingesta (docs-hermanos-jota/ local)
uvicorn api.main:app --reload                       # http://127.0.0.1:8000
pytest -q                                           # suite de tests
```

Origen flexible: por defecto lee la carpeta de `DOCS_DIR`; con `GCS_BUCKET` seteada, lee de
Cloud Storage — mismo código, sin cambios. `DOCS_DIR` y `COLLECTION_NAME` se mueven en
pareja: apuntarlos a dominios distintos ingesta un corpus adentro de la colección de otro.

## Estructura

```
rag/       config · ingest · retrieval · generation · catalog   (núcleo importable)
api/       main.py — FastAPI: POST /ask, /ask/stream, GET /health
api/static index.html — chat web servido desde la misma API (sin CORS)
scripts/   run_ingest · query · ask                    (entry points de CLI)
eval/      golden set + métricas de calidad del RAG (retrieval hit, LLM-as-judge)
tests/     suite de tests (pytest)
```

## Qué demuestra

- **Data Engineering** — pipeline reproducible de ingesta, procesamiento y almacenamiento
  de datos no estructurados, con origen en Cloud Storage.
- **AI Engineering** — embeddings, búsqueda semántica, prompt engineering y *grounding*
  con un LLM en producción (no un notebook).
- **Cloud / DevOps** — containerización y deploy en un servicio administrado con gestión
  de secretos e infraestructura mínima documentada.
