# RAG Pipeline sobre documentos propios

API de **Retrieval-Augmented Generation**: responde preguntas en lenguaje natural usando
documentos propios como fuente de verdad (*grounded*), no el conocimiento general del LLM.
Si la respuesta no está en los documentos, lo dice — no inventa. Proyecto de portfolio que
integra **Data Engineering**, **AI Engineering** y **Cloud / DevOps**.

## 🚀 Demo en vivo

**API pública:** https://rag-api-505192322875.southamerica-east1.run.app/docs

Probá `POST /ask` desde el Swagger (ej: *"¿Cuántos días de vacaciones tengo?"*). Cada
respuesta incluye las **fuentes** de las que salió (trazabilidad).

## Arquitectura

```
docs (Cloud Storage) ──▶ ingest ──▶ Chroma ──▶ FastAPI /ask ──▶ Gemini ──▶ respuesta + fuentes
                      chunk+embeddings  (vector store)   retrieval    (grounded)
```

- **Ingesta desacoplada** — lee documentos desde **Cloud Storage** (o `docs/` local), los
  divide en chunks respetando líneas, genera embeddings con `sentence-transformers` y los
  persiste en **Chroma**. El pipeline de datos corre separado del deploy.
- **Retrieval + LLM grounded** — `POST /ask` recupera los chunks más relevantes, arma un
  prompt con ese contexto y llama a **Gemini**. Responde SOLO desde los documentos.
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
python scripts/run_ingest.py                        # ingesta (docs/ local)
uvicorn api.main:app --reload                       # http://127.0.0.1:8000/docs
```

Origen flexible: por defecto lee `docs/`; con la variable `GCS_BUCKET` seteada, lee de
Cloud Storage — mismo código, sin cambios.

## Estructura

```
rag/       config · ingest · retrieval · generation   (núcleo importable)
api/       main.py — FastAPI: POST /ask, GET /health
scripts/   run_ingest · query · ask                    (entry points de CLI)
docs/      documentos a ingestar
```

## Qué demuestra

- **Data Engineering** — pipeline reproducible de ingesta, procesamiento y almacenamiento
  de datos no estructurados, con origen en Cloud Storage.
- **AI Engineering** — embeddings, búsqueda semántica, prompt engineering y *grounding*
  con un LLM en producción (no un notebook).
- **Cloud / DevOps** — containerización y deploy en un servicio administrado con gestión
  de secretos e infraestructura mínima documentada.
