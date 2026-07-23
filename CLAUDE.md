# Contexto del proyecto: RAG Pipeline sobre documentos propios

## Propósito

Proyecto de portfolio que combina Data Engineering y AI Engineering. Es un pipeline de ingesta de documentos que alimenta un chatbot RAG (Retrieval-Augmented Generation): responde preguntas en lenguaje natural usando como fuente de verdad documentos propios, en vez de depender solo del conocimiento del LLM.

Objetivo del proyecto (no del código): demostrar en un portfolio de búsqueda laboral que la autora puede mover datos desde el origen hasta un formato consultable por IA (ingesta, procesamiento, almacenamiento) y a la vez integrar esos datos con un LLM de forma productiva (retrieval, prompt engineering, API).

## Qué hace el sistema

1. Ingesta documentos (PDF/TXT) desde una carpeta local (más adelante, desde un bucket de Cloud Storage).
2. Divide los documentos en fragmentos (chunks) y genera embeddings de cada fragmento.
3. Guarda los embeddings en una base vectorial (Chroma, local).
4. Expone una API HTTP con un endpoint `/ask` que:
   - recibe una pregunta en lenguaje natural,
   - busca en la base vectorial los fragmentos más relevantes para esa pregunta (retrieval),
   - arma un prompt con la pregunta + esos fragmentos como contexto,
   - se lo pasa a un LLM (Google Gemini, tier gratis) para que genere la respuesta final,
   - devuelve la respuesta.

## Arquitectura
┌──────────────────┐
documentos ──▶ │ ingest.py │
(PDF/TXT) │ chunk + embeddings│
└────────┬──────────┘
▼
┌──────────────────┐
│ Chroma │
│ (vector store │
│ local) │
└────────┬──────────┘
▼
pregunta ──▶ FastAPI /ask ──▶ busca contexto ──▶ Claude API ──▶ respuesta

Versión GCP (deploy real, más adelante en el proyecto): los documentos se suben a **Cloud Storage** en vez de leerse de una carpeta local, y la API corre containerizada en **Cloud Run**, buildeada con **Cloud Build**.

## Stack tecnológico

| Componente | Tecnología | Por qué |
|---|---|---|
| Lenguaje | Python 3.14 (spec original: 3.11) | estándar para Data/AI Engineering. Nota: se usa la 3.14 instalada en la máquina; si `torch`/`chromadb` no tienen wheels para 3.14 en el Sprint 1, plan B = bajar a 3.11 |
| Embeddings | `sentence-transformers` | corre local, gratis, sin depender de una API externa para esta parte |
| Vector store | `chromadb` | simple, local, sin costo — ideal para portfolio/demo |
| API | `fastapi` + `uvicorn` | liviano, estándar de facto para APIs en Python |
| LLM | Google Gemini API (tier gratis, `gemini-flash-lite-latest`) | genera la respuesta final usando el contexto recuperado. Se cambió de Claude a Gemini por costo cero y sin tarjeta; ver bitácora del README |
| Contenedor | Docker | empaquetado reproducible |
| Cloud | GCP — Cloud Storage (origen de docs), Cloud Run (deploy), Cloud Build (build de imagen) | continuidad con el stack de GCP ya conocido (Pub/Sub, BigQuery, Dataflow) |

Notas para quien implemente (Claude Code):
- No usar Vertex AI Vector Search por ahora — se deja como mejora futura documentada, no como parte de esta versión.
- Priorizar código simple, legible y bien comentado por encima de abstracciones innecesarias: el objetivo es que el código sea fácil de explicar en una entrevista.
- Cada script debe poder ejecutarse de forma independiente y con mensajes claros de error (es una pieza de portfolio, no debe fallar en silencio).

## Estructura de carpetasrag-portfolio-project/
├── README.md # overview, arquitectura, cómo correrlo
├── CLAUDE.md # este archivo
├── docs/ # documentos de ejemplo para ingestar
├── ingest/
│ ├── ingest.py # lee, chunkea, embebe, guarda en Chroma
│ └── requirements.txt
├── api/
│ ├── main.py # FastAPI: endpoint /ask
│ ├── rag.py # lógica de retrieval + llamada a Claude
│ └── requirements.txt
├── Dockerfile
├── .env.example
└── deploy/
└── gcp_commands.md # comandos gcloud para deploy real

## Componentes y su función

- **`ingest/ingest.py`**: lee todos los documentos de `docs/`, los divide en chunks (con overlap razonable para no cortar ideas a la mitad), genera embeddings con `sentence-transformers`, y los persiste en una colección de Chroma en disco.
- **`api/rag.py`**: lógica de negocio — dado un texto de pregunta, hace la búsqueda por similitud en Chroma, arma el prompt con el contexto recuperado, y llama a la API de Claude.
- **`api/main.py`**: app FastAPI, endpoint `POST /ask` (recibe `{"question": "..."}`, devuelve `{"answer": "...", "sources": [...]}`), y manejo de errores.
- **`Dockerfile`**: imagen liviana (python:3.11-slim), instala dependencias, copia el código, expone el puerto de la API.
- **`deploy/gcp_commands.md`**: comandos `gcloud` para crear el bucket de Cloud Storage, subir documentos, buildear la imagen con Cloud Build y desplegar en Cloud Run.

## Variables de entorno

- `GEMINI_API_KEY`: key de la API de Google Gemini (tier gratis). Se saca en https://aistudio.google.com/app/apikey (sin tarjeta).
- `CHROMA_PERSIST_DIR`: carpeta donde Chroma guarda la base vectorial (default `./chroma_db`).
- `DOCS_DIR`: carpeta de documentos a ingestar (default `./docs`).

## Plan de trabajo (sprints)

Trabajar un sprint por sesión: implementar, probar, corregir, commitear, y recién ahí pasar al siguiente.

### Sprint 0 — Setup
Objetivo: tener el entorno y el repo listos.
- Crear la carpeta del proyecto y correr `git init`.
- Abrir una terminal ahí y ejecutar `claude` para arrancar Claude Code.
- Prompt: *"Iniciá un proyecto Python para un RAG pipeline. Armá estructura de carpetas (ingest/, api/, docs/, deploy/), un entorno virtual, y un .gitignore para Python."*

### Sprint 1 — Ingesta y embeddings
Objetivo: poder convertir documentos en vectores.
- Poner 2-3 documentos de ejemplo (PDF o TXT) en `docs/`.
- Correr el script de ingesta y confirmar que la base vectorial se genera correctamente.
- Prompt: *"Armá ingest.py que lea PDFs/TXT de docs/, los divida en chunks, genere embeddings con sentence-transformers y los guarde en Chroma."*

### Sprint 2 — Retrieval
Objetivo: verificar que la búsqueda semántica trae los chunks correctos antes de meter el LLM.
- Probar con varias preguntas sobre los documentos de ejemplo.
- Revisar a mano si los resultados devueltos tienen sentido.
- Prompt: *"Armá un script de prueba que reciba una pregunta y devuelva los 3 chunks más relevantes de Chroma, sin llamar todavía al LLM."*

### Sprint 3 — API con LLM
Objetivo: cerrar el circuito completo: pregunta → contexto → respuesta.
- Levantar la API local y probarla con curl o Postman.
- Ajustar el prompt que se le pasa al LLM hasta que las respuestas sean consistentes.
- Prompt: *"Armá main.py con FastAPI, endpoint POST /ask que reciba una pregunta, busque contexto en Chroma y llame a la API de Claude para generar la respuesta."*

### Sprint 4 — Dockerizar
Objetivo: que el proyecto corra en un contenedor, no solo en tu máquina.
- Construir la imagen y correrla localmente.
- Confirmar que el endpoint responde igual que en local sin Docker.
- Prompt: *"Armá un Dockerfile para esta API FastAPI, optimizado y liviano."*

### Sprint 5 — Deploy en GCP
Objetivo: tenerlo corriendo en la nube, no solo local.
- Crear el bucket de Cloud Storage y subir los documentos ahí.
- Revisar cada comando antes de ejecutarlo, y desplegar la API en Cloud Run.
- Prompt: *"Dame los comandos gcloud para crear un bucket de Cloud Storage, subir documentos ahí, y deployar esta API en Cloud Run usando Cloud Build."*

### Sprint 6 — Documentación y pulido
Objetivo: que el proyecto quede presentable como pieza de portfolio.
- Escribir un README con arquitectura, instrucciones de setup y qué demuestra el proyecto.
- Opcional: sumar CI/CD con GitHub Actions o reemplazar Chroma por Vertex AI Vector Search.
- Prompt: *"Armá un README completo con arquitectura, instrucciones de setup y qué demuestra el proyecto."*

## Criterios de éxito (qué debe quedar demostrado al final)

- **Data Engineering**: pipeline de ingesta, procesamiento y almacenamiento de datos no estructurados, con un flujo reproducible de punta a punta.
- **AI Engineering**: uso de embeddings, búsqueda semántica, prompt engineering e integración con un LLM en producción (no solo un notebook de prueba).
- **Cloud/DevOps**: containerización con Docker y deploy en un servicio administrado (Cloud Run), con infraestructura mínima documentada.

## Mejoras futuras (fuera del alcance inicial, pero documentadas)

- Reemplazar Chroma por Vertex AI Vector Search para una versión 100% GCP-native.
- Agregar evaluación del RAG (RAGAS) para medir calidad de las respuestas.
- Sumar CI/CD con GitHub Actions (test → build → deploy automático).
- Agregar autenticación a la API antes de exponerla públicamente.