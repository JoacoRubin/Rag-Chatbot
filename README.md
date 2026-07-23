# RAG Pipeline sobre documentos propios

Pipeline de ingesta de documentos que alimenta un **chatbot RAG** (Retrieval-Augmented
Generation): responde preguntas en lenguaje natural usando como fuente de verdad
documentos propios, en vez de depender solo del conocimiento del LLM.

Proyecto de portfolio que combina **Data Engineering** y **AI Engineering**.

---

## ¿Qué demuestra este proyecto?

- **Data Engineering** — pipeline de ingesta, procesamiento y almacenamiento de datos
  no estructurados, con un flujo reproducible de punta a punta.
- **AI Engineering** — embeddings, búsqueda semántica, prompt engineering e integración
  con un LLM en producción (no un notebook de prueba).
- **Cloud / DevOps** — containerización con Docker y deploy en un servicio administrado
  (Cloud Run), con infraestructura mínima documentada.

---

## Arquitectura

```
documentos ──▶ ingest.py ──▶ Chroma ──▶ FastAPI /ask ──▶ Claude API ──▶ respuesta
 (PDF/TXT)     chunk +       (vector      busca            genera
               embeddings     store)      contexto         la respuesta
```

1. **Ingesta** — lee PDF/TXT desde `docs/`, los divide en chunks con overlap y genera
   embeddings con `sentence-transformers`.
2. **Almacenamiento** — persiste los embeddings en una colección de **Chroma** local.
3. **Retrieval + LLM** — el endpoint `POST /ask` recibe una pregunta, busca los chunks
   más relevantes, arma un prompt con ese contexto y llama a **Claude** para responder.

Versión GCP (más adelante): documentos en **Cloud Storage**, API containerizada en
**Cloud Run**, imagen buildeada con **Cloud Build**.

---

## Stack

| Componente   | Tecnología                         |
|--------------|------------------------------------|
| Lenguaje     | Python 3.14 (ver nota en bitácora) |
| Embeddings   | `sentence-transformers` (local)    |
| Vector store | `chromadb` (local)                 |
| API          | `fastapi` + `uvicorn`              |
| LLM          | Anthropic Claude API               |
| Contenedor   | Docker                             |
| Cloud        | GCP — Cloud Storage, Cloud Run, Cloud Build |

---

## Estructura

```
.
├── README.md            # este archivo (overview + bitácora)
├── CLAUDE.md            # contexto y plan del proyecto
├── .env.example         # plantilla de variables de entorno
├── .gitignore
├── docs/                # documentos de ejemplo para ingestar
├── ingest/
│   └── requirements.txt # ingest.py llega en el Sprint 1
├── api/
│   └── requirements.txt # main.py + rag.py llegan en el Sprint 3
└── deploy/
    └── gcp_commands.md   # comandos de deploy (Sprint 5)
```

---

## Setup

```bash
# 1. Clonar y entrar al proyecto
git clone <url> && cd "Proyecto DATA + IA"

# 2. Crear y activar el entorno virtual
python -m venv .venv
source .venv/Scripts/activate      # Windows (Git Bash)
# .venv\Scripts\activate           # Windows (PowerShell)
# source .venv/bin/activate        # macOS / Linux

# 3. Configurar variables de entorno
cp .env.example .env               # y completar ANTHROPIC_API_KEY

# 4. Instalar dependencias (a partir del Sprint 1)
# pip install -r ingest/requirements.txt
```

---

## Variables de entorno

| Variable            | Descripción                                   | Default        |
|---------------------|-----------------------------------------------|----------------|
| `ANTHROPIC_API_KEY` | Key de la API de Claude                       | —              |
| `CHROMA_PERSIST_DIR`| Carpeta donde Chroma guarda la base vectorial | `./chroma_db`  |
| `DOCS_DIR`          | Carpeta de documentos a ingestar              | `./docs`       |

---

## Registro de avance (bitácora)

> Se actualiza con **cada commit e implementación**, para no perder nunca el contexto.
> Formato: qué se hizo, por qué, y qué decisiones/riesgos quedaron abiertos.

### Sprint 0 — Setup · `2026-07-22`

**Qué se hizo**
- `git init` con rama `main`.
- Estructura de carpetas: `ingest/`, `api/`, `docs/`, `deploy/`.
- Entorno virtual `.venv` (Python 3.14).
- `.gitignore` para Python (excluye `.venv`, `.env`, `chroma_db/`, caches de modelos).
- `.env.example` con las tres variables del proyecto.
- README con overview, arquitectura y esta bitácora.

**Decisiones y riesgos**
- 🟡 **Python 3.14 en lugar de 3.11 (spec original).** Se eligió usar la versión ya
  instalada en la máquina. **Riesgo asumido:** las wheels de `torch`/`chromadb` pueden
  no estar publicadas todavía para 3.14 (versión muy nueva). **Plan B documentado:** si
  el `pip install` falla en el Sprint 1, se baja a Python 3.11.

**Próximo paso**
- Sprint 1 — Ingesta: `ingest.py` (leer PDF/TXT → chunk → embeddings → Chroma).

### Sprint 1 — Ingesta y embeddings · `2026-07-22`

**Qué se hizo**
- `ingest/ingest.py`: lee `.txt`/`.pdf` de `docs/`, los parte en chunks con solape,
  genera embeddings con `sentence-transformers` y los persiste en Chroma.
- `ingest/requirements.txt` con versiones **pineadas** (verificadas en Python 3.14):
  `sentence-transformers==5.6.0`, `chromadb==1.5.9`, `pypdf==6.14.2`, `python-dotenv==1.2.2`.
- Documento de ejemplo `docs/manual-onboarding-ejemplo.txt` (6 secciones con hechos
  distintos, para poder validar el retrieval en el Sprint 2).
- Corrida verificada de punta a punta: 1 documento → 3 chunks → colección `documentos`
  en Chroma. Confirmado abriendo la base desde un cliente nuevo (no solo el log del script).

**Decisiones**
- ✅ **La apuesta por Python 3.14 salió bien.** Existe wheel nativa de `torch` para 3.14
  (`torch-2.13.0-cp314`). El riesgo documentado en el Sprint 0 quedó descartado; NO hizo
  falta el plan B (3.11).
- **Chunking por palabras** (200 palabras, 30 de solape), no por caracteres, para no
  cortar palabras al medio. El solape evita que una idea quede partida entre dos chunks.
- **Modelo `all-MiniLM-L6-v2`**: chico, rápido, corre en CPU, embeddings de 384 dims.
- **Rebuild limpio**: cada corrida borra y recrea la colección, así re-ejecutar no duplica.
- IDs de chunk estables: `nombre-archivo::índice`.

**Próximo paso**
- Sprint 2 — Retrieval: script que reciba una pregunta y devuelva los 3 chunks más
  relevantes de Chroma (todavía sin llamar al LLM).
