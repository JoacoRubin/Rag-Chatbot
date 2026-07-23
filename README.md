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
| LLM          | Google Gemini API (tier gratis)    |
| Contenedor   | Docker                             |
| Cloud        | GCP — Cloud Storage, Cloud Run, Cloud Build |

---

## Estructura

```
.
├── rag/                  # NÚCLEO del RAG (paquete importable)
│   ├── config.py         #   configuración central (modelo, colección, rutas, LLM)
│   ├── ingest.py         #   docs → chunks → embeddings → Chroma
│   ├── retrieval.py      #   búsqueda semántica sobre Chroma
│   └── generation.py     #   prompt + llamada a Gemini (Sprint 3)
├── api/                  # capa de entrega HTTP
│   └── main.py           #   FastAPI, endpoint POST /ask (Sprint 3)
├── scripts/              # entry points de CLI
│   ├── run_ingest.py     #   corre la ingesta
│   └── query.py          #   prueba el retrieval (sin LLM)
├── docs/                 # documentos de ejemplo para ingestar
├── deploy/               # comandos de deploy en GCP (Sprint 5)
├── pyproject.toml        # dependencias + empaquetado (pip install -e .)
├── requirements.txt      # atajo: instala el proyecto en modo editable
├── .env.example          # plantilla de variables de entorno
├── README.md             # este archivo (overview + bitácora)
└── CLAUDE.md             # contexto y plan del proyecto
```

Cada archivo tiene **una** responsabilidad. La config vive en un solo lugar
(`rag/config.py`) y el retrieval se reutiliza entre el script de prueba y la API.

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

# 3. Instalar el proyecto (deja `rag` y `api` importables desde cualquier carpeta)
pip install -r requirements.txt    # equivale a: pip install -e .

# 4. Configurar variables de entorno
cp .env.example .env               # y completar GEMINI_API_KEY

# 5. Correr la ingesta y probar la búsqueda
python scripts/run_ingest.py
python scripts/query.py "¿cómo hago un deploy a producción?"
```

---

## Variables de entorno

| Variable            | Descripción                                   | Default        |
|---------------------|-----------------------------------------------|----------------|
| `GEMINI_API_KEY`    | Key de la API de Google Gemini (tier gratis)  | —              |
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

### Sprint 2 — Retrieval y tuning · `2026-07-22`

**Qué se hizo**
- `query.py`: script de prueba de retrieval. Recibe una pregunta por CLI, la embebe
  con el mismo modelo que la ingesta, y devuelve los top-N chunks de Chroma por
  similitud. Sin LLM todavía (se valida la búsqueda antes de sumar a Claude).

**Hallazgo (validación a mano)**
- Con el modelo inicial (`all-MiniLM-L6-v2`, angloparlante) y chunks de 200 palabras,
  la búsqueda acertó 2 de 3 preguntas en el puesto #1. La de "vacaciones" devolvió
  primero un chunk meta/genérico; el chunk correcto quedó #2.
- Causas identificadas: (1) el chunk con texto meta del documento contaminaba todos
  los rankings (boilerplate genérico ≈ cercano a todo); (2) chunks grandes mezclaban
  varias secciones y diluían la señal; (3) modelo angloparlante para contenido en español.

**Tuning aplicado**
- Modelo → `paraphrase-multilingual-MiniLM-L12-v2` (multilingüe, 384 dims).
- Chunks → 80 palabras / 15 de solape (antes 200 / 30), para aislar un tema por chunk.
- **Resultado: 3 de 3 preguntas correctas en el puesto #1.** El texto meta quedó
  aislado en su propio chunk y dejó de contaminar.

**Aprendizajes**
- Las distancias NO son comparables entre modelos distintos (cada modelo tiene su
  propia escala); solo vale el orden relativo dentro de una misma consulta.
- El nombre del modelo está duplicado en `ingest.py` y `query.py` y DEBE coincidir.
  En el Sprint 3, con `api/rag.py` como tercer consumidor, se extrae a un config
  compartido (regla de tres).
- Caveat científico: se cambiaron dos variables a la vez (modelo + chunk size); el
  mapa de chunks sugiere que el tamaño de chunk fue la palanca dominante.

**Próximo paso**
- Sprint 3 — API con LLM: `api/main.py` (FastAPI, `POST /ask`) + `rag/generation.py`
  (retrieval + llamada al LLM). Cierre del circuito pregunta → contexto → respuesta.

### Decisión — LLM: Claude → Google Gemini (tier gratis) · `2026-07-23`

**Qué se decidió**
- El LLM final pasa de Anthropic Claude (spec original) a **Google Gemini, tier gratuito**.
- Modelo verificado funcionando: **`gemini-flash-lite-latest`** (SDK `google-genai`).

**Por qué**
- Costo cero y **sin tarjeta de crédito** (traba real con pagos internacionales).
- A diferencia de un modelo local, el tier gratis de Gemini es **hosted**, así que se
  puede desplegar en Cloud Run y **cualquiera prueba la demo** — sin instalar nada.
- Ninguna API de LLM de producción es gratis; la única alternativa 100% gratis (local)
  es la más cara y difícil de compartir. Gemini free rompe ese dilema.

**Aprendizajes**
- Los modelos con versión fija se jubilan (`gemini-2.5-flash`, `gemini-1.5-flash`) o
  pierden el tier gratis (`gemini-2.0-flash`, cuota 0). El alias `-latest` evita eso.
- Las distancias del retrieval no se comparan entre modelos: sólo el orden importa.
- La arquitectura es **model-agnostic**: cambiar de LLM toca un solo módulo.

### Refactor — modularización en paquete `rag/` · `2026-07-23`

**Qué se hizo**
- Reorganización a un paquete `rag/` que separa responsabilidades: `config.py`,
  `ingest.py`, `retrieval.py` (y `generation.py` en el Sprint 3).
- **Config centralizada** en `rag/config.py`: se elimina la duplicación del modelo,
  la colección y las rutas que antes estaban en `ingest.py` y `query.py` (regla de tres).
- El retrieval queda **reutilizable** (lo usan `scripts/query.py` y la futura API);
  el modelo y la colección se cargan una sola vez (`lru_cache`).
- `pyproject.toml` + `pip install -e .`: imports limpios entre carpetas, sin hacks de path.
- CLI en `scripts/` (`run_ingest.py`, `query.py`); `requirements.txt` unificado.
- Verificado: ingesta y retrieval siguen funcionando igual en la estructura nueva.

**Próximo paso**
- Sprint 3 sobre esta base limpia: `rag/generation.py` (prompt + Gemini) y
  `api/main.py` (FastAPI `POST /ask`).

### Sprint 3 — API con LLM (circuito completo) · `2026-07-23`

**Qué se hizo**
- `rag/generation.py`: recupera contexto → arma el prompt → llama a Gemini
  (`gemini-flash-lite-latest`) → devuelve `{answer, sources}`.
- `api/main.py`: FastAPI con `POST /ask` ({"question"} → {"answer", "sources"})
  y `GET /health`. Swagger interactivo en `/docs`.
- `scripts/ask.py`: preguntar al RAG por CLI (circuito completo).
- Versiones de `fastapi`/`uvicorn` pineadas.

**Grounding (la decisión clave)**
- Instrucción de sistema estricta: responder SOLO con el contexto; si la respuesta
  no está, decir "Esa información no está en los documentos disponibles". No inventa.
- Verificado de punta a punta:
  - "¿cuántos días de vacaciones?" → responde "veintiún días" (de los documentos).
  - "¿cuánto es 4 + 8?" y "¿quién ganó el mundial 2022?" → los **rechaza**, aunque
    el modelo sepa la respuesta. Prueba de que sólo habla de la fuente de verdad.
- Cada respuesta incluye `sources` (trazabilidad: de qué archivo y chunk salió).

**Decisión de producto**
- Es un RAG **grounded** sobre documentos propios, NO un chatbot general. Rechazar lo
  que no está en la fuente es el objetivo cumpliéndose, no una limitación.

**Próximo paso**
- Sprint 4 — Dockerizar la API. Sprint 5 — Deploy en Cloud Run.
