#!/usr/bin/env bash
#
# deploy.sh — Despliega rag-api en Cloud Run con los flags que el servicio NECESITA.
#
# Por qué existe. `gcp_commands.md` documenta el deploy como una serie de comandos
# sueltos para copiar y pegar, y ahí se perdía lo más importante: que algunos de
# esos flags no son preferencias sino INVARIANTES. `--max-instances=1` no está por
# ahorrar: el rate limit por IP usa un contador en memoria, y con más de una
# instancia cada una lleva su propia cuenta, así que el límite efectivo se
# multiplica EN SILENCIO (medido en producción con maxScale=3: el límite real era
# el triple). El propio documento lo admitía —"este invariante no está cubierto
# por ningún test: vive en la configuración de Cloud Run, no en el repo"—.
#
# Un comando que se copia y se pega es un comando al que alguien le va a sacar un
# flag "que no parecía importante". Acá los flags viajan juntos, el invariante se
# valida ANTES de aplicar nada, y se vuelve a validar DESPUÉS contra el servicio
# vivo.
#
# La validación NO está reescrita en bash: la hace `scripts/verificar_deploy.py`,
# que es lo que cubre `tests/test_deploy_invariantes.py`. Una sola implementación
# del invariante, y testeada.
#
# Uso:
#   ./deploy/deploy.sh v12                 # buildea y despliega la tag v12
#   ./deploy/deploy.sh v12 --sin-build     # despliega una imagen ya buildeada
#   ./deploy/deploy.sh --solo-verificar    # controla el servicio vivo, no toca nada
#
# NO crea infraestructura: el bucket, los secretos y el repositorio de Artifact
# Registry se crean una vez a mano con `gcp_commands.md`. Esto despliega.

set -euo pipefail

# ─── Configuración del servicio ───────────────────────────────────────────────
SERVICIO="rag-api"
REGION="southamerica-east1"
PROYECTO_REPO="southamerica-east1-docker.pkg.dev/project-04188e27-d274-44fa-aca/rag"
IMAGEN="${PROYECTO_REPO}/${SERVICIO}"

# ⚠️ MAX_INSTANCES=1 NO ES ARBITRARIO — ver el encabezado. Si alguna vez hay que
# subirlo, RATE_LIMIT_BACKEND tiene que pasar a "firestore" EN EL MISMO CAMBIO.
# El script aborta si se cambia uno sin el otro; no hace falta acordarse.
MAX_INSTANCES=1
RATE_LIMIT_BACKEND="memory"

# Concurrencia: el techo de daño no es max-instances solo, es max-instances ×
# concurrency (cuántas peticiones simultáneas atiende cada instancia).
CONCURRENCY=40

COLECCION="hermanos-jota"
SECRETOS="GEMINI_API_KEY,RAG_API_KEY"

RAIZ="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# ─── Argumentos ───────────────────────────────────────────────────────────────
TAG=""
SIN_BUILD=0
SOLO_VERIFICAR=0
for arg in "$@"; do
  case "$arg" in
    --sin-build)      SIN_BUILD=1 ;;
    --solo-verificar) SOLO_VERIFICAR=1 ;;
    -*)               echo "Opción desconocida: $arg" >&2; exit 2 ;;
    *)                TAG="$arg" ;;
  esac
done

# Elegir el intérprete NO es un detalle. `command -v python3` a secas resuelve en
# Windows al stub de la Microsoft Store, que no tiene ninguna dependencia del
# proyecto: el script moría en los tests de artefactos con un ModuleNotFoundError
# que no tiene nada que ver con el deploy. Orden de preferencia:
#   1. $PYTHON explícito, para quien tenga otro entorno
#   2. el .venv del repo, que es donde viven las dependencias
#   3. el del PATH, como último recurso
if [ -n "${PYTHON:-}" ]; then
  python="$PYTHON"
elif [ -x "$RAIZ/.venv/Scripts/python.exe" ]; then      # Windows
  python="$RAIZ/.venv/Scripts/python.exe"
elif [ -x "$RAIZ/.venv/bin/python" ]; then              # Linux / macOS
  python="$RAIZ/.venv/bin/python"
else
  python="$(command -v python3 || command -v python)"
fi

# Y se comprueba que ese intérprete pueda importar el proyecto ANTES de empezar.
# Sin esto el fallo aparece recién en el paso de los tests, con un traceback de
# import que manda a buscar el problema donde no está.
if ! "$python" -c "import chromadb, rag" 2>/dev/null; then
  echo "El intérprete '$python' no puede importar el proyecto." >&2
  echo "Activá el entorno o pasá PYTHON=/ruta/al/python ./deploy/deploy.sh <tag>" >&2
  exit 2
fi

# ─── Modo verificación: controla el servicio VIVO y no toca nada ──────────────
# Es el caso que ningún script de deploy puede atajar solo: alguien cambia la
# config a mano desde la consola de GCP y el repo nunca se entera.
if [ "$SOLO_VERIFICAR" -eq 1 ]; then
  exec "$python" "$RAIZ/scripts/verificar_deploy.py" \
    --servicio "$SERVICIO" --region "$REGION"
fi

if [ -z "$TAG" ]; then
  echo "Falta la tag de la imagen. Ej: ./deploy/deploy.sh v12" >&2
  exit 2
fi

# ─── 1. Validar ANTES de tocar nada ───────────────────────────────────────────
# Antes del build, no después: buildear tarda minutos y cuesta cuota de Cloud
# Build. Si la config está mal, que se sepa en el primer segundo.
echo "▶ Validando los invariantes de la configuración..."
"$python" "$RAIZ/scripts/verificar_deploy.py" --intencion \
  --max-instances "$MAX_INSTANCES" \
  --rate-limit-backend "$RATE_LIMIT_BACKEND" \
  --coleccion "$COLECCION" \
  --secretos "$SECRETOS"

# ─── 2. Controlar que la base vectorial corresponde al código ─────────────────
# El Dockerfile hace `COPY chroma_db/`, o sea que hornea en la imagen LO QUE HAYA
# en la carpeta local al momento del build. Una base vieja no rompe el build ni
# ningún test: rompe producción, en silencio. Estos tests son el control.
if [ "$SIN_BUILD" -eq 0 ]; then
  echo "▶ Controlando que la base vectorial corresponda al código de chunking..."
  (cd "$RAIZ" && "$python" -m pytest -m requiere_artefactos -q)
fi

# ─── 3. Build ─────────────────────────────────────────────────────────────────
if [ "$SIN_BUILD" -eq 0 ]; then
  echo "▶ Buildeando ${IMAGEN}:${TAG} con Cloud Build..."
  # El timeout largo es porque la etapa `builder` instala torch y exporta el
  # modelo a ONNX; con el default de 10 min se corta a la mitad.
  (cd "$RAIZ" && gcloud builds submit --tag "${IMAGEN}:${TAG}" --timeout=2400s)
fi

# ─── 4. Deploy ────────────────────────────────────────────────────────────────
# Los flags van TODOS juntos y explícitos. `gcloud run deploy` preserva lo que no
# se menciona, así que omitir uno no lo borra — pero tampoco lo garantiza, y eso
# es justamente lo que hace que una config se vaya corriendo de a poco.
echo "▶ Desplegando ${SERVICIO}..."
gcloud run deploy "$SERVICIO" \
  --image="${IMAGEN}:${TAG}" \
  --region="$REGION" \
  --max-instances="$MAX_INSTANCES" \
  --concurrency="$CONCURRENCY" \
  --update-env-vars "COLLECTION_NAME=${COLECCION},RATE_LIMIT_BACKEND=${RATE_LIMIT_BACKEND}" \
  --update-secrets "GEMINI_API_KEY=gemini-api-key:latest,RAG_API_KEY=rag-api-key:latest"

# ─── 5. Validar DESPUÉS, contra lo que quedó puesto de verdad ─────────────────
# No es redundante con el paso 1. Aquel valida la INTENCIÓN; este valida el
# RESULTADO. Entre los dos pasa gcloud, que puede aplicar algo distinto de lo
# pedido (un flag ignorado, una revisión previa que arrastra config).
echo "▶ Verificando la configuración que quedó aplicada..."
"$python" "$RAIZ/scripts/verificar_deploy.py" \
  --servicio "$SERVICIO" --region "$REGION"

echo "✔ Listo."
