"""
La base vectorial empaquetada tiene que corresponder al código de chunking.

Por qué existe este archivo. `chroma_db/` está en `.gitignore` (no viaja en el
repo) pero el `Dockerfile` la COPIA adentro de la imagen, a propósito: la ingesta
está desacoplada del deploy, la base se genera afuera leyendo de Cloud Storage y
se empaqueta ya construida. Es una decisión legítima y está documentada en
`.dockerignore`.

Lo que faltaba era el control de al lado. Como la base se arma afuera, lo que
termina adentro de la imagen es **lo que haya en la carpeta local al momento del
build**, y nada verificaba que esa base correspondiera al código de chunking
vigente. Un artefacto que se empaqueta sin comprobar que corresponde al código es
una bomba con temporizador silencioso: no falla el build, no falla ningún test,
falla producción y no avisa.

Dejó de ser teórico el día que cambió el chunking. Antes, la sección de plazos de
entrega se partía en 60 + 22 palabras y esa cola de 22 quedaba como chunk
huérfano: contenía el plazo de fabricación, rankeaba 9.º con una ventana de 5 y
volvía la pregunta irrespondible. Se arregló con `CHUNK_MIN_WORDS` y una
re-ingesta. Pero si mañana alguien buildea con la base vieja, **el chunk huérfano
vuelve** — y vuelve en silencio: los tests locales siguen verdes, `dato_hit_rate`
sigue en 1.0 contra la base vieja, y el bug reaparece solo en producción.

Estos tests corren local, en segundos y sin cuota. Se ponen rojos ANTES del build.
"""
import pytest

from rag import config, ingest, retrieval

# Necesitan la base vectorial YA INGESTADA, que está en .gitignore: un checkout
# limpio de CI no la tiene. Van al carril lento del pipeline —el que primero
# exporta el modelo e ingesta—, no al que corre en cada PR. Marcarlos no es
# aflojar el control: es ponerlo donde el artefacto que controlan existe. Corren
# igual antes de cada build, que es exactamente cuando importan.
pytestmark = pytest.mark.requiere_artefactos


def _documentos():
    """Los documentos fuente, o skip si no están (no es un fallo del código)."""
    if not config.DOCS_DIR.exists():
        pytest.skip(f"No existe {config.DOCS_DIR}: no hay contra qué comparar.")
    docs = ingest.load_documents(config.DOCS_DIR)
    if not docs:
        pytest.skip(f"No hay documentos legibles en {config.DOCS_DIR}.")
    return docs


def _chunks_esperados() -> set[tuple]:
    """Re-chunkea los documentos con la config VIGENTE, igual que `ingest.main()`."""
    esperados = set()
    for nombre, texto in _documentos():
        for i, frag in enumerate(ingest.chunk_document_estructurado(
                texto, config.CHUNK_SIZE_WORDS, config.CHUNK_OVERLAP_WORDS,
                config.CHUNK_MIN_WORDS)):
            esperados.add((nombre, i, frag["texto"]))
    return esperados


def _chunks_persistidos() -> set[tuple]:
    """Lo que hay REALMENTE en Chroma. Skip si no hay base ingestada.

    La ausencia total de base no es lo que este archivo vigila: eso lo caza el
    `COPY chroma_db/` del Dockerfile, que revienta el build de una. Acá se vigila
    la base DESACTUALIZADA, que es la que pasa desapercibida.
    """
    try:
        data = retrieval._coleccion().get(include=["documents", "metadatas"])
    except RuntimeError as e:
        pytest.skip(f"No hay colección ingestada: {e}")
    return {(m["fuente"], m["chunk"], d)
            for d, m in zip(data["documents"], data["metadatas"], strict=False)}


def test_la_cantidad_de_chunks_coincide_con_el_codigo():
    """Se chequea primero la cantidad porque el mensaje es mucho más claro que un
    diff de textos, y una diferencia de conteo ya alcanza para frenar el build."""
    esperados, persistidos = _chunks_esperados(), _chunks_persistidos()
    assert len(persistidos) == len(esperados), (
        f"La base tiene {len(persistidos)} chunks y el código genera "
        f"{len(esperados)}. La base quedó vieja respecto del chunking: "
        f"correr `python scripts/run_ingest.py` ANTES de buildear la imagen.")


def test_el_contenido_de_la_base_coincide_con_el_codigo():
    """Misma cantidad y distinto contenido es el caso más traicionero: el conteo
    tranquiliza y los textos son otros."""
    esperados, persistidos = _chunks_esperados(), _chunks_persistidos()
    faltan = esperados - persistidos
    sobran = persistidos - esperados
    assert not faltan and not sobran, (
        f"La base no corresponde al código de chunking.\n"
        f"  chunks que el código genera y NO están en la base: {len(faltan)}\n"
        f"  chunks en la base que el código YA NO genera:      {len(sobran)}\n"
        f"  ejemplo faltante: {sorted(faltan)[0][:2] if faltan else '—'}\n"
        f"  ejemplo sobrante: {sorted(sobran)[0][:2] if sobran else '—'}\n"
        f"Re-ingestar antes de buildear: python scripts/run_ingest.py")


def test_la_base_no_tiene_colas_huerfanas():
    """Guard directo contra el bug que motivó `CHUNK_MIN_WORDS`, comprobado sobre
    la base REAL y no sobre el resultado de la función.

    Es una verificación independiente de las dos de arriba: aquellas comparan la
    base contra el código, así que si el código volviera a permitir huérfanos las
    dos seguirían en verde —coincidirían en el error—. Esta mira el invariante en
    sí: ningún chunk que cierra una sección puede quedar por debajo del mínimo
    teniendo un hermano al que pegarse.
    """
    try:
        data = retrieval._coleccion().get(include=["documents", "metadatas"])
    except RuntimeError as e:
        pytest.skip(f"No hay colección ingestada: {e}")

    secciones: dict[tuple, list] = {}
    for doc, meta in zip(data["documents"], data["metadatas"], strict=False):
        clave = (meta["fuente"], meta.get("seccion", ""))
        secciones.setdefault(clave, []).append((meta["chunk"], doc))

    huerfanos = []
    for (fuente, seccion), items in secciones.items():
        if len(items) < 2:
            continue                      # sin hermano previo, no hay a qué pegarla
        _, ultimo = max(items, key=lambda x: x[0])
        if len(ultimo.split()) < config.CHUNK_MIN_WORDS:
            huerfanos.append(f"{fuente} / {seccion}: {len(ultimo.split())} palabras")

    assert not huerfanos, (
        "Hay colas huérfanas en la base: el último chunk de estas secciones quedó "
        f"por debajo de CHUNK_MIN_WORDS={config.CHUNK_MIN_WORDS} teniendo un chunk "
        f"anterior al que pegarse. Suelto pierde la señal que lo hace recuperable "
        f"(fue exactamente así como el plazo de fabricación se volvió "
        f"irrecuperable).\n  " + "\n  ".join(huerfanos))
