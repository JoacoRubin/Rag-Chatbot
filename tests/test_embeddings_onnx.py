"""
El encoder ONNX tiene que producir los MISMOS vectores que `sentence-transformers`.

Por qué existe este archivo. El motor de embeddings se migró de
`sentence-transformers` (que arrastra torch) a ONNX Runtime, por el cold start:
medido en local y en caliente, arrancar el stack viejo costaba 10,97 s —1,49 s de
`import torch`, 3,84 s de `import sentence_transformers` y 5,56 s de cargar el
modelo— contra 0,08 s del encode en sí. El modelo no era lento: era lento de
ARRANCAR, y eso lo paga el primer visitante después de que Cloud Run escala a cero.

Lo que hace peligrosa a esta migración es que **es silenciosa**. Un encoder que
devuelve vectores parecidos-pero-no-iguales no rompe nada: la ingesta corre, la
API responde, los tests de chunking siguen verdes. Lo único que cambia es CUÁL
chunk queda primero — y eso solo se nota cuando alguien pregunta algo y recibe la
respuesta equivocada. La base vectorial ya persistida se vuelve incomparable con
las consultas nuevas, sin un solo error en el camino.

Por eso el gate es numérico y va ANTES de re-ingestar: si estos tests no pasan, la
migración se frena acá y no toca la base. `sentence-transformers` queda como
dependencia de DESARROLLO justamente para esto — es el oráculo contra el cual se
verifica, aunque ya no vaya al runtime ni a la imagen.

Tres cosas que son fáciles de arruinar y están explícitas abajo:
  - **mean pooling con máscara**: promediar incluyendo el padding da otro vector.
  - **sin normalizar**: el pipeline es `Transformer + Pooling`, NO tiene capa
    `Normalize` (la norma real ronda 4,5, no 1,0). Agregarla "porque queda
    prolijo" rompe la comparabilidad con lo que ya está en Chroma.
  - **truncar en 128 tokens**: es el `max_seq_length` del modelo. Los chunks son
    de ~95 palabras y en español con vocabulario XLM-R eso puede pasarse.
"""
import numpy as np
import pytest

from rag import config, embeddings

st = pytest.importorskip(
    "sentence_transformers",
    reason="sentence-transformers es el ORÁCULO de este test (dependencia de dev). "
           "Sin él no hay contra qué comparar, pero su ausencia no es un fallo del "
           "código de producción: el runtime ya no lo usa.")

# Además del oráculo necesitan el ONNX exportado (465 MB, en .gitignore). El
# `importorskip` de arriba cubre la falta de sentence-transformers; esto cubre la
# del modelo, que si no se manifiesta como un ERROR de runtime en vez de un skip.
# Van al carril lento, que exporta el modelo antes de correrlos.
pytestmark = pytest.mark.requiere_artefactos


# Tolerancia deliberadamente exigente. fp32 contra fp32 con los mismos pesos debe
# dar diferencias del orden de 1e-6; pedir 0,9999 deja margen para el ruido de
# punto flotante y NO para un error de implementación (un pooling mal hecho o una
# normalización de más caen muy por debajo de esto).
COSENO_MINIMO = 0.9999


@pytest.fixture(scope="module")
def oraculo():
    """El modelo original. Es la fuente de verdad, no el sujeto de prueba."""
    return st.SentenceTransformer(config.EMBEDDING_MODEL)


@pytest.fixture(scope="module")
def textos():
    """
    Texto REAL del corpus, no lorem ipsum.

    Importa que sean los chunks de verdad: el bug que este test busca aparece con
    acentos, nombres de producto y frases largas en español —justo lo que un
    fixture inventado en inglés no ejercita—.
    """
    from rag import ingest
    if not config.DOCS_DIR.exists():
        pytest.skip(f"No existe {config.DOCS_DIR}: no hay corpus real que usar.")
    docs = ingest.load_documents(config.DOCS_DIR)
    if not docs:
        pytest.skip(f"No hay documentos legibles en {config.DOCS_DIR}.")

    fragmentos = []
    for _, texto in docs:
        for frag in ingest.chunk_document_estructurado(
                texto, config.CHUNK_SIZE_WORDS, config.CHUNK_OVERLAP_WORDS,
                config.CHUNK_MIN_WORDS):
            fragmentos.append(frag["texto"])
    return fragmentos[:40]          # suficiente para detectar deriva, rápido de correr


def _coseno(a, b) -> float:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-10))


def test_los_vectores_coinciden_con_el_modelo_original(oraculo, textos):
    """El gate de la migración: mismo texto, mismo vector."""
    esperados = oraculo.encode(textos)
    obtenidos = embeddings.encode(textos)

    assert len(obtenidos) == len(esperados), (
        f"El encoder ONNX devolvió {len(obtenidos)} vectores y el original "
        f"{len(esperados)}: no están procesando el mismo lote.")

    peores = sorted(
        ((_coseno(o, e), i) for i, (o, e) in enumerate(zip(obtenidos, esperados, strict=False))))
    peor_cos, peor_i = peores[0]

    assert peor_cos >= COSENO_MINIMO, (
        f"El encoder ONNX NO reproduce al original.\n"
        f"  peor coseno: {peor_cos:.6f} (mínimo exigido {COSENO_MINIMO})\n"
        f"  en el chunk #{peor_i}: {textos[peor_i][:90]!r}\n"
        f"Sospechosos por orden de probabilidad: (1) el mean pooling no está "
        f"usando la attention mask, (2) se está normalizando de más, (3) la "
        f"truncación no es a {oraculo.max_seq_length} tokens.\n"
        f"NO re-ingestar hasta que esto pase: la base quedaría en un espacio "
        f"vectorial distinto al de las consultas.")


def test_las_dimensiones_son_las_que_espera_chroma(textos):
    """384 dims. Un cambio acá invalida toda la colección persistida de una."""
    vec = embeddings.encode(textos[0])
    assert np.asarray(vec).shape[-1] == 384, (
        f"El encoder devolvió {np.asarray(vec).shape[-1]} dimensiones y Chroma "
        f"tiene la colección armada con 384. No son mezclables.")


def test_no_normaliza_los_vectores(oraculo, textos):
    """
    El pipeline original es `Transformer + Pooling`, sin capa `Normalize`.

    Existe como test propio —y no como parte del de arriba— porque el coseno es
    CIEGO a la magnitud: si el encoder normalizara, el test de paridad seguiría en
    verde y la diferencia aparecería recién en `_mmr()`, que sí compara vectores
    entre sí. Un test que no puede fallar ante el bug que le toca no sirve.
    """
    norma_obtenida = float(np.linalg.norm(embeddings.encode(textos[0])))
    norma_esperada = float(np.linalg.norm(oraculo.encode(textos[0])))

    assert norma_obtenida == pytest.approx(norma_esperada, rel=1e-3), (
        f"La magnitud no coincide: ONNX da {norma_obtenida:.4f} y el original "
        f"{norma_esperada:.4f}. Si ONNX da ~1,0 hay una normalización de más — "
        f"este modelo NO la tiene.")


def test_trunca_igual_que_el_modelo_original(oraculo):
    """
    `max_seq_length` = 128 tokens. Un texto más largo tiene que cortarse IGUAL.

    Es el caso que más fácil se escapa: los textos cortos coinciden aunque la
    truncación esté mal, así que un test con frases de ejemplo pasa y el corpus
    real —con chunks de ~95 palabras en español, que en vocabulario XLM-R se
    pasan de 128 tokens— falla en producción.
    """
    largo = ("La mesa de comedor de madera maciza de nogal americano con acabado "
             "natural y patas torneadas a mano por nuestros artesanos ") * 12

    assert _coseno(embeddings.encode(largo), oraculo.encode(largo)) >= COSENO_MINIMO, (
        "Los textos largos divergen: la truncación no coincide con el "
        f"max_seq_length={oraculo.max_seq_length} del modelo original.")


def test_acepta_un_string_suelto_y_una_lista(textos):
    """
    `retrieval.search()` pasa un string y `ingest` pasa una lista. Las dos formas
    tienen que andar, y el string suelto tiene que devolver un vector 1-D —no un
    lote de uno—, porque `_cos()` lo usa directo contra los embeddings del corpus.
    """
    uno = np.asarray(embeddings.encode(textos[0]))
    lote = np.asarray(embeddings.encode([textos[0]]))

    assert uno.ndim == 1, f"Un string suelto devolvió shape {uno.shape}, se esperaba 1-D."
    assert lote.ndim == 2, f"Una lista devolvió shape {lote.shape}, se esperaba 2-D."
    assert _coseno(uno, lote[0]) >= COSENO_MINIMO, (
        "El mismo texto da distinto según se pase suelto o en lista.")
