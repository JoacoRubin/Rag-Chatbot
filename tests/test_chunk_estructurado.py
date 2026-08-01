"""
Tests de chunk_document_estructurado — metadata de sección (Tier 3.8).

Además de respetar bloques (como chunk_document), detecta los ENCABEZADOS de
sección (líneas de '===' que envuelven un título), los usa para etiquetar cada
chunk con su sección, y NO los emite como chunks (hoy ese '====' es ruido en el
índice). Nunca mezcla contenido de dos secciones distintas.

TDD: se escriben ANTES de la implementación (arrancan en rojo).
"""
from rag.ingest import chunk_document_estructurado


def test_asigna_a_cada_chunk_la_seccion_de_su_encabezado():
    texto = (
        "====\n1. VACACIONES\n====\n\n"
        "tenes 21 dias por año\n\n"
        "====\n2. BENEFICIOS\n====\n\n"
        "cobertura medica premium"
    )
    resultado = chunk_document_estructurado(texto, chunk_size=50, overlap=0)
    por_seccion = {c["seccion"]: c["texto"] for c in resultado}
    assert set(por_seccion) == {"1. VACACIONES", "2. BENEFICIOS"}
    assert "21 dias" in por_seccion["1. VACACIONES"]
    assert "cobertura medica" in por_seccion["2. BENEFICIOS"]


def test_no_mezcla_contenido_de_dos_secciones_aunque_entren_juntas():
    texto = "====\nA\n====\n\nuno dos tres\n\n====\nB\n====\n\ncuatro cinco seis"
    resultado = chunk_document_estructurado(texto, chunk_size=100, overlap=0)
    assert len(resultado) == 2
    assert resultado[0]["seccion"] == "A"
    assert resultado[1]["seccion"] == "B"


def test_las_lineas_de_igual_no_quedan_como_chunk():
    texto = "====\nSECCION\n====\n\ncontenido real aca"
    resultado = chunk_document_estructurado(texto, chunk_size=100, overlap=0)
    assert len(resultado) == 1
    assert "====" not in resultado[0]["texto"]
    assert resultado[0]["texto"] == "contenido real aca"


def test_sin_encabezados_la_seccion_es_none():
    resultado = chunk_document_estructurado("solo texto\n\nsin header", 100, 0)
    assert all(c["seccion"] is None for c in resultado)


# ─── Colas huérfanas: el fragmento que queda solo y se vuelve irrecuperable ───
# Bug real, encontrado midiendo. La sección "1. ZONAS Y PLAZOS DE ENTREGA" tiene
# un bloque de ~60 palabras y otro de ~22. Con el límite en 80, el segundo no
# entraba y quedaba SOLO como chunk propio:
#
#   "Los plazos se cuentan sobre productos en stock. Los muebles fabricados a
#    medida se entregan una vez terminada la producción (30 a 45 días hábiles)."
#
# Ese fragmento es un MATIZ del anterior: sin él arriba no tiene casi señal
# propia, ni léxica ni semántica. Resultado medido: rankeaba 9º con una ventana
# de 5, la pregunta "¿cuánto tardo en tener un mueble a medida?" nunca lo veía, y
# el LLM contestaba —con razón— que las fuentes no lo detallaban. Subir la
# ventana a 8 NO lo arreglaba: el problema no era cuántos chunks se traen, era
# que el dato vivía en un chunk que no se sostenía solo.


def test_la_cola_corta_de_una_seccion_se_pega_al_chunk_anterior():
    texto = (
        "1. ZONAS Y PLAZOS DE ENTREGA\n\n"
        + "palabra " * 70 + "\n\n"
        + "Los plazos se cuentan sobre productos en stock. Los muebles a medida "
          "se entregan una vez terminada la producción (30 a 45 días hábiles).\n"
    )
    chunks = chunk_document_estructurado(texto, chunk_size=80, overlap=0,
                                         min_words=30)
    assert len(chunks) == 1, "la cola quedó como chunk suelto"
    assert "30 a 45 días hábiles" in chunks[0]["texto"]
    assert "palabra" in chunks[0]["texto"], "perdió el contenido del chunk anterior"


def test_una_cola_larga_sigue_siendo_su_propio_chunk():
    """El merge es para fragmentos que no se sostienen solos. Uno con cuerpo
    propio se queda como está: si no, se desarma el chunking entero."""
    texto = ("1. SECCIÓN\n\n" + "alfa " * 70 + "\n\n" + "beta " * 60 + "\n")
    chunks = chunk_document_estructurado(texto, chunk_size=80, overlap=0,
                                         min_words=30)
    assert len(chunks) == 2


def test_no_se_pega_la_cola_a_un_chunk_de_otra_seccion():
    """Pegar la cola de una sección al final de OTRA mezcla dos temas en un mismo
    chunk. Es justo lo que el chunking por secciones existe para impedir."""
    texto = ("1. PRIMERA\n" + "=" * 10 + "\n\n" + "alfa " * 70 + "\n\n"
             "2. SEGUNDA\n" + "=" * 10 + "\n\ncola corta de la segunda.\n")
    chunks = chunk_document_estructurado(texto, chunk_size=80, overlap=0,
                                         min_words=30)
    assert len(chunks) == 2
    assert "alfa" not in chunks[1]["texto"]
    assert chunks[1]["seccion"] == "2. SEGUNDA"


def test_una_seccion_de_un_solo_chunk_corto_se_conserva():
    """No hay anterior al que pegarla: perderla sería peor que dejarla corta."""
    texto = "1. SECCIÓN\n\ndato suelto y breve.\n"
    chunks = chunk_document_estructurado(texto, chunk_size=80, overlap=0,
                                         min_words=30)
    assert len(chunks) == 1
    assert "dato suelto" in chunks[0]["texto"]
