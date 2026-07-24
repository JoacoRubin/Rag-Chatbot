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
