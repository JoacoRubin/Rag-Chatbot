"""
Tests de chunk_document — chunking consciente de estructura (Tier 2.5).

Respeta los BLOQUES (párrafos separados por líneas en blanco): no mezcla dos
bloques distintos en un corte arbitrario y nunca parte un bloque, salvo que un
solo bloque ya exceda el tamaño (ahí cae al chunking por líneas de chunk_text).
Esto mantiene juntas una pregunta y su respuesta, o un título con su contenido.

TDD: se escriben ANTES de la implementación (arrancan en rojo).
"""
from rag.ingest import chunk_document


def test_bloques_chicos_se_empaquetan_en_un_chunk():
    texto = "bloque uno aca\n\nbloque dos aca"
    resultado = chunk_document(texto, chunk_size=20, overlap=2)
    assert len(resultado) == 1
    assert "bloque uno aca" in resultado[0]
    assert "bloque dos aca" in resultado[0]


def test_no_mezcla_dos_bloques_cuando_no_entran_juntos():
    # Cada bloque tiene 3 palabras; con límite 4 no entran los dos juntos.
    texto = "aaa bbb ccc\n\nddd eee fff"
    resultado = chunk_document(texto, chunk_size=4, overlap=0)
    assert resultado == ["aaa bbb ccc", "ddd eee fff"]


def test_mantiene_pregunta_y_respuesta_juntas():
    texto = "P: hacen envios a todo el pais\nR: si, en 5 dias habiles"
    resultado = chunk_document(texto, chunk_size=30, overlap=0)
    assert len(resultado) == 1
    assert "P: hacen envios" in resultado[0]
    assert "R: si, en 5 dias" in resultado[0]


def test_bloque_gigante_cae_al_chunking_por_lineas():
    # Un único bloque (sin líneas en blanco) que excede el tamaño se sub-divide.
    texto = "linea uno con palabras\nlinea dos con mas palabras\nlinea tres final"
    resultado = chunk_document(texto, chunk_size=4, overlap=1)
    assert len(resultado) > 1
