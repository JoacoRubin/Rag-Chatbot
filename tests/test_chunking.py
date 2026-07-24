"""
Tests de chunk_text — el corazón del chunking de la ingesta.

Caracterizan el comportamiento ACTUAL (el fix que acumula líneas completas sin
partirlas). Son la red de seguridad: si alguien toca chunk_text y rompe el solape
o parte una línea, estos tests lo cachan antes de que llegue a producción.
"""
from rag.ingest import chunk_text


def test_texto_vacio_devuelve_lista_vacia():
    assert chunk_text("", 10, 2) == []
    assert chunk_text("   \n  \n\t", 10, 2) == []


def test_texto_corto_entra_en_un_solo_chunk():
    # 4 palabras totales, chunk_size 10 → todo en un chunk, líneas unidas por \n.
    resultado = chunk_text("hola mundo\nchau mundo", 10, 2)
    assert resultado == ["hola mundo\nchau mundo"]


def test_lineas_se_limpian_y_las_vacias_se_descartan():
    resultado = chunk_text("  hola  \n\n  chau  ", 10, 0)
    assert resultado == ["hola\nchau"]


def test_una_linea_mas_larga_que_el_limite_no_se_parte():
    # La línea tiene 6 palabras y el límite es 3: se prefiere un chunk grande
    # antes que partir la información por el medio.
    resultado = chunk_text("a b c d e f", 3, 1)
    assert resultado == ["a b c d e f"]


def test_dos_lineas_que_exceden_generan_dos_chunks_con_solape():
    # "uno dos tres" (3) + "cuatro cinco seis" (3), límite 4 → se parte en 2.
    # El segundo chunk arrastra las últimas 2 palabras del primero (solape).
    resultado = chunk_text("uno dos tres\ncuatro cinco seis", 4, 2)
    assert len(resultado) == 2
    assert resultado[0] == "uno dos tres"
    assert resultado[1].startswith("dos tres")          # solape presente
    assert "cuatro cinco seis" in resultado[1]           # contenido nuevo intacto


def test_solape_cero_no_arrastra_palabras():
    resultado = chunk_text("a b c\nd e f", 3, 0)
    assert resultado == ["a b c", "d e f"]
