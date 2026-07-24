"""
Tests de los helpers puros de generation.py.

No llaman a Gemini (eso gastaría cuota): solo verifican el armado del contexto,
que es lo que le da grounding al modelo. Si el formato de la fuente cambia sin
querer, esto lo cacha.
"""
from rag.generation import _armar_contexto


def test_arma_contexto_marca_cada_fuente():
    chunks = [
        {"fuente": "manual.txt", "texto": "el plan free tiene 1 proyecto"},
        {"fuente": "faq.txt", "texto": "los envios tardan 5 dias"},
    ]
    contexto = _armar_contexto(chunks)
    assert "[Fuente: manual.txt]" in contexto
    assert "[Fuente: faq.txt]" in contexto
    assert "el plan free tiene 1 proyecto" in contexto
    # Los bloques van separados por una línea en blanco.
    assert "\n\n" in contexto


def test_contexto_vacio_no_rompe():
    assert _armar_contexto([]) == ""
