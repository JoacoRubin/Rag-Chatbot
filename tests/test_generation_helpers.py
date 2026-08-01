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


# ─── El tercer estado del prompt: el tema está, el dato no ────────────────────
# La instrucción cubría "la respuesta está en las fuentes" y "no está en
# ninguna". Entre las dos quedaba un hueco donde el modelo se caía: el TEMA
# presente y el DATO puntual ausente. No puede negarse (hay contexto relevante) ni
# responder (falta el dato), así que devolvía información vecina sin avisar.
#
# Medido contra producción: a "¿cuánto CUESTA el armado profesional en el
# interior?" contestaba "tenés que consultar la disponibilidad para tu
# localidad" — cierto, y no es lo que se preguntó. El juez lo marcó PARCIAL.
#
# Estos tests no miden la salida del LLM (eso lo hace el golden set y gasta
# cuota): blindan que la REGLA siga escrita. Un prompt que define dos casos deja
# el tercero librado al azar.


def test_el_prompt_cubre_el_caso_del_dato_ausente():
    from rag.generation import INSTRUCCION_SISTEMA
    instruccion = INSTRUCCION_SISTEMA.lower()
    assert "no traen el dato puntual" in instruccion
    assert "no figura" in instruccion


def test_el_prompt_pide_avisar_ANTES_de_ofrecer_lo_vecino():
    """El orden importa: si lo vecino va primero, la aclaración se lee como una
    nota al pie y la persona se queda con la impresión de que le respondieron."""
    from rag.generation import INSTRUCCION_SISTEMA
    texto = INSTRUCCION_SISTEMA.lower()
    assert "empezá diciendo" in texto
    assert texto.index("no figura") < texto.index("recién después")


def test_siguen_estando_los_otros_dos_estados():
    """Agregar el caso intermedio no puede borrar los extremos: sin el de 'no
    está en ninguna fuente' vuelve la alucinación, que es mucho peor."""
    from rag.generation import INSTRUCCION_SISTEMA, MENSAJE_SIN_CONTEXTO
    assert MENSAJE_SIN_CONTEXTO in INSTRUCCION_SISTEMA
    assert "no inventes" in INSTRUCCION_SISTEMA.lower()
