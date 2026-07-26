"""
Tests del parseo de preguntas sugeridas y del corte seguro en streaming.

Las sugerencias vienen DENTRO de la misma respuesta de Gemini (cero cuota extra),
separadas por un delimitador. Estos tests cubren los dos riesgos reales:
  1. que el delimitador se filtre al usuario,
  2. que el modelo se olvide de ponerlo y rompa todo.
"""
from rag.generation import (
    DELIMITADOR_SUGERENCIAS,
    _armar_prompt,
    _cortar_en_delimitador,
    _separar_sugerencias,
)

D = DELIMITADOR_SUGERENCIAS


# ─── Parseo de la respuesta completa ──────────────────────────────────────────

def test_separa_respuesta_y_sugerencias():
    salida = (
        f"Los envíos a CABA tardan 3 días hábiles.\n{D}\n"
        "- ¿Cuánto cuesta el envío?\n"
        "- ¿Hacen envíos al interior?\n"
        "- ¿Incluye armado?"
    )
    texto, sugerencias = _separar_sugerencias(salida)
    assert texto == "Los envíos a CABA tardan 3 días hábiles."
    assert sugerencias == [
        "¿Cuánto cuesta el envío?",
        "¿Hacen envíos al interior?",
        "¿Incluye armado?",
    ]


def test_el_delimitador_nunca_queda_en_la_respuesta():
    texto, _ = _separar_sugerencias(f"Respuesta.\n{D}\n- otra pregunta")
    assert D not in texto


def test_sin_delimitador_devuelve_todo_como_respuesta():
    """Si el modelo se olvida del delimitador, no rompemos: 0 sugerencias."""
    texto, sugerencias = _separar_sugerencias("Una respuesta sin sugerencias.")
    assert texto == "Una respuesta sin sugerencias."
    assert sugerencias == []


def test_limpia_vinetas_y_numeracion():
    salida = f"R.\n{D}\n1. Primera\n* Segunda\n• Tercera"
    _, sugerencias = _separar_sugerencias(salida)
    assert sugerencias == ["Primera", "Segunda", "Tercera"]


def test_ignora_lineas_vacias():
    salida = f"R.\n{D}\n\n- Una\n\n\n- Dos\n"
    _, sugerencias = _separar_sugerencias(salida)
    assert sugerencias == ["Una", "Dos"]


def test_recorta_al_maximo_configurado():
    from rag import config
    salida = f"R.\n{D}\n" + "\n".join(f"- P{i}" for i in range(10))
    _, sugerencias = _separar_sugerencias(salida)
    assert len(sugerencias) == config.SUGERENCIAS_N


def test_respuesta_sin_contexto_queda_exacta():
    """El mensaje canónico no se puede ensuciar: el golden set lo compara literal."""
    from rag.generation import MENSAJE_SIN_CONTEXTO
    salida = f"{MENSAJE_SIN_CONTEXTO}\n{D}\n- ¿Qué garantía tienen los muebles?"
    texto, _ = _separar_sugerencias(salida)
    assert texto == MENSAJE_SIN_CONTEXTO


# ─── Corte seguro en streaming ────────────────────────────────────────────────

def test_corte_emite_todo_si_no_hay_delimitador_a_la_vista():
    emitir, resto, cerrado = _cortar_en_delimitador("Hola mundo", D)
    assert emitir == "Hola mundo"
    assert resto == ""
    assert cerrado is False


def test_corte_retiene_delimitador_a_medio_llegar():
    """El caso que importa: '###SUGE' NO se le puede mostrar al usuario."""
    emitir, resto, cerrado = _cortar_en_delimitador("La respuesta.\n###SUGE", D)
    assert emitir == "La respuesta.\n"
    assert resto == "###SUGE"
    assert cerrado is False


def test_corte_cierra_cuando_llega_el_delimitador_completo():
    emitir, resto, cerrado = _cortar_en_delimitador(f"Respuesta.{D}\n- Una", D)
    assert emitir == "Respuesta."
    assert cerrado is True
    assert "- Una" in resto


def test_corte_reensambla_delimitador_partido_en_dos_chunks():
    """Simula el stream real: el delimitador llega partido entre dos tokens."""
    buffer, emitido, cerrado = "", "", False
    for token in ["Los envíos ", "tardan 3 días.", "\n###SUGE", "RENCIAS###\n- ¿Y al interior?"]:
        if cerrado:
            continue
        buffer += token
        emitir, buffer, cerrado = _cortar_en_delimitador(buffer, D)
        emitido += emitir
    assert emitido == "Los envíos tardan 3 días.\n"
    assert D not in emitido
    assert cerrado is True


def test_corte_no_retiene_texto_que_solo_empieza_con_numeral():
    """Un '#' suelto (markdown) no debe quedar trabado para siempre."""
    emitir, resto, _ = _cortar_en_delimitador("Precio: 100 # nota", D)
    assert emitir == "Precio: 100 # nota"
    assert resto == ""


# ─── Armado del prompt con las dos fuentes ────────────────────────────────────

def test_prompt_rotula_las_dos_fuentes():
    chunks = [{"fuente": "faq.txt", "texto": "los envíos tardan 5 días"}]
    prompt = _armar_prompt("¿cuánto tarda?", chunks, "[Producto] Silla\nPrecio: 100 ARS")
    assert "=== DOCUMENTOS ===" in prompt
    assert "=== CATÁLOGO COMPLETO ===" in prompt
    assert "[Fuente: faq.txt]" in prompt
    assert "Pregunta: ¿cuánto tarda?" in prompt


def test_sin_catalogo_avisa_explicitamente_y_prohibe_inventar():
    """
    REGRESIÓN de un bug real de producción: cuando el backend de productos estaba
    dormido, el catálogo llegaba vacío, la sección se omitía EN SILENCIO y Gemini
    inventaba productos que no existen ("Ropero Roble 3 Puertas, $720.000").
    Omitir no es prohibir: hay que decirle explícitamente que no hay catálogo.
    """
    from rag.generation import MENSAJE_SIN_CONTEXTO
    chunks = [{"fuente": "faq.txt", "texto": "texto"}]
    prompt = _armar_prompt("¿cuál es el más caro?", chunks, "")
    assert "CATÁLOGO NO DISPONIBLE" in prompt
    assert "PROHIBIDO inventar" in prompt
    assert MENSAJE_SIN_CONTEXTO in prompt
    assert "=== DOCUMENTOS ===" in prompt
    # Las preguntas de políticas tienen que seguir funcionando sin catálogo.
    assert "envíos, garantía, pagos" in prompt


def test_sin_catalogo_no_finge_tener_catalogo_completo():
    prompt = _armar_prompt("¿?", [], "")
    assert "=== CATÁLOGO COMPLETO ===" not in prompt


def test_prompt_solo_catalogo_si_no_hubo_retrieval():
    prompt = _armar_prompt("¿el más caro?", [], "[Producto] Silla\nPrecio: 100 ARS")
    assert "DOCUMENTOS" not in prompt
    assert "=== CATÁLOGO COMPLETO ===" in prompt
