"""
Tests del cliente de produccion (`scripts/ask_prod.py`).

Por que existe la herramienta. `scripts/ask.py` pregunta al RAG por CLI pero corre
LOCAL: usa el Chroma de esta maquina y la key de este .env. Para mirar el servicio
DESPLEGADO solo quedaba curl, y ahi aparecio una trampa concreta: en la consola de
Windows, `curl -d '{"question":"¿que sillones hay?"}'` manda los acentos en una
codificacion que no es UTF-8, el JSON llega roto y la API responde 400 "There was
an error parsing the body". Se pierde tiempo creyendo que se rompio el servicio
cuando lo que se rompio es el pedido.

Este cliente arma el JSON en Python y lo manda como bytes UTF-8, asi que el
problema desaparece por construccion.

Lo que se testea aca son las partes PURAS: armar el payload, leer el token y
traducir los codigos de error. La llamada HTTP no se testea contra produccion —un
test que le pega a un servicio real falla cuando el servicio esta dormido y no
cuando el codigo esta mal—.

TDD: se escriben ANTES de scripts/ask_prod.py (arrancan en rojo).
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import ask_prod  # noqa: E402

# ─── El payload ───────────────────────────────────────────────────────────────


def test_el_payload_viaja_como_bytes_utf8():
    """
    EL motivo de que exista el script. Los acentos tienen que salir en UTF-8
    pase lo que pase con la codificacion de la consola.
    """
    crudo = ask_prod.armar_payload("¿Qué sillones tienen?")
    assert isinstance(crudo, bytes)
    assert json.loads(crudo.decode("utf-8"))["question"] == "¿Qué sillones tienen?"


def test_los_acentos_no_se_escapan_a_ascii():
    """
    `ensure_ascii=False` a proposito: escapar a \\uXXXX funcionaria igual, pero
    deja el payload ilegible justo cuando uno lo esta mirando para depurar.
    """
    assert "é".encode() in ask_prod.armar_payload("¿Qué?")


def test_sin_historial_no_se_manda_el_campo():
    """
    Un `historial: []` explicito no es lo mismo que no mandarlo: el modelo
    Pydantic tiene su propio default y conviene ejercitar el camino real de
    alguien que pregunta suelto.
    """
    assert "historial" not in json.loads(ask_prod.armar_payload("hola"))


def test_con_historial_se_manda_completo():
    turnos = [{"pregunta": "¿que garantia tiene?", "respuesta": "5 anios."}]
    d = json.loads(ask_prod.armar_payload("¿y la tapiceria?", turnos))
    assert d["historial"] == turnos


# ─── El token de servicio ─────────────────────────────────────────────────────


def test_el_token_del_entorno_gana(monkeypatch):
    monkeypatch.setenv("RAG_API_KEY", "del-entorno")
    assert ask_prod.leer_token(Path("no-existe.env")) == "del-entorno"


def test_si_no_esta_en_el_entorno_se_lee_del_env(tmp_path, monkeypatch):
    """
    Se parsea el .env a mano en vez de usar python-dotenv: este script tiene que
    poder correr desde cualquier maquina sin instalar nada, que es la mitad de su
    utilidad. Importar `rag.config` arrastraria chromadb y onnxruntime para
    mandar un POST.
    """
    monkeypatch.delenv("RAG_API_KEY", raising=False)
    env = tmp_path / ".env"
    env.write_text('# un comentario\nGEMINI_API_KEY=otra\nRAG_API_KEY="con-comillas"\n',
                   encoding="utf-8")
    assert ask_prod.leer_token(env) == "con-comillas"


def test_sin_token_en_ningun_lado_devuelve_vacio(tmp_path, monkeypatch):
    """
    Sin token se va por el carril PUBLICO, que es valido: la demo responde igual.
    No es un error, asi que no se levanta nada.
    """
    monkeypatch.delenv("RAG_API_KEY", raising=False)
    assert ask_prod.leer_token(tmp_path / "no-existe.env") == ""


def test_una_linea_sin_igual_no_rompe_el_parseo(tmp_path, monkeypatch):
    monkeypatch.delenv("RAG_API_KEY", raising=False)
    env = tmp_path / ".env"
    env.write_text("basura sin igual\nRAG_API_KEY=ok\n", encoding="utf-8")
    assert ask_prod.leer_token(env) == "ok"


# ─── Los errores, traducidos ──────────────────────────────────────────────────


def test_el_429_explica_que_es_rate_limit():
    assert "limit" in ask_prod.describir_error(429, "").lower()


def test_el_401_apunta_al_token_y_no_a_la_pregunta():
    assert "token" in ask_prod.describir_error(401, "").lower()


def test_el_400_apunta_a_la_CODIFICACION_y_no_al_servicio():
    """
    El 400 mas probable de este cliente no es una pregunta invalida: es un
    payload mal codificado. Que el mensaje lo diga ahorra el rato que se pierde
    revisando el servidor.
    """
    texto = ask_prod.describir_error(400, "There was an error parsing the body")
    assert "utf-8" in texto.lower() or "codific" in texto.lower()


def test_un_codigo_desconocido_no_inventa_diagnostico():
    """Mejor devolver el crudo que una explicacion inventada que despista."""
    assert "418" in ask_prod.describir_error(418, "soy una tetera")


# ─── El formato de salida ─────────────────────────────────────────────────────


def test_se_muestran_los_productos_cuando_los_hay():
    salida = ask_prod.formatear({
        "answer": "Tenemos dos.", "sources": [{"fuente": "05-faq.txt"}],
        "productos": [{"nombre": "Butaca Mendoza"}], "suggestions": ["¿algo mas?"],
    })
    assert "Butaca Mendoza" in salida


def test_productos_vacio_se_explica_en_vez_de_mostrarse_como_hueco():
    """
    Una lista vacia de productos NO significa que el catalogo este caido: se
    llena solo cuando el modelo NOMBRA un producto, asi que una pregunta de
    envios la deja vacia y esta bien. Decirlo evita el diagnostico equivocado.
    """
    salida = ask_prod.formatear({"answer": "El envio a GBA sale $12.000.",
                                 "sources": [], "productos": [], "suggestions": []})
    assert "nombr" in salida.lower()


def test_una_respuesta_sin_las_claves_esperadas_no_rompe():
    assert ask_prod.formatear({"answer": "hola"})
