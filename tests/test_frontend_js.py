"""
Corre los tests del JS del frontend desde pytest.

El frontend no tenía ninguna verificación automática, y no es código trivial:
parsea un stream SSE cuyos eventos pueden llegar partidos entre dos trozos,
escapa HTML de datos que vienen de una API externa y arma las tarjetas de
producto. Se rompía en silencio — ningún test de Python lo tocaba.

La ejecución real vive en `frontend_harness.js`, que extrae el `<script>` del
HTML y lo corre con un DOM mínimo. Sin jsdom ni framework: cero dependencias
nuevas. Si node no está instalado el test se saltea, para no volver la suite de
Python dependiente de tener node.
"""
import shutil
import subprocess
from pathlib import Path

import pytest

RAIZ = Path(__file__).resolve().parent.parent
HARNESS = RAIZ / "tests" / "frontend_harness.js"
INDEX = RAIZ / "api" / "static" / "index.html"
HARNESS_EVAL = RAIZ / "tests" / "eval_page_harness.js"
EVAL = RAIZ / "api" / "static" / "eval.html"

sin_node = pytest.mark.skipif(
    shutil.which("node") is None,
    reason="node no está instalado: se saltean los tests del frontend")


def _correr(arnes: Path, pagina: Path):
    r = subprocess.run(["node", str(arnes), str(pagina)],
                       capture_output=True, text=True, timeout=120, encoding="utf-8")
    assert r.returncode == 0, f"\n{r.stdout}\n{r.stderr}"


@sin_node
def test_el_javascript_del_front_pasa_sus_verificaciones():
    _correr(HARNESS, INDEX)


@sin_node
def test_el_javascript_de_la_pagina_de_eval_pasa_sus_verificaciones():
    """La página de eval publica NÚMEROS, y su JS es el último tramo entre lo que
    se midió y lo que un lector va a creer. Sus formas de fallar son todas
    silenciosas: una tasa sin denominador, una corrida parcial dibujada como
    completa, un bloque faltante renderizado como cero."""
    _correr(HARNESS_EVAL, EVAL)


def test_el_html_expone_las_funciones_que_el_arnes_espera():
    """Si alguien renombra un renderer, el arnés falla con un error críptico de
    JS. Este chequeo lo dice en castellano y sin depender de node."""
    html = INDEX.read_text(encoding="utf-8")
    for fn in ("renderProductos", "renderSugerencias", "renderSources", "preguntar"):
        assert f"function {fn}" in html, fn

    html_eval = EVAL.read_text(encoding="utf-8")
    for fn in ("tarjetas", "composicion", "generacion", "metaDe", "pintar"):
        assert f"function {fn}" in html_eval, fn
