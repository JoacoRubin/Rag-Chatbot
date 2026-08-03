"""
La página `/eval`: que la evaluación se vea desde el link, no solo desde el repo.

Por qué existe la página. Un revisor externo miró la superficie pública —landing,
Swagger, OpenAPI— y concluyó **"no hay evaluación"**, con un golden set de 35 casos,
LLM-as-judge y la volatilidad medida a tres pasos adentro del repo. La conclusión
era falsa y aun así era la correcta con lo que se veía: quien decide mira el link,
no clona el repositorio.

Por qué existen estos tests. La página publica NÚMEROS, y un número publicado es
una afirmación: puede quedar viejo, puede no llegar a la imagen, puede quedar
huérfano sin nada que lo enlace. Las tres formas de fallar son silenciosas —la
página sigue respondiendo 200 en todos los casos— así que ninguna la caza un
smoke test.
"""
import json
from pathlib import Path

import pytest
import yaml
from fastapi.testclient import TestClient

from api import main

RAIZ = Path(__file__).resolve().parent.parent
SNAPSHOT = RAIZ / "api" / "static" / "eval.json"
INDEX = RAIZ / "api" / "static" / "index.html"
PAGINA = RAIZ / "api" / "static" / "eval.html"
GOLDEN = RAIZ / "eval" / "golden_set.yaml"


@pytest.fixture
def cliente():
    with TestClient(main.app) as c:
        yield c


# ─── Que responda ─────────────────────────────────────────────────────────────


def test_la_pagina_de_eval_responde(cliente):
    r = cliente.get("/eval")
    assert r.status_code == 200
    assert "golden set" in r.text.lower()


def test_los_datos_se_sirven_aparte_como_json(cliente):
    """La página no hornea los números adentro del HTML: los pide. Así el snapshot
    tiene un solo dueño —el harness que lo genera— y no hay una segunda copia que
    se pueda desincronizar."""
    r = cliente.get("/eval/datos.json")
    assert r.status_code == 200
    d = r.json()
    assert {"golden_set", "retrieval"} <= set(d)


def test_el_eval_no_come_cuota_de_gemini(cliente):
    """Las dos rutas son estáticas a propósito. Correr el eval de verdad contra un
    click cuesta ~70 consultas de las 500 diarias: un visitante curioso dejaría la
    demo sin responder al resto del día."""
    for _ in range(main.RATE_LIMIT + 5):
        assert cliente.get("/eval").status_code == 200
        assert cliente.get("/eval/datos.json").status_code == 200


# ─── Que los números no envejezcan ────────────────────────────────────────────


def test_el_snapshot_publicado_corresponde_al_golden_set_vigente():
    """El guard que hace que valga la pena publicar números.

    Si alguien agrega un caso al golden set y no vuelve a correr el eval, la página
    sigue anunciando las métricas del set anterior **con la misma cara de siempre**.
    No hay síntoma: el HTML no se rompe, la ruta responde 200 y el número se lee
    igual de convincente. Es exactamente el fallo que documenta *Límites conocidos*
    —una corrida parcial reporta con el mismo formato que una completa— pero
    corrido de lugar: acá el que queda viejo es el archivo publicado.

    Regenerarlo es GRATIS y toma segundos (`--solo-retrieval` no llama al LLM), así
    que este test no pide nada caro: pide correr el harness antes de commitear.
    """
    casos = yaml.safe_load(GOLDEN.read_text(encoding="utf-8"))["casos"]
    publicado = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    assert publicado["golden_set"]["n"] == len(casos), (
        f"El snapshot publicado dice {publicado['golden_set']['n']} casos y el "
        f"golden set tiene {len(casos)}: la página estaría mostrando las métricas "
        f"de otro set. Regenerar (cero cuota, segundos):\n"
        f"  python eval/run_eval.py --solo-retrieval --reporte")


def test_el_snapshot_declara_cuando_se_midio():
    """Un número sin fecha no se puede auditar: no hay forma de saber si describe
    el sistema de hoy o el de hace tres meses."""
    d = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    assert d["retrieval"]["fecha"]
    assert d["retrieval"]["comando"]


# ─── Que llegue a producción ──────────────────────────────────────────────────


def test_el_snapshot_vive_donde_el_dockerfile_lo_copia():
    """`eval/` NO viaja a la imagen: el Dockerfile copia `rag/`, `api/`, el modelo
    y `chroma_db/`, y nada más. Un snapshot guardado al lado del harness funciona
    perfecto en local y devuelve 404 en Cloud Run — el peor tipo de fallo, porque
    la suite queda verde y solo se rompe lo que el visitante ve.

    Se comprueba contra el Dockerfile real y no contra una constante para que el
    día que alguien reordene los COPY, esto lo diga.
    """
    assert SNAPSHOT.parent == main.STATIC_DIR
    dockerfile = (RAIZ / "Dockerfile").read_text(encoding="utf-8")
    assert "COPY api/ ./api/" in dockerfile


# ─── Que no quede huérfana ────────────────────────────────────────────────────


def test_el_chat_linkea_la_pagina_de_eval():
    """Una página que nadie enlaza es una página que nadie ve, y el problema que
    esto vino a resolver era justamente ese."""
    assert 'href="/eval"' in INDEX.read_text(encoding="utf-8")


def test_la_pagina_de_eval_vuelve_al_chat():
    assert 'href="/"' in PAGINA.read_text(encoding="utf-8")


def test_la_pagina_nombra_la_saturacion_del_benchmark():
    """La metacrítica es el contenido de más valor de la página, y el más fácil de
    perder en una edición: es lo único que dice que 35/35 es una limitación del
    instrumento y no un trofeo. Sin eso, la página es una planilla de puntajes
    perfectos, que es exactamente lo que un lector con oficio descuenta."""
    html = PAGINA.read_text(encoding="utf-8").lower()
    assert "satur" in html
