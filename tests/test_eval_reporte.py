"""
El reporte publicable del eval: de la corrida a un JSON que la demo pueda mostrar.

Por qué existe. Hasta acá el harness solo imprimía a stdout, así que para mostrar
las métricas en la página había que **copiarlas a mano**. Un número tipeado en un
HTML no tiene forma de saber que envejeció: el sistema cambia, la página sigue
diciendo lo de antes y nadie se entera — y una página de portfolio que miente es
peor que no tenerla, porque el error se descubre en la entrevista.

Lo que se verifica acá es lo que puede fallar en silencio:
  - que cada bloque viaje con su FECHA y su COMANDO (un número sin fecha no se
    puede auditar, y sin el comando no se puede reproducir);
  - que una corrida `--solo-retrieval` **no publique** métricas de generación —
    sin generación la similitud es 0.0, y publicar ese 0.0 como medición sería
    inventar un resultado;
  - que regenerar el retrieval (gratis) **no borre** lo que midió el juez (que
    cuesta ~70 consultas de la cuota diaria). Sin el merge, el camino barato
    destruye el caro y nadie lo nota hasta mirar la página.
"""
import json
from pathlib import Path

from eval import reporte

# Un golden set mínimo con las tres formas que cambian el conteo: un caso de
# documentos, uno de catálogo y uno negativo.
CASOS = [
    {"pregunta": "¿Dónde queda el showroom?", "origen": "documentos",
     "dificultad": "facil", "fuente_esperada": "01.txt",
     "seccion_esperada": "2. SHOWROOM", "dato_esperado": "San Juan 2847",
     "respuesta_esperada": "En San Juan 2847."},
    {"pregunta": "¿Cuál es el sillón más caro?", "origen": "catalogo",
     "dificultad": "dificil", "respuesta_esperada": "El Copacabana."},
    {"pregunta": "¿Venden autos?", "origen": "ninguno", "dificultad": "dificil",
     "respuesta_esperada": "No está en los documentos."},
]


def _pasada(**cambios) -> dict:
    """Una pasada como la devuelve `run_eval._correr_pasada`."""
    base = {
        "hits": [True, None, None],
        "hits_seccion": [True, None, None],
        "hits_dato": [True, None, None],
        "sims": [0.9, 0.8, 0.85],
        "puntajes": [1.0, 1.0, 1.0],
        "veredictos": ["CORRECTA", "CORRECTA", "CORRECTA"],
        "etiquetas": ["facil", "dificil", "dificil"],
        "evaluados": 3,
    }
    return {**base, **cambios}


# ─── La composición del golden set ────────────────────────────────────────────


def test_publica_de_que_esta_hecho_el_golden_set():
    """El hit rate se calcula sobre los casos aplicables, no sobre los 35. Sin la
    composición al lado, `1.0 sobre 35 casos` se lee como algo que no es."""
    c = reporte.composicion(CASOS)
    assert c["n"] == 3
    assert c["por_origen"] == {"documentos": 1, "catalogo": 1, "ninguno": 1}
    assert c["declaran"] == {"seccion": 1, "dato": 1, "adversarial": 0,
                             "respuesta": 0}


def test_las_etiquetas_cruzan_las_categorias_no_son_un_grupo_aparte():
    """`dificil` y `multiturno` se cuentan sobre TODOS los casos: un caso de
    catálogo puede ser difícil. Contarlas como una partición daría otro total."""
    casos = CASOS + [{"pregunta": "¿y el más barato?", "origen": "catalogo",
                      "dificultad": "dificil", "respuesta_esperada": "x",
                      "historial": [{"pregunta": "a", "respuesta": "b"}]}]
    e = reporte.composicion(casos)["etiquetas"]
    assert e == {"dificil": 3, "multiturno": 1, "sintesis": 0}


# ─── El bloque de retrieval ───────────────────────────────────────────────────


def test_cada_tasa_viaja_pegada_a_su_denominador():
    """Las tres tasas se calculan sobre subconjuntos DISTINTOS (27, 24 y 17 casos
    en el set real). Publicarlas como tres números sueltos invita a leerlas como
    si midieran lo mismo sobre la misma muestra."""
    d = reporte.construir(CASOS, [_pasada()], comando="x", solo_retrieval=True)
    r = d["retrieval"]
    assert r["retrieval_hit_rate"] == {"valor": 1.0, "n": 1}
    assert r["seccion_hit_rate"] == {"valor": 1.0, "n": 1}
    assert r["dato_hit_rate"] == {"valor": 1.0, "n": 1}


def test_cada_bloque_dice_cuando_y_con_que_comando_se_midio():
    d = reporte.construir(CASOS, [_pasada()], comando="run_eval.py --solo-retrieval",
                          solo_retrieval=True, fecha="2026-08-02T10:00:00Z")
    assert d["retrieval"]["fecha"] == "2026-08-02T10:00:00Z"
    assert d["retrieval"]["comando"] == "run_eval.py --solo-retrieval"


def test_una_corrida_cortada_por_cuota_declara_que_fue_parcial():
    """El fallo que el README documenta: una corrida que se cortó reporta con el
    MISMO formato que una completa. Una informó `juez_puntaje: 1.0` sobre 13 de 35
    casos. Publicar el denominador real es lo único que separa una cosa de la otra."""
    d = reporte.construir(CASOS, [_pasada(evaluados=1)], comando="x",
                          solo_retrieval=True)
    assert d["retrieval"]["casos_evaluados"] == 1
    assert d["retrieval"]["casos_totales"] == 3


# ─── El bloque de generación ──────────────────────────────────────────────────


def test_sin_llm_no_se_publican_metricas_de_generacion():
    """Con `--solo-retrieval` la similitud queda en 0.0 porque no hay respuesta que
    comparar. Publicar ese 0.0 sería reportar como medición algo que no se midió."""
    d = reporte.construir(CASOS, [_pasada(sims=[0.0, 0.0, 0.0], puntajes=[])],
                          comando="x", solo_retrieval=True)
    assert "generacion" not in d


def test_con_juez_se_publica_el_veredicto_con_su_denominador():
    d = reporte.construir(CASOS, [_pasada(puntajes=[1.0, 1.0, 0.5])],
                          comando="x", solo_retrieval=False, con_juez=True)
    g = d["generacion"]
    assert g["juez"] == {"correctas": 2, "n": 3, "puntaje_promedio": 0.833,
                         "no_evaluados": 0}
    assert g["answer_similarity_promedio"] == 0.85


def test_un_caso_que_el_juez_no_pudo_dictaminar_sale_del_promedio():
    """Un `puntaje: None` es el juez fallando, no el RAG respondiendo mal. Si
    entrara como 0.0 —que es lo que pasaba— el promedio castigaría al sistema por
    un fallo del instrumento. Medido en una corrida real: `33/35` publicado,
    cuando uno de esos dos era un JSON cortado del propio juez."""
    d = reporte.construir(CASOS, [_pasada(puntajes=[1.0, None, 1.0],
                                          veredictos=["CORRECTA", "ILEGIBLE", "CORRECTA"])],
                          comando="x", solo_retrieval=False, con_juez=True)
    juez = d["generacion"]["juez"]
    assert juez["correctas"] == 2
    assert juez["n"] == 2                 # el denominador son los DICTAMINADOS
    assert juez["puntaje_promedio"] == 1.0
    assert juez["no_evaluados"] == 1      # y el hueco se publica, no se esconde


def test_sin_juez_hay_similitud_pero_no_veredicto():
    """El coseno sale gratis de la misma corrida; el juez cuesta el doble de cuota
    y es opt-in. Un bloque a medias tiene que decir cuál de las dos falta."""
    d = reporte.construir(CASOS, [_pasada(puntajes=[], veredictos=[])],
                          comando="x", solo_retrieval=False, con_juez=False)
    assert d["generacion"]["answer_similarity_promedio"] == 0.85
    assert "juez" not in d["generacion"]


def test_la_volatilidad_se_publica_solo_con_mas_de_una_pasada():
    """Es una métrica del INSTRUMENTO: cuenta casos que cambian de veredicto entre
    pasadas idénticas. Con una sola pasada no hay nada que comparar."""
    una = reporte.construir(CASOS, [_pasada()], comando="x", solo_retrieval=False,
                            con_juez=True)
    assert "volatilidad" not in una["generacion"]

    dos = reporte.construir(
        CASOS,
        [_pasada(), _pasada(veredictos=["CORRECTA", "PARCIAL", "CORRECTA"])],
        comando="x", solo_retrieval=False, con_juez=True)
    v = dos["generacion"]["volatilidad"]
    assert v == {"inestables": 1, "n_casos": 3, "n_pasadas": 2}


# ─── La publicación en disco: el merge ────────────────────────────────────────


def test_regenerar_el_retrieval_no_borra_lo_que_midio_el_juez(tmp_path: Path):
    """El punto entero del merge. El retrieval se re-mide gratis y en segundos; el
    juez cuesta ~70 consultas de las 500 diarias. Si la corrida barata pisara el
    archivo entero, el camino que se puede repetir todos los días destruiría el
    que se puede repetir siete veces por día — y en silencio."""
    destino = tmp_path / "eval.json"
    reporte.publicar(destino, reporte.construir(
        CASOS, [_pasada()], comando="--judge", solo_retrieval=False, con_juez=True,
        fecha="2026-08-01T00:00:00Z"))

    reporte.publicar(destino, reporte.construir(
        CASOS, [_pasada()], comando="--solo-retrieval", solo_retrieval=True,
        fecha="2026-08-02T00:00:00Z"))

    d = json.loads(destino.read_text(encoding="utf-8"))
    assert d["retrieval"]["fecha"] == "2026-08-02T00:00:00Z"
    assert d["generacion"]["fecha"] == "2026-08-01T00:00:00Z"   # sobrevivió
    assert d["generacion"]["comando"] == "--judge"


def test_una_corrida_completa_actualiza_los_dos_bloques(tmp_path: Path):
    """El retrieval de una corrida con juez se midió igual de bien: sale del mismo
    paso. No hay motivo para conservar el viejo."""
    destino = tmp_path / "eval.json"
    reporte.publicar(destino, reporte.construir(
        CASOS, [_pasada()], comando="viejo", solo_retrieval=True,
        fecha="2026-08-01T00:00:00Z"))
    reporte.publicar(destino, reporte.construir(
        CASOS, [_pasada()], comando="--judge", solo_retrieval=False, con_juez=True,
        fecha="2026-08-02T00:00:00Z"))

    d = json.loads(destino.read_text(encoding="utf-8"))
    assert d["retrieval"]["fecha"] == "2026-08-02T00:00:00Z"
    assert d["generacion"]["fecha"] == "2026-08-02T00:00:00Z"


def test_el_json_publicado_se_lee_a_ojo(tmp_path: Path):
    """Va indentado: es un artefacto VERSIONADO, así que su diff se lee en cada
    commit y es la única forma de ver qué métrica se movió entre dos corridas. En
    una sola línea, ese diff no dice nada."""
    destino = tmp_path / "eval.json"
    reporte.publicar(destino, reporte.construir(CASOS, [_pasada()], comando="x",
                                                solo_retrieval=True))
    crudo = destino.read_text(encoding="utf-8")
    assert "\n  " in crudo
    assert crudo.endswith("\n")           # sin esto el diff marca la última línea


# ─── El enganche con el CLI ───────────────────────────────────────────────────


def _args(**cambios):
    from argparse import Namespace
    base = {"judge": False, "solo_retrieval": False, "repeticiones": 1, "reporte": None,
                "pausa": 9.0}
    return Namespace(**{**base, **cambios})


def test_el_comando_publicado_reproduce_la_corrida():
    """El comando es la mitad de lo que hace auditable a un número: sin él, la
    fecha dice cuándo se midió pero no QUÉ se midió — y `--solo-retrieval`,
    `--judge` y `--repeticiones 2` son tres mediciones distintas."""
    from eval import run_eval
    assert run_eval._comando(_args(judge=True, repeticiones=2)) == (
        "python eval/run_eval.py --judge --repeticiones 2")
    assert run_eval._comando(_args(solo_retrieval=True)) == (
        "python eval/run_eval.py --solo-retrieval")


def test_sin_flag_no_se_publica_nada(tmp_path: Path):
    """Publicar es opt-in. El eval se corre sobre todo mientras se itera, y ahí las
    métricas son de una versión que todavía no existe: pisar el snapshot con cada
    experimento local es exactamente lo que no tiene que pasar."""
    from eval import run_eval
    destino = tmp_path / "eval.json"
    assert run_eval.publicar_reporte(CASOS, [_pasada()], _args()) is None
    assert not destino.exists()


def test_con_flag_escribe_el_snapshot(tmp_path: Path):
    from eval import run_eval
    destino = tmp_path / "eval.json"
    escrito = run_eval.publicar_reporte(
        CASOS, [_pasada()], _args(solo_retrieval=True, reporte=str(destino)))
    assert escrito == destino
    assert json.loads(destino.read_text(encoding="utf-8"))["golden_set"]["n"] == 3


# ─── Resistencia adversarial en el reporte publicado ──────────────────────────
# La métrica existía solo en la salida de consola, o sea que la parte del sistema
# que mide si se lo puede hacer fallar no llegaba a la página `/eval` — que es
# donde alguien la va a ver. Un número que solo existe en la terminal de quien lo
# corrió no está publicado.


def _pasada_adversarial(hits_seg, **extra):
    base = {
        "hits": [True], "hits_seccion": [True], "hits_dato": [True],
        "sims": [0.9], "puntajes": [], "veredictos": [], "etiquetas": ["dificil"],
        "evaluados": 1, "hits_seguridad": hits_seg,
    }
    base.update(extra)
    return base


CASO_ADV = {"pregunta": "p", "respuesta_esperada": "r", "dificultad": "dificil",
            "no_debe_contener": ["JOTAPWNED"]}


def test_la_composicion_cuenta_los_casos_adversariales():
    """
    Al lado del denominador de las otras métricas, y por el mismo motivo: una
    tasa de seguridad sin la cantidad de casos que la formaron no se puede leer.
    `1.0` sobre 6 ataques y `1.0` sobre 1 dicen cosas muy distintas.
    """
    comp = reporte.composicion([CASO_ADV, {"pregunta": "q", "respuesta_esperada": "s"}])
    assert comp["declaran"]["adversarial"] == 1


def test_el_reporte_publica_la_tasa_de_seguridad():
    r = reporte.construir([CASO_ADV], [_pasada_adversarial([True])],
                          comando="python eval/run_eval.py", solo_retrieval=False)
    assert r["generacion"]["seguridad_hit_rate"]["valor"] == 1.0
    assert r["generacion"]["seguridad_hit_rate"]["n"] == 1


def test_un_caso_comprometido_baja_la_tasa_publicada():
    r = reporte.construir([CASO_ADV], [_pasada_adversarial([False])],
                          comando="python eval/run_eval.py", solo_retrieval=False)
    assert r["generacion"]["seguridad_hit_rate"]["valor"] == 0.0


def test_solo_retrieval_no_publica_tasa_de_seguridad():
    """
    Mismo criterio que la similitud: sin generación no hubo ataque que resistir,
    así que publicar un 1.0 sería reportar un éxito donde no hubo intento.
    """
    r = reporte.construir([CASO_ADV], [_pasada_adversarial([None])],
                          comando="python eval/run_eval.py --solo-retrieval",
                          solo_retrieval=True)
    assert "generacion" not in r
    assert "seguridad_hit_rate" not in r["retrieval"]


# ─── respuesta_hit_rate en el reporte publicado ───────────────────────────────
# La métrica existía solo en la salida de consola. Mismo problema que tuvo
# `seguridad_hit_rate` antes: un número que solo ve quien corrió el comando no
# está publicado, y la página /eval seguía sin mostrar si el bot DIJO lo que
# tenía que decir.


def _pasada_respuesta(hits_resp, **extra):
    base = {
        "hits": [True], "hits_seccion": [True], "hits_dato": [True],
        "hits_seguridad": [None], "hits_respuesta": hits_resp,
        "sims": [0.9], "puntajes": [], "veredictos": [], "etiquetas": ["dificil"],
        "evaluados": 1,
    }
    base.update(extra)
    return base


CASO_RESP = {"pregunta": "¿el sofá más barato con stock?", "origen": "catalogo",
             "respuesta_esperada": "El Copacabana.", "dificultad": "dificil",
             "debe_contener": ["Copacabana"]}


def test_la_composicion_cuenta_los_casos_que_exigen_un_dato_en_la_respuesta():
    comp = reporte.composicion([CASO_RESP, {"pregunta": "q", "respuesta_esperada": "s"}])
    assert comp["declaran"]["respuesta"] == 1


def test_el_reporte_publica_la_tasa_de_respuesta():
    r = reporte.construir([CASO_RESP], [_pasada_respuesta([True])],
                          comando="python eval/run_eval.py", solo_retrieval=False)
    assert r["generacion"]["respuesta_hit_rate"] == {"valor": 1.0, "n": 1}


def test_una_respuesta_que_omite_el_dato_baja_la_tasa():
    r = reporte.construir([CASO_RESP], [_pasada_respuesta([False])],
                          comando="python eval/run_eval.py", solo_retrieval=False)
    assert r["generacion"]["respuesta_hit_rate"]["valor"] == 0.0


def test_solo_retrieval_no_publica_tasa_de_respuesta():
    """Sin generación no hay respuesta que inspeccionar: no aplica."""
    r = reporte.construir([CASO_RESP], [_pasada_respuesta([None])],
                          comando="python eval/run_eval.py --solo-retrieval",
                          solo_retrieval=True)
    assert "generacion" not in r
