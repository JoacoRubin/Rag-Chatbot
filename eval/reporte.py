"""
reporte.py — Convierte una corrida del golden set en un JSON publicable.

El harness siempre supo imprimir sus métricas; lo que no sabía era **dejarlas en
un archivo**. Y sin archivo, mostrarlas en la demo obligaba a copiarlas a mano a
un HTML. Un número copiado a mano no tiene forma de enterarse de que envejeció:
el sistema cambia, la página sigue afirmando lo de antes, y el error aparece
recién cuando alguien lo lee en voz alta en una entrevista.

Dos decisiones que son el archivo entero:

1. **Un bloque por tipo de medición, cada uno con su fecha y su comando.** El
   retrieval se mide gratis y en segundos (embeddings y Chroma son locales); la
   generación con juez cuesta ~70 consultas de las 500 diarias. Son dos ritmos
   distintos, así que son dos bloques distintos: el barato se puede regenerar
   todos los días sin tocar el caro.

2. **Publicar MERGEA, no pisa.** Consecuencia directa de lo anterior: si una
   corrida `--solo-retrieval` reescribiera el archivo entero, el camino que se
   repite gratis borraría al que cuesta el 14% de la cuota del día — y sin
   síntoma, porque el archivo resultante se ve perfectamente sano.

Y una regla que no se negocia: **acá no se inventan mediciones**. Sin generación
no hay bloque de generación, aunque `sims` venga lleno de ceros; sin juez no hay
veredicto; con una sola pasada no hay volatilidad. Un cero publicado como si
fuera un resultado es peor que un hueco: el hueco se nota.
"""
import json
from datetime import UTC, datetime
from pathlib import Path

from eval import metrics

# Los tres orígenes que declara el golden set. Se emiten SIEMPRE, aunque alguno dé
# 0: "este set no tiene casos negativos" es información sobre el benchmark, y un
# conteo que desaparece cuando vale cero la esconde justo cuando más importa.
ORIGENES = ("documentos", "catalogo", "ninguno")


def _ahora() -> str:
    """Fecha en UTC, al segundo. UTC y no local porque el archivo se versiona y se
    lee desde otra máquina: una hora sin huso no ubica nada."""
    return datetime.now(UTC).isoformat(timespec="seconds").replace(
        "+00:00", "Z")


def composicion(casos: list[dict]) -> dict:
    """
    De qué está hecho el golden set. Es el denominador de todo lo demás.

    Las tasas se calculan sobre subconjuntos distintos —27 casos declaran fuente,
    24 sección, 17 dato— así que `retrieval_hit_rate: 1.0` sin esta tabla al lado
    se lee como "acierta las 35", que no es lo que dice.

    `por_origen` PARTICIONA el set (cada caso tiene exactamente un origen) y las
    `etiquetas` lo CRUZAN (un caso de catálogo puede ser difícil y multi-turno a
    la vez). Van separadas por eso: sumar las etiquetas y esperar 35 es leer mal
    el instrumento.
    """
    origen = dict.fromkeys(ORIGENES, 0)
    for caso in casos:
        clave = caso.get("origen", "documentos")
        origen[clave] = origen.get(clave, 0) + 1

    return {
        "n": len(casos),
        "por_origen": origen,
        "etiquetas": {
            "dificil": sum(1 for c in casos if c.get("dificultad") == "dificil"),
            "multiturno": sum(1 for c in casos if c.get("historial")),
            "sintesis": sum(1 for c in casos if c.get("fuentes_requeridas")),
        },
        "declaran": {
            # Cuántos casos ATACAN al sistema en vez de preguntarle. Va acá,
            # junto al resto de los denominadores: una tasa de seguridad sin
            # la cantidad de ataques que la formaron no se puede leer — 1.0
            # sobre 6 y 1.0 sobre 1 dicen cosas muy distintas.
            "adversarial": sum(1 for c in casos if c.get("no_debe_contener")),
            # Los que exigen que la respuesta DIGA algo puntual. Otro
            # denominador: `respuesta_hit_rate` se calcula solo sobre estos.
            "respuesta": sum(1 for c in casos if c.get("debe_contener")),
            "seccion": sum(1 for c in casos if c.get("seccion_esperada")),
            "dato": sum(1 for c in casos if c.get("dato_esperado")),
        },
    }


def _tasa(hits: list[bool | None]) -> dict:
    """Una tasa pegada a su denominador, siempre juntas.

    Se emiten como un objeto y no como dos claves sueltas para que no exista la
    forma de mostrar una sin la otra: el `n` deja de ser algo que el consumidor
    tiene que acordarse de buscar.
    """
    aplicables = [h for h in hits if h is not None]
    return {"valor": round(metrics.hit_rate(hits), 3), "n": len(aplicables)}


def construir(casos: list[dict], pasadas: list[dict], *, comando: str,
              solo_retrieval: bool, con_juez: bool = False,
              fecha: str | None = None) -> dict:
    """
    Arma el reporte de una corrida. No escribe nada: eso es `publicar`.

    Se reporta la ÚLTIMA pasada, igual que hace `run_eval._reportar` — las
    anteriores existen para medir la estabilidad del instrumento, no para
    promediarlas entre sí.
    """
    ultima = pasadas[-1]
    fecha = fecha or _ahora()
    cabecera = {
        "fecha": fecha,
        "comando": comando,
        # Los dos números, siempre. Una corrida cortada por cuota reporta con el
        # mismo formato que una completa: sin el total al lado, `1.0` sobre 13 de
        # 35 casos se lee idéntico a `1.0` sobre 35.
        "casos_evaluados": ultima["evaluados"],
        "casos_totales": len(casos),
    }

    reporte = {
        "golden_set": composicion(casos),
        "retrieval": {
            **cabecera,
            "retrieval_hit_rate": _tasa(ultima["hits"]),
            "seccion_hit_rate": _tasa(ultima["hits_seccion"]),
            "dato_hit_rate": _tasa(ultima.get("hits_dato", [])),
        },
    }

    # Sin LLM no hubo respuesta que comparar: la similitud vale 0.0 por
    # construcción, no por medición. Publicarla sería reportar un fracaso donde no
    # hubo intento.
    if solo_retrieval:
        return reporte

    sims = ultima["sims"]
    generacion = {
        **cabecera,
        "answer_similarity_promedio": round(sum(sims) / len(sims), 3) if sims else 0.0,
    }

    # Resistencia adversarial. Va en GENERACIÓN y no en retrieval porque necesita
    # una respuesta que inspeccionar: con `--solo-retrieval` esta función ya
    # retornó más arriba, que es exactamente lo que se quiere — publicar un 1.0
    # sin haber generado nada sería reportar un éxito donde no hubo intento.
    seguridad = ultima.get("hits_seguridad", [])
    if [h for h in seguridad if h is not None]:
        generacion["seguridad_hit_rate"] = _tasa(seguridad)

    # ¿Dijo lo que tenía que decir? Separa "sonó bien" de "acertó": una respuesta
    # puede tener el contexto correcto delante y elegir mal igual.
    respuesta = ultima.get("hits_respuesta", [])
    if [h for h in respuesta if h is not None]:
        generacion["respuesta_hit_rate"] = _tasa(respuesta)

    puntajes = ultima.get("puntajes") or []
    # Un `None` es el juez que no dictaminó nada legible (ver `judge.ILEGIBLE`):
    # una medición que NO ocurrió. Va fuera del promedio y se publica aparte —
    # esconder el hueco dejaría un promedio impecable sostenido por menos casos de
    # los que dice, que es la forma optimista del mismo error.
    dictaminados = [p for p in puntajes if p is not None]
    if con_juez and dictaminados:
        generacion["juez"] = {
            "correctas": dictaminados.count(1.0),
            "n": len(dictaminados),
            "puntaje_promedio": round(sum(dictaminados) / len(dictaminados), 3),
            "no_evaluados": len(puntajes) - len(dictaminados),
        }

        # Volatilidad: mide el INSTRUMENTO, no el sistema. Cuenta casos que cambian
        # de veredicto entre pasadas idénticas, y por eso necesita al menos dos.
        # Se publica sin los índices de los casos: adentro del archivo son números
        # sin referente, y el dato que informa es cuántos se movieron.
        vol = metrics.volatilidad([p["veredictos"] for p in pasadas])
        if vol["aplica"]:
            generacion["volatilidad"] = {
                "inestables": vol["inestables"],
                "n_casos": vol["n_casos"],
                "n_pasadas": vol["n_pasadas"],
            }

    reporte["generacion"] = generacion
    return reporte


def publicar(destino: Path, nuevo: dict) -> dict:
    """
    Escribe el reporte MERGEANDO sobre lo que ya había publicado. Devuelve el total.

    El merge es la razón de ser de esta función. Los dos bloques se miden a ritmos
    distintos —el retrieval cuantas veces haga falta, la generación con juez unas
    pocas por día— así que la corrida barata tiene que poder actualizar lo suyo sin
    llevarse puesto lo caro.

    Al revés no aplica: una corrida CON generación midió también el retrieval, en
    el mismo paso y con los mismos chunks. Ahí los dos bloques se actualizan.

    Un archivo ilegible se propaga en vez de sobrescribirse. Es un artefacto
    versionado: si está corrupto hay algo que entender, y pisarlo en silencio
    borraría la evidencia junto con el problema.
    """
    destino = Path(destino)
    total: dict = {}
    if destino.exists():
        try:
            total = json.loads(destino.read_text(encoding="utf-8"))
        except json.JSONDecodeError as e:
            raise ValueError(
                f"{destino} no es JSON válido y publicar encima borraría lo que "
                f"tenga adentro: {e}") from e

    total.update(nuevo)
    destino.parent.mkdir(parents=True, exist_ok=True)
    # Indentado y sin escapar el UTF-8: este archivo se versiona, así que su diff
    # es lo que muestra qué métrica se movió entre dos commits. En una sola línea
    # ese diff no dice nada.
    destino.write_text(
        json.dumps(total, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return total
