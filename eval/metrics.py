"""
metrics.py — Métricas de evaluación del RAG (funciones puras).

Dos preguntas que responde toda evaluación de RAG:
  1. ¿El retrieval trajo el documento correcto?  -> retrieval_hit / hit_rate
  2. ¿La respuesta generada se parece a la esperada?  -> cosine_similarity

Son funciones puras (matemática sobre listas/vectores): no tocan Chroma, ni el
modelo, ni Gemini. Se testean gratis. La corrida real vive en run_eval.py.
"""
import numpy as np


def retrieval_hit(fuentes_recuperadas: list[str],
                  fuente_esperada: str | list[str] | None = None,
                  fuentes_requeridas: list[str] | None = None) -> bool | None:
    """
    ¿El retrieval trajo lo que hacía falta? True / False / None (no aplica).

    Hay DOS semánticas, y confundirlas arruina la medición:

    - `fuentes_requeridas` → tienen que estar TODAS. Es para preguntas de
      SÍNTESIS, cuya respuesta correcta exige combinar dos documentos. Recuperar
      uno solo no es medio acierto: es una respuesta incompleta.
    - `fuente_esperada` → basta con UNA de la lista. Es para la redundancia
      legítima del corpus (un FAQ que resume las políticas): la respuesta vive
      de verdad en los dos lados, y exigir uno puntual mide qué documento quedó
      primero en el ranking, no si el retrieval encontró la información.

    Con ambas en None el caso es NEGATIVO (pregunta fuera de los documentos) y la
    métrica NO APLICA. Esto importa: el retrieval siempre devuelve K chunks —el
    umbral de relevancia se aplica después, en la generación—, así que un negativo
    jamás puede "acertar" el retrieval. Contarlo como fallo mete en el promedio un
    fracaso imposible de evitar. Lo que se mide ahí es la RESPUESTA (que el bot se
    haya negado), no la recuperación.
    """
    if fuentes_requeridas:
        return all(f in fuentes_recuperadas for f in fuentes_requeridas)
    if fuente_esperada is None:
        return None
    aceptables = ([fuente_esperada] if isinstance(fuente_esperada, str)
                  else list(fuente_esperada))
    return any(f in fuentes_recuperadas for f in aceptables)


def seccion_hit(secciones_recuperadas: list[str],
                seccion_esperada: str | list[str] | None) -> bool | None:
    """
    ¿El retrieval trajo la SECCIÓN correcta? Señal más fina que la del archivo.

    Existe por un caso concreto: una pregunta de seguimiento recuperó el archivo
    correcto —así que `retrieval_hit` marcó HIT— pero la sección equivocada, y la
    respuesta salió mal igual. El hit rate a nivel archivo esconde ese fracaso:
    en un documento con secciones bien distintas, acertar el archivo puede no
    querer decir nada.

    Admite una LISTA por el mismo motivo que `fuente_esperada`: el FAQ resume las
    políticas, así que la misma respuesta vive en la sección de la política Y en
    la del FAQ. Recuperar cualquiera de las dos es un acierto.

    Devuelve None si el caso no declara sección esperada (no aplica), para que
    esta métrica se pueda adoptar de a poco sin ensuciar el promedio.
    """
    if not seccion_esperada:
        return None
    aceptables = ([seccion_esperada] if isinstance(seccion_esperada, str)
                  else list(seccion_esperada))
    return any(esp in (s or "") for esp in aceptables for s in secciones_recuperadas)


def hit_rate(hits: list[bool | None]) -> float:
    """Fracción de aciertos sobre los casos APLICABLES (los `None` se ignoran)."""
    aplicables = [h for h in hits if h is not None]
    return sum(1 for h in aplicables if h) / len(aplicables) if aplicables else 0.0


def cosine_similarity(a, b) -> float:
    """Similitud coseno entre dos vectores (0..1 para embeddings normales)."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-10))


def dispersion(valores: list[float]) -> dict:
    """
    Promedio y RANGO de una métrica medida varias veces.

    Existe porque este eval no es un instrumento de precisión: se comprobó que
    dos corridas idénticas del mismo golden set, con el mismo código y
    temperatura 0, difieren — la inferencia de un LLM en servidores compartidos
    no es determinista. Reportar un número solo invita a leer como mejora lo que
    es ruido. El rango es lo que dice cuánto tembló el instrumento, y por lo
    tanto qué diferencia empieza a significar algo.
    """
    if not valores:
        return {"n": 0}
    promedio = sum(valores) / len(valores)
    return {
        "n": len(valores),
        "promedio": round(promedio, 3),
        "min": round(min(valores), 3),
        "max": round(max(valores), 3),
        "rango": round(max(valores) - min(valores), 3),
    }


def desglose(etiquetas: list[str], hits: list[bool | None],
             similitudes: list[float]) -> dict[str, dict]:
    """
    Agrupa las métricas por etiqueta (se usa para separar fácil de difícil).

    Un promedio único mezcla dos preguntas que conviene no mezclar: "¿rompí algo
    que ya andaba?" (los casos fáciles, que funcionan de test de regresión) y
    "¿cuánto me falta en lo difícil?" (los casos nuevos, que son la brújula). El
    mismo dato, separado, informa el doble.
    """
    grupos: dict[str, dict] = {}
    for etiqueta, hit, sim in zip(etiquetas, hits, similitudes):
        g = grupos.setdefault(etiqueta, {"hits": [], "sims": []})
        g["hits"].append(hit)
        g["sims"].append(sim)
    return {k: resumen(v["hits"], v["sims"]) for k, v in grupos.items()}


def resumen(hits: list[bool | None], similitudes: list[float]) -> dict:
    """Agrega las métricas por caso en un reporte global.

    Se informa `n_con_fuente_esperada` al lado del hit rate para que el número
    diga sobre cuántos casos se calculó. Un promedio sin su denominador a la
    vista es una invitación a leerlo mal.
    """
    return {
        "n": len(hits),
        "n_con_fuente_esperada": len([h for h in hits if h is not None]),
        "retrieval_hit_rate": round(hit_rate(hits), 3),
        "answer_similarity_promedio": (
            round(sum(similitudes) / len(similitudes), 3) if similitudes else 0.0
        ),
    }
