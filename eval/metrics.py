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
                  fuente_esperada: str | list[str] | None) -> bool | None:
    """
    ¿El retrieval trajo alguna fuente aceptable? True / False / None (no aplica).

    `fuente_esperada` admite una LISTA porque un corpus real tiene redundancia
    legítima: un FAQ resume lo que dicen las políticas, y la respuesta vive de
    verdad en los dos documentos. Exigir uno puntual mide qué documento quedó
    primero, no si el retrieval encontró la información.

    Con `None` el caso es NEGATIVO (pregunta fuera de los documentos) y la
    métrica NO APLICA. Y esto es lo importante: el retrieval siempre devuelve K
    chunks —el umbral de relevancia se aplica después, en la generación—, así que
    un negativo jamás puede "acertar" el retrieval. Contarlo como fallo mete en
    el promedio un fracaso imposible de evitar. Lo que se mide en un caso
    negativo es la RESPUESTA (que el bot se haya negado), no el retrieval.
    """
    if fuente_esperada is None:
        return None
    aceptables = ([fuente_esperada] if isinstance(fuente_esperada, str)
                  else list(fuente_esperada))
    return any(f in fuentes_recuperadas for f in aceptables)


def hit_rate(hits: list[bool | None]) -> float:
    """Fracción de aciertos sobre los casos APLICABLES (los `None` se ignoran)."""
    aplicables = [h for h in hits if h is not None]
    return sum(1 for h in aplicables if h) / len(aplicables) if aplicables else 0.0


def cosine_similarity(a, b) -> float:
    """Similitud coseno entre dos vectores (0..1 para embeddings normales)."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-10))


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
