"""
metrics.py — Métricas de evaluación del RAG (funciones puras).

Dos preguntas que responde toda evaluación de RAG:
  1. ¿El retrieval trajo el documento correcto?  -> retrieval_hit / hit_rate
  2. ¿La respuesta generada se parece a la esperada?  -> cosine_similarity

Son funciones puras (matemática sobre listas/vectores): no tocan Chroma, ni el
modelo, ni Gemini. Se testean gratis. La corrida real vive en run_eval.py.
"""
import numpy as np


def retrieval_hit(fuentes_recuperadas: list[str], fuente_esperada: str | None) -> bool:
    """
    ¿El retrieval trajo la fuente correcta?

    Si `fuente_esperada` es None, es un caso NEGATIVO (pregunta fuera de los
    documentos): el acierto es NO haber recuperado ninguna fuente, porque el
    umbral de relevancia tiene que haber cortado antes de inventar.
    """
    if fuente_esperada is None:
        return len(fuentes_recuperadas) == 0
    return fuente_esperada in fuentes_recuperadas


def hit_rate(hits: list[bool]) -> float:
    """Fracción de casos en los que el retrieval acertó (0..1)."""
    return sum(1 for h in hits if h) / len(hits) if hits else 0.0


def cosine_similarity(a, b) -> float:
    """Similitud coseno entre dos vectores (0..1 para embeddings normales)."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-10))


def resumen(hits: list[bool], similitudes: list[float]) -> dict:
    """Agrega las métricas por caso en un reporte global."""
    return {
        "n": len(hits),
        "retrieval_hit_rate": round(hit_rate(hits), 3),
        "answer_similarity_promedio": (
            round(sum(similitudes) / len(similitudes), 3) if similitudes else 0.0
        ),
    }
