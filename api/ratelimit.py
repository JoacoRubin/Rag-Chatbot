"""
ratelimit.py — Rate limiting con backend intercambiable (Tier 3.7).

Dos backends:
  - 'memory' (default): contador en memoria por instancia (vive en main.py).
    Simple y gratis; alcanza cuando Cloud Run corre UNA instancia.
  - 'firestore': contador distribuido de VENTANA FIJA, compartido entre TODAS las
    instancias. Resiste el escenario multi-instancia, a costa de latencia y de una
    escritura por request (ojo con el free tier de Firestore a alto volumen).

El núcleo `_permitir` es PURO: recibe `incrementar` como dependencia, así se testea
sin tocar Firestore (se le inyecta un contador de mentira). El adaptador real de
Firestore es una capa fina encima.
"""
from functools import lru_cache


def _permitir(ip: str, *, ahora: float, incrementar, limit: int, window: int) -> bool:
    """
    Ventana fija: el tiempo se agrupa en 'buckets' de `window` segundos. Cada
    request incrementa el contador del bucket actual de esa IP; si la cuenta NUEVA
    supera `limit`, se corta. `incrementar(clave) -> int` devuelve la cuenta ya
    incrementada (atómica en el backend real).
    """
    bucket = int(ahora // window)
    cuenta = incrementar(f"{ip}:{bucket}")
    return cuenta <= limit


@lru_cache(maxsize=1)
def _cliente_firestore():
    """Crea el cliente de Firestore una sola vez (usa credenciales del entorno)."""
    from google.cloud import firestore

    return firestore.Client()


def _incrementar_firestore(clave: str) -> int:
    """Incremento atómico del contador `clave` en Firestore; devuelve la cuenta nueva."""
    from google.cloud import firestore

    ref = _cliente_firestore().collection("rate_limits").document(clave)
    ref.set({"count": firestore.Increment(1)}, merge=True)
    return ref.get().get("count") or 0


def allow_firestore(ip: str, *, limit: int, window: int) -> bool:
    """Backend distribuido: aplica `_permitir` con el contador real de Firestore."""
    import time

    return _permitir(ip, ahora=time.time(), incrementar=_incrementar_firestore,
                     limit=limit, window=window)
