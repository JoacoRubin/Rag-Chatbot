"""
Paquete `rag` — núcleo del pipeline RAG.

Responsabilidades separadas por módulo:
- config      : parámetros compartidos (modelo, colección, rutas, LLM)
- ingest      : docs -> chunks -> embeddings -> Chroma
- retrieval   : búsqueda semántica sobre Chroma
- generation  : arma el prompt con contexto y llama al LLM (Sprint 3)
"""
import sys

# Normalización de la salida a UTF-8.
# En Windows la consola arranca en una codificación heredada (cp1252) que no
# puede imprimir acentos ni caracteres como ─ · ✓, y hace que los scripts de
# CLI fallen con UnicodeEncodeError al mostrar sus mensajes. Como todos los
# entry points (scripts/ y api/) importan este paquete, forzar UTF-8 acá lo
# arregla en un único lugar. reconfigure() existe desde Python 3.7; el try
# protege el caso en que stdout/stderr no sean reconfigurables (por ejemplo
# redirigidos o reemplazados en tests).
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass
