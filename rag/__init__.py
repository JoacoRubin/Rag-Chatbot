"""
Paquete `rag` — núcleo del pipeline RAG.

Responsabilidades separadas por módulo:
- config      : parámetros compartidos (modelo, colección, rutas, LLM)
- ingest      : docs -> chunks -> embeddings -> Chroma
- retrieval   : búsqueda semántica sobre Chroma
- generation  : arma el prompt con contexto y llama al LLM (Sprint 3)
"""
