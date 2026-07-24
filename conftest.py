"""
conftest.py (raíz) — configuración de pytest a nivel proyecto.

Asegura que la raíz del proyecto esté en sys.path para poder importar el paquete
de evaluación `eval/`, que es una herramienta de DESARROLLO (no se instala ni va
al Docker de producción, por eso no está en pyproject). Los paquetes `rag` y
`api` sí se importan vía la instalación editable (pip install -e .).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
