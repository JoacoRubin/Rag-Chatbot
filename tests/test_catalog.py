"""
Tests del módulo de catálogo.

No pegan a la red: prueban el normalizado, el formateo del bloque que va al
prompt y el reconocimiento de productos mencionados. La parte de red (`fetch`)
se prueba apagando la feature y monkeypatcheando, sin salir a internet.
"""
import rag.catalog as catalog

PRODUCTOS = [
    {"id": "1", "nombre": "Sillón Copacabana", "precio": 320000,
     "disponible": True, "lowStockMessage": "Última unidad",
     "descripcion": "Sillón de una plaza tapizado en bouclé.",
     "imagenUrl": "/images/copacabana.png",
     "detalles": {"Medidas": "80 × 85 × 75 cm", "Materiales": "Nogal"}},
    {"id": "2", "nombre": "Sofá Patagonia", "precio": 245000,
     "disponible": False, "lowStockMessage": "Sin stock",
     "descripcion": "Sofá de tres cuerpos en lino.",
     "imagenUrl": "/images/patagonia.png", "detalles": {}},
]


# ─── Normalizado de la respuesta de la API ────────────────────────────────────

def test_normaliza_respuesta_envuelta_en_data():
    """La API de la mueblería envuelve en {"data": [...]}."""
    assert catalog._normalizar({"data": PRODUCTOS}) == PRODUCTOS


def test_normaliza_lista_pelada():
    """Una API REST pelada devuelve la lista directo."""
    assert catalog._normalizar(PRODUCTOS) == PRODUCTOS


def test_normaliza_payload_inesperado_no_rompe():
    assert catalog._normalizar({"otra_cosa": 1}) == []
    assert catalog._normalizar("qué es esto") == []
    assert catalog._normalizar(None) == []


def test_normaliza_descarta_elementos_no_dict():
    assert catalog._normalizar([{"nombre": "ok"}, "basura", 42]) == [{"nombre": "ok"}]


# ─── Formateo del bloque que va al prompt ─────────────────────────────────────

def test_formatear_incluye_nombre_precio_y_descripcion():
    texto = catalog.formatear(PRODUCTOS)
    assert "Sillón Copacabana" in texto
    assert "320000" in texto
    assert "Sillón de una plaza tapizado en bouclé." in texto


def test_formatear_marca_el_sin_stock():
    """Clave: el modelo no puede recomendar como disponible algo agotado."""
    texto = catalog.formatear(PRODUCTOS)
    assert "SIN STOCK" in texto                    # Sofá Patagonia: disponible=False
    assert "Stock: Última unidad" in texto          # Sillón Copacabana: lowStockMessage


def test_formatear_disponible_sin_mensaje_de_poco_stock():
    """Sin lowStockMessage (stock normal, no 'últimas unidades'), texto genérico."""
    producto = [{"nombre": "Mesa de Noche Aconcagua", "precio": 85000, "disponible": True}]
    texto = catalog.formatear(producto)
    assert "Stock: disponible" in texto


def test_formatear_producto_sin_campo_disponible_asume_disponible():
    """Defensivo: si el campo faltara, asumir DISPONIBLE es el error seguro.

    Regresión del bug real: antes se leía `stock` (que ya no existe en la API),
    default 0 → TODO el catálogo se marcaba SIN STOCK sin importar el real."""
    producto = [{"nombre": "Butaca Mendoza", "precio": 95000}]
    texto = catalog.formatear(producto)
    assert "SIN STOCK" not in texto


def test_formatear_aplana_los_detalles():
    texto = catalog.formatear(PRODUCTOS)
    assert "Medidas: 80 × 85 × 75 cm" in texto
    assert "Materiales: Nogal" in texto


def test_formatear_separa_productos_con_linea_en_blanco():
    assert "\n\n" in catalog.formatear(PRODUCTOS)


def test_formatear_ignora_productos_sin_nombre():
    assert catalog.formatear([{"precio": 100}]) == ""


def test_formatear_catalogo_vacio():
    assert catalog.formatear([]) == ""


# ─── Productos mencionados en la respuesta ────────────────────────────────────

def test_detecta_producto_mencionado():
    texto = "Te recomiendo el Sillón Copacabana, que entra en tu presupuesto."
    encontrados = catalog.mencionados(texto, PRODUCTOS)
    assert len(encontrados) == 1
    assert encontrados[0]["nombre"] == "Sillón Copacabana"
    assert encontrados[0]["precio"] == 320000
    assert encontrados[0]["imagenUrl"] == "/images/copacabana.png"


def test_detecta_varios_productos():
    texto = "El Sofá Patagonia y el Sillón Copacabana son los más grandes."
    assert len(catalog.mencionados(texto, PRODUCTOS)) == 2


def test_deteccion_es_case_insensitive():
    assert len(catalog.mencionados("quiero el sillón copacabana", PRODUCTOS)) == 1


def test_sin_menciones_devuelve_lista_vacia():
    texto = "Los envíos a CABA tardan 3 días hábiles."
    assert catalog.mencionados(texto, PRODUCTOS) == []


def test_mencionados_expone_disponible_no_stock():
    texto = "Te recomiendo el Sofá Patagonia."
    encontrados = catalog.mencionados(texto, PRODUCTOS)
    assert encontrados[0]["disponible"] is False
    assert "stock" not in encontrados[0]


# ─── fetch(): comportamiento sin red ──────────────────────────────────────────

def test_fetch_apagado_si_no_hay_url(monkeypatch):
    """Sin CATALOG_API_URL la feature queda off y no se sale a la red."""
    monkeypatch.setattr(catalog.config, "CATALOG_API_URL", "")
    assert catalog.fetch() == []


def test_fetch_falla_blando_si_la_api_esta_caida(monkeypatch):
    """Si el catálogo se cae, el bot tiene que seguir respondiendo políticas."""
    monkeypatch.setattr(catalog.config, "CATALOG_API_URL", "http://no-existe.local/x")
    monkeypatch.setattr(catalog, "_cache", None)

    def explota(url, timeout):
        raise OSError("connection refused")

    monkeypatch.setattr(catalog, "_descargar", explota)
    assert catalog.fetch() == []          # devuelve vacío, NO lanza excepción


def test_fetch_usa_copia_vieja_si_la_api_se_cae(monkeypatch):
    """Catálogo viejo es mejor que ningún catálogo."""
    monkeypatch.setattr(catalog.config, "CATALOG_API_URL", "http://x.local/p")
    monkeypatch.setattr(catalog, "_cache", (0.0, PRODUCTOS))   # cache expirado

    def explota(url, timeout):
        raise OSError("timeout")

    monkeypatch.setattr(catalog, "_descargar", explota)
    assert catalog.fetch() == PRODUCTOS


def test_fetch_cachea_y_no_repite_la_llamada(monkeypatch):
    """Dos preguntas seguidas no le pegan dos veces a la API de productos."""
    monkeypatch.setattr(catalog.config, "CATALOG_API_URL", "http://x.local/p")
    monkeypatch.setattr(catalog.config, "CATALOG_TTL_SECONDS", 300)
    monkeypatch.setattr(catalog, "_cache", None)
    llamadas = []

    def contar(url, timeout):
        llamadas.append(url)
        return PRODUCTOS

    monkeypatch.setattr(catalog, "_descargar", contar)
    catalog.fetch()
    catalog.fetch()
    assert len(llamadas) == 1
