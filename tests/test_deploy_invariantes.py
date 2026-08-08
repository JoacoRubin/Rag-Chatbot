"""
Tests de los invariantes de la configuración de Cloud Run.

Por qué existe este archivo. `deploy/gcp_commands.md` documenta que el servicio
está fijado en `maxScale=1` porque el rate limit por IP usa un contador EN
MEMORIA: con más de una instancia, cada una lleva su propia cuenta y el límite
efectivo se multiplica (medido en producción con `maxScale=3` — el límite real
era 3× el configurado). Y el propio documento se acusa solo:

    "Este invariante NO está cubierto por ningún test: vive en la configuración
    de Cloud Run, no en el repo."

Eso es exactamente lo que lo vuelve peligroso. Subir `maxScale` sin pasar
`RATE_LIMIT_BACKEND` a `firestore` no rompe nada visible: el servicio responde
igual, los tests siguen verdes, y la protección contra el vaciado de la cuota
gratis desaparece EN SILENCIO. Un invariante que solo vive en prosa es un
invariante que alguien va a violar de buena fe.

Acá se vuelve ejecutable. `scripts/verificar_deploy.py` toma la configuración
—la que se va a aplicar, o la que el servicio tiene puesta AHORA, leída con
`gcloud run services describe`— y devuelve la lista de violaciones. La lógica es
pura: no llama a gcloud ni necesita credenciales, así que corre en el carril
rápido de CI como cualquier otro test.

TDD: se escriben ANTES de scripts/verificar_deploy.py (arrancan en rojo).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import verificar_deploy  # noqa: E402


def cfg(**cambios) -> dict:
    """Configuración VÁLIDA de base; cada test rompe solo lo que quiere probar."""
    base = {
        "max_instances": 1,
        "rate_limit_backend": "memory",
        "concurrency": 40,
        "secretos": ["GEMINI_API_KEY", "RAG_API_KEY"],
        "env": {"COLLECTION_NAME": "hermanos-jota"},
    }
    base.update(cambios)
    return base


def test_la_configuracion_de_produccion_no_tiene_violaciones():
    assert verificar_deploy.revisar(cfg()) == []


# ─── El invariante central: maxScale vs el backend del rate limit ─────────────


def test_subir_max_instances_con_el_limitador_en_memoria_es_violacion():
    """
    EL test que motiva todo el archivo.

    Con el contador en memoria y N instancias, el límite por IP pasa a ser
    N × RATE_LIMIT sin que nada falle ni se note.
    """
    violaciones = verificar_deploy.revisar(cfg(max_instances=3))
    assert violaciones, "maxScale=3 con limitador en memoria tiene que ser un fallo"
    assert any("firestore" in v.lower() for v in violaciones), (
        "El mensaje tiene que decir CÓMO se arregla, no solo que está mal.")


def test_subir_max_instances_con_firestore_esta_permitido():
    """El backend distribuido es justamente lo que habilita escalar."""
    assert verificar_deploy.revisar(
        cfg(max_instances=3, rate_limit_backend="firestore")) == []


def test_una_sola_instancia_con_firestore_tambien_es_valido():
    """Más caro de lo necesario, pero no rompe ningún invariante."""
    assert verificar_deploy.revisar(
        cfg(max_instances=1, rate_limit_backend="firestore")) == []


def test_max_instances_sin_definir_se_trata_como_ilimitado():
    """
    Cloud Run sin `--max-instances` escala solo. Un campo ausente NO puede
    leerse como "está todo bien": es el peor caso posible para este invariante.
    """
    conf = cfg()
    del conf["max_instances"]
    assert verificar_deploy.revisar(conf), (
        "Sin maxScale declarado, el servicio escala libre: eso es la violación "
        "más grave, no la ausencia de un dato.")


# ─── Secretos: nunca en claro ─────────────────────────────────────────────────


def test_las_claves_tienen_que_venir_de_secret_manager():
    """
    `GEMINI_API_KEY` y `RAG_API_KEY` como env var en claro son legibles con solo
    permiso de lectura del proyecto. Lo grave no es tanto la exposición como que
    vuelve CARO rotarlas — y un secreto caro de rotar no se rota nunca.
    """
    violaciones = verificar_deploy.revisar(
        cfg(secretos=["GEMINI_API_KEY"],
            env={"COLLECTION_NAME": "hermanos-jota", "RAG_API_KEY": "abc123"}))
    assert any("RAG_API_KEY" in v for v in violaciones)


def test_un_secreto_faltante_no_se_confunde_con_uno_en_claro():
    """Que no esté configurado y que esté mal configurado son cosas distintas."""
    violaciones = verificar_deploy.revisar(cfg(secretos=["GEMINI_API_KEY"]))
    assert any("RAG_API_KEY" in v for v in violaciones)
    assert not any("en claro" in v for v in violaciones)


# ─── El corpus y la colección viajan en pareja ────────────────────────────────


def test_la_coleccion_tiene_que_coincidir_con_la_del_codigo():
    """
    `COLLECTION_NAME` apuntando a otra colección hace que el retrieval responda
    con documentos de otro dominio. No falla: responde mal.
    """
    violaciones = verificar_deploy.revisar(
        cfg(env={"COLLECTION_NAME": "otra-cosa"}))
    assert any("COLLECTION_NAME" in v for v in violaciones)


# ─── Lectura de lo que `gcloud describe` devuelve de verdad ───────────────────


def test_traduce_la_salida_de_gcloud_describe():
    """
    La forma REAL de `gcloud run services describe --format=json`: el escalado
    vive en una anotación de string (no un entero) y los secretos en el
    `valueFrom` de cada env var.
    """
    crudo = {
        "spec": {"template": {
            "metadata": {"annotations": {
                "autoscaling.knative.dev/maxScale": "1"}},
            "spec": {
                "containerConcurrency": 40,
                "containers": [{"env": [
                    {"name": "COLLECTION_NAME", "value": "hermanos-jota"},
                    {"name": "RATE_LIMIT_BACKEND", "value": "memory"},
                    {"name": "GEMINI_API_KEY", "valueFrom": {
                        "secretKeyRef": {"name": "gemini-api-key", "key": "latest"}}},
                    {"name": "RAG_API_KEY", "valueFrom": {
                        "secretKeyRef": {"name": "rag-api-key", "key": "latest"}}},
                ]}],
            },
        }},
    }
    conf = verificar_deploy.desde_gcloud(crudo)
    assert conf["max_instances"] == 1
    assert conf["rate_limit_backend"] == "memory"
    assert conf["concurrency"] == 40
    assert set(conf["secretos"]) == {"GEMINI_API_KEY", "RAG_API_KEY"}
    assert conf["env"]["COLLECTION_NAME"] == "hermanos-jota"
    assert verificar_deploy.revisar(conf) == []


def test_sin_anotacion_de_maxscale_queda_indefinido_y_no_en_uno():
    """
    Si Cloud Run no devuelve la anotación, el servicio NO tiene tope. Traducir
    esa ausencia a 1 sería fabricar la respuesta tranquilizadora justo en el
    caso que hay que detectar.
    """
    crudo = {"spec": {"template": {"metadata": {"annotations": {}},
                                   "spec": {"containers": [{"env": []}]}}}}
    conf = verificar_deploy.desde_gcloud(crudo)
    assert conf.get("max_instances") is None
    assert verificar_deploy.revisar(conf)
