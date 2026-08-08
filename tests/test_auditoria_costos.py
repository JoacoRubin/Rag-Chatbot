"""
Tests de la auditoría de costos: que "esto es gratis" sea un CHEQUEO, no una fe.

Por qué existe. El proyecto vive de los free tiers de GCP y de Gemini, y eso
funcionó hasta que dejó de funcionar: hubo un cargo real, y salió de imágenes de
deploy acumuladas en Artifact Registry —no de Gemini, que era el sospechoso
obvio—. El diagnóstico llevó tiempo justamente porque nadie estaba mirando: los
free tiers no avisan cuando te les acercás, y un presupuesto de GCP **alerta pero
no frena** (no existe un botón de "no me cobres más de X").

Lo que se aprendió ahí es que el riesgo no está en el servicio que uno vigila
sino en el que se acumula solo. Este módulo pone números a cada superficie y las
revisa juntas.

La lógica es PURA: recibe el estado ya leído y devuelve los problemas. No llama a
gcloud ni necesita credenciales, así que corre en el carril rápido de CI como
cualquier otro test. Quien junta el estado real es el CLI.

TDD: se escriben ANTES de scripts/auditoria_costos.py (arrancan en rojo).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import auditoria_costos as aud  # noqa: E402


def estado(**cambios) -> dict:
    """Estado REAL medido el 2026-08-07, que es la línea de base sana."""
    base = {
        "registry_bytes": 611_888_000,   # 583,5 MiB: la imagen de producción
        "registry_imagenes": 1,
        "scheduler_jobs": 2,
        "secret_versiones": 3,
        "max_instances": 1,
    }
    base.update(cambios)
    return base


def test_el_estado_actual_no_dispara_alarmas():
    """
    La imagen de hoy SE PASA del free tier de Artifact Registry, y aun así esto
    tiene que pasar: el excedente son ~0,07 GiB, o sea menos de un centavo por
    mes. Una auditoría que se pone roja por USD 0,007 es una auditoría que se
    aprende a ignorar, y entonces no sirve para el cargo que sí importa.
    """
    assert aud.revisar(estado()) == []


# ─── Artifact Registry: el que ya cobró una vez ───────────────────────────────


def test_imagenes_acumuladas_disparan_la_alarma():
    """
    El caso REAL que generó el cargo histórico. Cada imagen pesa ~0,58 GiB: tres
    acumuladas son 1,75 GiB, o sea 1,25 GiB por encima del free tier.
    """
    problemas = aud.revisar(estado(registry_bytes=1_835_664_000, registry_imagenes=3))
    assert problemas
    assert any("registry" in p.lower() or "imagen" in p.lower() for p in problemas)


def test_el_mensaje_del_registry_dice_cuanto_cuesta():
    """
    Un aviso que dice "te pasaste" manda a investigar; uno que dice "te pasaste
    y son USD 0,13 por mes" deja decidir. La diferencia entre las dos es si el
    aviso se acciona o se archiva.
    """
    problemas = aud.revisar(estado(registry_bytes=1_835_664_000, registry_imagenes=3))
    assert any("usd" in p.lower() for p in problemas)


def test_mas_imagenes_de_las_que_deja_la_cleanup_policy():
    """
    `keep-minimum-1` deja UNA. Si aparecen más, la política dejó de aplicarse — y
    eso se nota antes en el conteo que en el tamaño.
    """
    assert any("cleanup" in p.lower() or "polít" in p.lower()
               for p in aud.revisar(estado(registry_imagenes=4)))


# ─── Los free tiers que se pasan por acumulación silenciosa ───────────────────


def test_demasiados_jobs_de_scheduler():
    """Free tier: 3 jobs por mes. El cuarto ya se factura."""
    assert any("scheduler" in p.lower() for p in aud.revisar(estado(scheduler_jobs=4)))


def test_tres_jobs_todavia_entran():
    assert aud.revisar(estado(scheduler_jobs=3)) == []


def test_demasiadas_versiones_de_secretos():
    """
    Free tier: 6 versiones ACTIVAS. Rotar sin deshabilitar las viejas las
    acumula, y ese es exactamente el patrón que se paga sin darse cuenta.
    """
    assert any("secret" in p.lower() for p in aud.revisar(estado(secret_versiones=7)))


# ─── El invariante que sostiene el techo de gasto de Cloud Run ────────────────


def test_max_instances_mayor_a_uno_es_un_riesgo_de_costo():
    """
    Acá `maxScale` se mira como INVARIANTE DE COSTO, no de rate limit (eso lo
    cubre `verificar_deploy.py`). Con una instancia el peor caso es "lento para
    todos"; con varias, el peor caso tiene factura.
    """
    assert any("instancia" in p.lower() or "maxscale" in p.lower()
               for p in aud.revisar(estado(max_instances=3)))


def test_se_reportan_todos_los_problemas_juntos():
    """
    No cortar en el primero: quien audita prefiere ver los cuatro frentes de una
    y no descubrir el segundo después de arreglar el primero.
    """
    problemas = aud.revisar(estado(scheduler_jobs=9, secret_versiones=9,
                                   max_instances=5, registry_imagenes=9))
    assert len(problemas) >= 4


# ─── El cálculo del excedente ─────────────────────────────────────────────────


def test_el_costo_del_registry_se_calcula_sobre_el_EXCEDENTE():
    """Se paga lo que pasa del free tier, no el total almacenado."""
    gib = 1024 ** 3
    assert aud.costo_registry_usd(int(0.5 * gib)) == 0.0      # justo en el tope
    assert aud.costo_registry_usd(int(0.4 * gib)) == 0.0      # por debajo
    assert aud.costo_registry_usd(int(1.5 * gib)) > 0.09      # 1 GiB de exceso
