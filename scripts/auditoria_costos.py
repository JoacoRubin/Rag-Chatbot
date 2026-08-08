"""
auditoria_costos.py — Que "esto es gratis" sea un CHEQUEO y no una creencia.

Por qué existe. El proyecto vive de los free tiers de GCP y de Gemini, y eso
funcionó hasta que dejó de funcionar: hubo un cargo real y salió de **imágenes de
deploy acumuladas en Artifact Registry**, no de Gemini —que era el sospechoso
obvio—. El diagnóstico llevó tiempo porque nadie estaba mirando.

Dos cosas que hacen a este riesgo distinto de los demás:

  1. Los free tiers NO avisan cuando te les acercás. Se pasan en silencio.
  2. Un presupuesto de GCP **alerta pero no frena**. Se puede tener un budget de
     USD 1,30 y gastar 500: GCP manda mails mientras se gasta. No existe un botón
     de "no me cobres más de X".

O sea que la única defensa real es mirar seguido, y mirar seguido a mano no
ocurre. Esto lo automatiza.

Lo que NO hace: no apaga nada. Un kill-switch (budget → Pub/Sub → Function que
deshabilita el billing) está deliberadamente descartado en `gcp_commands.md`,
porque deshabilitar el billing apaga el proyecto entero — y para una pieza de
portfolio en búsqueda laboral, que un reclutador entre y encuentre el servicio
muerto es peor que pagar unos dólares.

`revisar()` y `costo_registry_usd()` son PURAS: reciben el estado ya leído. Por
eso `tests/test_auditoria_costos.py` corre en CI sin credenciales.

Uso:
    python scripts/auditoria_costos.py
"""
import argparse
import json
import shutil
import subprocess
import sys
import urllib.request

GIB = 1024 ** 3

# ─── Free tiers (verificados 2026-08-07) ──────────────────────────────────────
REGISTRY_GRATIS_BYTES = int(0.5 * GIB)      # Artifact Registry: 0,5 GiB/mes
REGISTRY_USD_POR_GIB = 0.10                 # y USD 0,10 por GiB de exceso
SCHEDULER_JOBS_GRATIS = 3                   # Cloud Scheduler: 3 jobs/mes
SECRET_VERSIONES_GRATIS = 6                 # Secret Manager: 6 versiones activas

# Cuánto excedente mensual se tolera sin alarma. NO es cero a propósito: la
# imagen de producción sola ya se pasa por ~0,07 GiB (menos de un centavo al
# mes), y una auditoría que se pone roja por USD 0,007 es una auditoría que se
# aprende a ignorar. Este umbral deja pasar el piso irreducible y salta cuando
# aparece algo que de verdad se acumula.
UMBRAL_USD_MENSUAL = 0.05

# La cleanup policy `keep-minimum-1` deja UNA imagen. Más que eso significa que
# la política dejó de aplicarse, y se nota antes en el conteo que en el tamaño.
IMAGENES_ESPERADAS = 1

PROYECTO = "project-04188e27-d274-44fa-aca"
REGION = "southamerica-east1"
REPO = "rag"
SERVICIO = "rag-api"
SECRETOS = ("gemini-api-key", "rag-api-key")


def costo_registry_usd(bytes_totales: int) -> float:
    """
    Costo mensual del EXCEDENTE de Artifact Registry, no del total almacenado.

    Se paga lo que pasa del free tier. Calcularlo sobre el total daría un número
    varias veces más grande que la factura real, y un aviso que exagera se
    descarta igual que uno que miente.
    """
    exceso = max(0, bytes_totales - REGISTRY_GRATIS_BYTES)
    return exceso / GIB * REGISTRY_USD_POR_GIB


def revisar(estado: dict) -> list[str]:
    """Devuelve TODOS los problemas encontrados. Vacía = todo dentro de free tier."""
    problemas: list[str] = []

    imagenes = estado.get("registry_imagenes", 0)
    tamano = estado.get("registry_bytes", 0)
    costo = costo_registry_usd(tamano)

    if imagenes > IMAGENES_ESPERADAS:
        problemas.append(
            f"Artifact Registry tiene {imagenes} imágenes y la cleanup policy "
            f"`keep-minimum-1` debería dejar {IMAGENES_ESPERADAS}. Revisá que la "
            f"política siga aplicada: `gcloud artifacts repositories describe "
            f"{REPO} --location={REGION}`. Cada imagen pesa ~0,58 GiB, así que "
            f"acumularlas es exactamente lo que generó el cargo histórico.")

    if costo > UMBRAL_USD_MENSUAL:
        problemas.append(
            f"Artifact Registry: {tamano / GIB:.2f} GiB almacenados contra "
            f"{REGISTRY_GRATIS_BYTES / GIB:.1f} GiB de free tier → ~USD "
            f"{costo:.2f}/mes. Borrá las imágenes que no sirven a ningún "
            f"revisión de Cloud Run.")

    jobs = estado.get("scheduler_jobs", 0)
    if jobs > SCHEDULER_JOBS_GRATIS:
        problemas.append(
            f"Cloud Scheduler tiene {jobs} jobs y el free tier son "
            f"{SCHEDULER_JOBS_GRATIS}/mes. El excedente se factura por job.")

    versiones = estado.get("secret_versiones", 0)
    if versiones > SECRET_VERSIONES_GRATIS:
        problemas.append(
            f"Secret Manager tiene {versiones} versiones ACTIVAS y el free tier "
            f"son {SECRET_VERSIONES_GRATIS}. Rotar sin deshabilitar las viejas "
            f"las acumula: `gcloud secrets versions disable <n> --secret=<s>`.")

    max_inst = estado.get("max_instances")
    if max_inst is None or max_inst > 1:
        problemas.append(
            f"Cloud Run con max-instances={max_inst}. Con UNA instancia el peor "
            f"caso de un pico de tráfico es 'lento para todos'; con varias, el "
            f"peor caso tiene factura. Es además el invariante del rate limit "
            f"(ver scripts/verificar_deploy.py).")

    return problemas


# ─── Lectura del estado real ──────────────────────────────────────────────────


def _gcloud(*args: str) -> str:
    # `shutil.which` y no "gcloud" pelado: en Windows el ejecutable real es
    # `gcloud.cmd`, y `subprocess` no aplica PATHEXT. Sin esto, el script falla
    # con "no está en el PATH" en la máquina donde gcloud SÍ está instalado —
    # justo la máquina desde la que se audita.
    binario = shutil.which("gcloud")
    if binario is None:
        raise FileNotFoundError("gcloud")
    return subprocess.run([binario, *args], capture_output=True, text=True,
                          check=True).stdout.strip()


def _tamano_del_registry() -> int:
    """
    Bytes almacenados en el repositorio, leídos de la REST API.

    NO se usa `gcloud artifacts repositories describe --format=json` porque ese
    JSON **no trae `sizeBytes`** (sí lo trae la salida legible, como "Repository
    Size: 611.888MB", que es texto formateado y no un dato). Leerlo de ahí con un
    `.get("sizeBytes", 0)` devuelve 0 en silencio, y una auditoría que informa
    "0,000 GiB" sobre un repositorio de 0,57 GiB es peor que no tener auditoría:
    da tranquilidad falsa sobre justo la superficie que ya cobró una vez.
    """
    token = _gcloud("auth", "print-access-token")
    url = (f"https://artifactregistry.googleapis.com/v1/projects/{PROYECTO}"
           f"/locations/{REGION}/repositories/{REPO}")
    pedido = urllib.request.Request(url, headers={
        "Authorization": f"Bearer {token}",
        "X-Goog-User-Project": PROYECTO,
    })
    with urllib.request.urlopen(pedido, timeout=30) as r:
        datos = json.loads(r.read().decode("utf-8"))

    if "sizeBytes" not in datos:
        raise RuntimeError(
            "La API de Artifact Registry no devolvió `sizeBytes`. Se corta acá a "
            "propósito en vez de asumir 0: un tamaño que falta y se reporta como "
            "cero deja creyendo que no hay nada almacenado.")
    return int(datos["sizeBytes"])


def leer_estado() -> dict:
    """Junta el estado real del proyecto. Requiere gcloud autenticado."""
    imagenes = [x for x in _gcloud(
        "artifacts", "versions", "list", "--package=rag-api",
        f"--repository={REPO}", f"--location={REGION}",
        "--format=value(name)").splitlines() if x.strip()]

    jobs = [x for x in _gcloud(
        "scheduler", "jobs", "list", f"--location={REGION}",
        "--format=value(name)").splitlines() if x.strip()]

    versiones = 0
    for secreto in SECRETOS:
        salida = _gcloud("secrets", "versions", "list", secreto,
                         "--filter=state=ENABLED", "--format=value(name)")
        versiones += len([x for x in salida.splitlines() if x.strip()])

    escala = _gcloud(
        "run", "services", "describe", SERVICIO, f"--region={REGION}",
        "--format=value(spec.template.metadata.annotations["
        "'autoscaling.knative.dev/maxScale'])")

    return {
        "registry_bytes": _tamano_del_registry(),
        "registry_imagenes": len(imagenes),
        "scheduler_jobs": len(jobs),
        "secret_versiones": versiones,
        "max_instances": int(escala) if escala.strip() else None,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Audita que el proyecto siga dentro de los free tiers.")
    parser.add_argument("--json", metavar="ARCHIVO",
                        help="Lee el estado de un archivo en vez de llamar a "
                             "gcloud (para probar sin credenciales).")
    args = parser.parse_args()

    if args.json:
        estado = json.loads(open(args.json, encoding="utf-8").read())
    else:
        try:
            estado = leer_estado()
        except FileNotFoundError:
            print("No está `gcloud` en el PATH.", file=sys.stderr)
            return 2
        except subprocess.CalledProcessError as e:
            print(f"gcloud falló: {e.stderr.strip()[:300]}", file=sys.stderr)
            return 2

    costo = costo_registry_usd(estado["registry_bytes"])
    print("== AUDITORÍA DE COSTOS ==\n")
    print(f"  Artifact Registry : {estado['registry_bytes'] / GIB:.3f} GiB "
          f"({estado['registry_imagenes']} imagen/es) → ~USD {costo:.3f}/mes")
    print(f"  Cloud Scheduler   : {estado['scheduler_jobs']}/{SCHEDULER_JOBS_GRATIS} jobs")
    print(f"  Secret Manager    : {estado['secret_versiones']}/"
          f"{SECRET_VERSIONES_GRATIS} versiones activas")
    print(f"  Cloud Run         : max-instances={estado['max_instances']}")

    problemas = revisar(estado)
    if not problemas:
        print(f"\n  OK — todo dentro de los free tiers (piso irreducible: "
              f"~USD {costo:.3f}/mes de Artifact Registry).")
        print("  Recordá: un presupuesto de GCP ALERTA, no frena. Esto tampoco.")
        return 0

    print(f"\n  {len(problemas)} AVISO(S):\n")
    for p in problemas:
        print(f"  · {p}\n")
    return 1


if __name__ == "__main__":
    sys.exit(main())
