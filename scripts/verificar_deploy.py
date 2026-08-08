"""
verificar_deploy.py — Controla los invariantes de la config de Cloud Run.

Por qué existe. `deploy/gcp_commands.md` documenta que el servicio está fijado en
`maxScale=1` porque el rate limit por IP usa un contador EN MEMORIA: con más de
una instancia, cada una lleva su propia cuenta y el límite efectivo se multiplica
por la cantidad de instancias. Se midió en producción con `maxScale=3` y el
límite real era 3× el configurado. El mismo documento admitía:

    "Este invariante NO está cubierto por ningún test: vive en la configuración
    de Cloud Run, no en el repo."

Y ahí está el problema. Violarlo no rompe nada visible: el servicio responde
igual, la suite sigue verde, y la protección contra el vaciado de la cuota gratis
desaparece en silencio. Un invariante que solo vive en prosa es un invariante que
alguien va a violar de buena fe, seis meses después, sin enterarse.

Este módulo lo hace EJECUTABLE, en dos momentos distintos:

  1. ANTES de desplegar — `deploy/deploy.sh` valida la configuración que está por
     aplicar y aborta si viola algo.
  2. CONTRA EL SERVICIO VIVO — `python scripts/verificar_deploy.py` lee la config
     actual con `gcloud run services describe` y avisa si alguien la cambió a
     mano por la consola. Ese es el caso que ningún script de deploy puede
     atajar solo.

`revisar()` y `desde_gcloud()` son funciones PURAS: no llaman a gcloud ni
necesitan credenciales. Por eso `tests/test_deploy_invariantes.py` corre en el
carril rápido de CI como cualquier otro test.

Uso:
    python scripts/verificar_deploy.py                     # contra el servicio vivo
    python scripts/verificar_deploy.py --json config.json  # contra un archivo
"""
import argparse
import json
import shutil
import subprocess
import sys

# El corpus y la colección se mueven juntos. Si `COLLECTION_NAME` apunta a otro
# lado, el retrieval responde con documentos de otro dominio: no falla, responde
# mal. Es el mismo invariante que cuida `tests/test_golden_set.py`, acá aplicado
# a lo que queda configurado en la nube.
COLECCION_ESPERADA = "hermanos-jota"

# Claves que NUNCA pueden viajar como env var en claro. Como env var son legibles
# con solo permiso de lectura del proyecto, y lo grave no es tanto la exposición
# como que vuelve CARO rotarlas — un secreto caro de rotar no se rota nunca.
SECRETOS_OBLIGATORIOS = ("GEMINI_API_KEY", "RAG_API_KEY")

SERVICIO = "rag-api"
REGION = "southamerica-east1"


def revisar(config: dict) -> list[str]:
    """
    Devuelve la lista de violaciones. Vacía = la configuración es válida.

    Devuelve TODAS las que encuentre en vez de cortar en la primera: quien está
    por desplegar prefiere enterarse de los tres problemas de una, no descubrir
    el segundo después de arreglar el primero y volver a correr.
    """
    problemas: list[str] = []
    _revisar_escalado(config, problemas)
    _revisar_secretos(config, problemas)
    _revisar_coleccion(config, problemas)
    return problemas


def _revisar_escalado(config: dict, problemas: list[str]) -> None:
    """El invariante central: maxScale vs el backend del rate limit."""
    max_inst = config.get("max_instances")
    backend = (config.get("rate_limit_backend") or "memory").strip().lower()

    if max_inst is None:
        problemas.append(
            "max-instances NO está declarado: el servicio escala sin tope. "
            "El rate limit por IP en memoria deja de significar nada y el gasto "
            "no tiene techo. Fijalo con --max-instances=1.")
        return

    if max_inst > 1 and backend != "firestore":
        problemas.append(
            f"max-instances={max_inst} con RATE_LIMIT_BACKEND='{backend}'. "
            f"El contador en memoria es POR INSTANCIA: el límite efectivo pasa a "
            f"ser {max_inst}× el configurado, en silencio (medido en producción). "
            f"O se baja a --max-instances=1, o se pasa RATE_LIMIT_BACKEND a "
            f"'firestore' EN EL MISMO CAMBIO. OJO: firestore necesita la API "
            f"habilitada, la base creada (su ubicación es PERMANENTE) y "
            f"roles/datastore.user en la service account; sin eso degrada a "
            f"memoria sin avisar.")


def _revisar_secretos(config: dict, problemas: list[str]) -> None:
    desde_secret_manager = set(config.get("secretos") or ())
    env = config.get("env") or {}
    for clave in SECRETOS_OBLIGATORIOS:
        if clave in desde_secret_manager:
            continue
        if clave in env:
            problemas.append(
                f"{clave} está como env var EN CLARO. Tiene que venir de Secret "
                f"Manager (--update-secrets {clave}=<secreto>:latest).")
        else:
            problemas.append(
                f"{clave} no está configurada desde Secret Manager.")


def _revisar_coleccion(config: dict, problemas: list[str]) -> None:
    coleccion = (config.get("env") or {}).get("COLLECTION_NAME")
    if coleccion and coleccion != COLECCION_ESPERADA:
        problemas.append(
            f"COLLECTION_NAME='{coleccion}' pero el corpus horneado en la imagen "
            f"es '{COLECCION_ESPERADA}'. El retrieval buscaría en un índice que "
            f"no corresponde al corpus: no falla, responde con documentos de otro "
            f"dominio.")


def desde_gcloud(crudo: dict) -> dict:
    """
    Traduce la salida de `gcloud run services describe --format=json`.

    Dos formas de la API de Knative que conviene no adivinar:
      - el escalado viaja como ANOTACIÓN y es un STRING ("1", no 1);
      - los secretos no aparecen como valor sino en `valueFrom.secretKeyRef`.
    """
    plantilla = crudo.get("spec", {}).get("template", {})
    anotaciones = plantilla.get("metadata", {}).get("annotations", {})
    spec = plantilla.get("spec", {})
    contenedores = spec.get("containers") or [{}]
    variables = contenedores[0].get("env") or []

    env, secretos = {}, []
    for v in variables:
        if "valueFrom" in v:
            secretos.append(v["name"])
        else:
            env[v["name"]] = v.get("value", "")

    # Sin la anotación, el servicio NO tiene tope. Traducir esa ausencia a 1
    # sería fabricar la respuesta tranquilizadora justo en el caso a detectar.
    escala = anotaciones.get("autoscaling.knative.dev/maxScale")

    return {
        "max_instances": int(escala) if escala not in (None, "") else None,
        "rate_limit_backend": env.get("RATE_LIMIT_BACKEND", "memory"),
        "concurrency": spec.get("containerConcurrency"),
        "secretos": secretos,
        "env": env,
    }


def _leer_servicio(servicio: str, region: str) -> dict:
    """Config actual del servicio. Requiere gcloud autenticado."""
    # `shutil.which` y no "gcloud" pelado: en Windows el ejecutable real es
    # `gcloud.cmd` y `subprocess` no aplica PATHEXT, así que fallaba con "no está
    # en el PATH" justo en la máquina donde gcloud SÍ está instalado — que es la
    # máquina desde la que se despliega. Mismo arreglo que en auditoria_costos.py.
    binario = shutil.which("gcloud")
    if binario is None:
        raise FileNotFoundError("gcloud")
    salida = subprocess.run(
        [binario, "run", "services", "describe", servicio,
         f"--region={region}", "--format=json"],
        capture_output=True, text=True, check=True,
    )
    return json.loads(salida.stdout)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Controla los invariantes de la config de Cloud Run.")
    parser.add_argument("--json", metavar="ARCHIVO",
                        help="Lee la salida de `gcloud run services describe "
                             "--format=json` de un archivo en vez de llamar a "
                             "gcloud (para probar sin credenciales).")
    parser.add_argument("--servicio", default=SERVICIO)
    parser.add_argument("--region", default=REGION)
    # Modo INTENCIÓN: valida la config que se está por aplicar, antes de que
    # exista. Lo usa `deploy/deploy.sh` para abortar temprano. Vive acá y no
    # reescrito en bash a propósito: el invariante tiene UNA sola implementación,
    # y es la que los tests cubren.
    parser.add_argument("--intencion", action="store_true",
                        help="Valida los valores que se pasan por flags en vez "
                             "de leer el servicio desplegado.")
    parser.add_argument("--max-instances", type=int, dest="max_instances")
    parser.add_argument("--rate-limit-backend", dest="backend", default="memory")
    parser.add_argument("--coleccion", default=COLECCION_ESPERADA)
    parser.add_argument("--secretos", default=",".join(SECRETOS_OBLIGATORIOS),
                        help="Lista separada por comas de las claves que vienen "
                             "de Secret Manager.")
    args = parser.parse_args()

    if args.intencion:
        config = {
            "max_instances": args.max_instances,
            "rate_limit_backend": args.backend,
            "concurrency": None,
            "secretos": [s for s in args.secretos.split(",") if s],
            "env": {"COLLECTION_NAME": args.coleccion},
        }
        problemas = revisar(config)
        if not problemas:
            print("OK — la configuración que se va a aplicar respeta los "
                  "invariantes.")
            return 0
        print(f"{len(problemas)} VIOLACIÓN(ES) en la config a aplicar:\n",
              file=sys.stderr)
        for p in problemas:
            print(f"  · {p}\n", file=sys.stderr)
        return 1

    if args.json:
        crudo = json.loads(open(args.json, encoding="utf-8").read())
    else:
        try:
            crudo = _leer_servicio(args.servicio, args.region)
        except FileNotFoundError:
            print("No está `gcloud` en el PATH.", file=sys.stderr)
            return 2
        except subprocess.CalledProcessError as e:
            print(f"gcloud falló: {e.stderr.strip()}", file=sys.stderr)
            return 2

    config = desde_gcloud(crudo)
    problemas = revisar(config)

    print(f"Servicio: {args.servicio} ({args.region})")
    print(f"  max-instances      : {config['max_instances']}")
    print(f"  RATE_LIMIT_BACKEND : {config['rate_limit_backend']}")
    print(f"  concurrency        : {config['concurrency']}")
    print(f"  desde Secret Manager: {', '.join(config['secretos']) or '(ninguno)'}")

    if not problemas:
        print("\n  OK — la configuración respeta todos los invariantes.")
        return 0

    print(f"\n  {len(problemas)} VIOLACIÓN(ES):\n")
    for p in problemas:
        print(f"  · {p}\n")
    return 1


if __name__ == "__main__":
    sys.exit(main())
