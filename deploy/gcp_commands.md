# Comandos de deploy en GCP

Estado real del deploy (verificado el 2026-07-30). Reemplaza el placeholder del
Sprint 5 por lo que efectivamente está corriendo.

| Dato | Valor |
|---|---|
| Proyecto | `project-04188e27-d274-44fa-aca` (number `505192322875`) |
| Servicio | `rag-api` |
| Región | `southamerica-east1` |
| URL | `https://rag-api-505192322875.southamerica-east1.run.app` |

> **Gotcha de Windows**: el wrapper `gcloud.cmd` se rompe con cualquier argumento
> que contenga espacios (`--schedule='*/10 * * * *'`, filtros de `logging read`
> con `AND`, `--display-name` con espacios). Si pasa, invocar por PowerShell:
> `powershell -NoProfile -Command "& 'C:\...\gcloud.cmd' <args>"`
>
> **Los bloques de abajo están en sintaxis bash.** La `\` al final de línea es
> continuación de bash y PowerShell NO la entiende: devuelve
> `ERROR: unrecognized arguments: \`. Pegá el comando en UNA sola línea (o usá
> backtick `` ` `` como continuación). Y envolvé los pares `CLAVE=valor` en
> comillas simples: un token generado con `secrets.token_urlsafe` puede empezar
> con `-` y sin comillas se parsea como si fuera otra flag.

---

## 1. Deploy de la API

Dos pasos: buildear al repositorio `rag` y desplegar esa imagen.

```bash
IMG=southamerica-east1-docker.pkg.dev/project-04188e27-d274-44fa-aca/rag/rag-api

gcloud builds submit --tag $IMG:<tag> --timeout=2400s

gcloud run deploy rag-api --image=$IMG:<tag> --region=southamerica-east1
```

🚨 **NO usar `gcloud run deploy --source .`**, por más que sea un comando en vez de
dos. Esa flag crea y usa un repositorio propio llamado `cloud-run-source-deploy`,
que es exactamente el que se acumuló hasta **13,61 GB** y hubo que borrar entero
(ver §7). Buildear al repo `rag` mantiene UNA sola fuente de imágenes, con su
cleanup policy puesta. Si alguien corre `--source .` una vez, el repo viejo vuelve
a existir —vacío y sin política— y la fuga arranca de nuevo.

⚠️ **El build respeta `.gcloudignore`, NO `.gitignore`.** El `.gcloudignore` de
este repo deja subir `chroma_db/` a propósito: el `COPY chroma_db/` del Dockerfile
la necesita. Si se borra ese archivo, gcloud cae al `.gitignore` —que sí ignora
`chroma_db/`— y el build falla en la nube.

## 2. Variables de entorno

```bash
# AGREGA o actualiza, preservando el resto
gcloud run services update rag-api \
  --region=southamerica-east1 \
  --update-env-vars COLLECTION_NAME=hermanos-jota
```

🚨 **Nunca uses `--set-env-vars` sobre este servicio.** Esa flag REEMPLAZA todas
las variables: borraría `COLLECTION_NAME`, `CATALOG_API_URL` y —lo peor— la
referencia de `GEMINI_API_KEY` a Secret Manager, dejando el servicio sin LLM.

🚨 **Ningún secreto va como env var en claro.** `RAG_API_KEY` vivía así y era
legible con solo permiso de lectura del proyecto: aparecía en
`gcloud run services describe`, en la consola y en los logs de auditoría. El
problema de fondo no era la exposición —ese token solo da cuota, no datos— sino
que lo volvía **difícil de rotar**: había que tocar la config del servicio y
coordinar con el backend que lo consume. Un secreto caro de rotar termina no
rotándose nunca.

```bash
# Crear el secreto (una vez)
printf '%s' '<token>' | gcloud secrets create rag-api-key \
  --data-file=- --replication-policy=automatic

# Permiso a la service account del servicio
gcloud secrets add-iam-policy-binding rag-api-key \
  --member="serviceAccount:505192322875-compute@developer.gserviceaccount.com" \
  --role="roles/secretmanager.secretAccessor"

# Sacarlo de las env vars y engancharlo desde Secret Manager
gcloud run services update rag-api \
  --region=southamerica-east1 \
  --remove-env-vars RAG_API_KEY \
  --update-secrets RAG_API_KEY=rag-api-key:latest
```

⚠️ `--update-secrets` AGREGA preservando el resto. `--set-secrets` REEMPLAZA
todos los mapeos y dejaría al servicio sin `GEMINI_API_KEY`. Es la misma trampa
que con las env vars, un nivel más abajo.

**Rotar de acá en más es una línea** (y no requiere redeploy si la referencia es
`:latest`, aunque sí reiniciar las instancias para que la relean):

```bash
printf '%s' '<token-nuevo>' | gcloud secrets versions add rag-api-key --data-file=-
```

El token sigue siendo el mismo que antes de la migración: **mover no es rotar**.
Rotarlo de verdad exige coordinar con el backend de Hermanos Jota, que lo manda en
cada request; cambiarlo de un lado solo le corta el carril de servicio.

Variables actuales:

| Variable | Origen |
|---|---|
| `GEMINI_API_KEY` | Secret Manager (`gemini-api-key`) |
| `COLLECTION_NAME` | `hermanos-jota` |
| `CATALOG_API_URL` | backend de la mueblería, `/api/productos` |
| `CATALOG_IMAGE_BASE` | sitio público de la tienda (Netlify) |
| `RAG_API_KEY` | Secret Manager (`rag-api-key`) — token de servicio, ver `CLAUDE.md` |

`CATALOG_IMAGE_BASE` apunta al **sitio**, no al backend: la API de productos devuelve
`imagenUrl` relativa (`/images/X.png`) y esa ruta solo existe en el sitio público
—contra el host de la API da 404—. Sin esta variable el servicio funciona igual, pero
las tarjetas de producto del chat salen sin foto:

```bash
gcloud run services update rag-api \
  --region=southamerica-east1 \
  --update-env-vars CATALOG_IMAGE_BASE=https://<sitio-de-la-tienda>
```

## 3. Topes de escala (límite de gasto)

```bash
gcloud run services update rag-api \
  --region=southamerica-east1 \
  --max-instances=3 \
  --concurrency=40
```

El techo de daño no es `max-instances` solo: es **`max-instances × concurrency`**.
Con los defaults previos (10 × 160) el servicio podía disparar 1.600 llamadas
concurrentes a Gemini; ahora son 120. Importa porque `/ask` es público.

`--cpu-boost` ya está activo: da CPU extra durante el arranque, lo que acorta la
carga del modelo de embeddings en el cold start.

## 4. Keepalive (Cloud Scheduler)

```bash
gcloud scheduler jobs create http rag-keepalive \
  --location=southamerica-east1 \
  --schedule='*/10 * * * *' \
  --uri='https://rag-api-505192322875.southamerica-east1.run.app/health' \
  --http-method=GET --attempt-deadline=90s

gcloud scheduler jobs list --location=southamerica-east1
gcloud scheduler jobs run rag-keepalive --location=southamerica-east1   # forzar
```

**Por qué Cloud Scheduler y no GitHub Actions.** Se probó con Actions y se
descartó con datos: sus cron son *best-effort* y llegaban cada **58-71 minutos**
con un `*/10`. Cloud Run escala a cero a los ~15 min, así que el servicio quedaba
dormido el 75% del tiempo. Cloud Scheduler disparó a las `05:00:02Z` con el mismo
cron: **2 segundos de desvío**. Entra en el free tier (3 jobs/mes).

Cold start medido: **~35s en frío contra ~1,1s caliente**. Por eso el keepalive
importa: la diferencia la paga el primer visitante después de un rato de calma.

## 5. Diagnóstico

```bash
# Config actual (escala, concurrencia, cpu-boost)
gcloud run services describe rag-api --region=southamerica-east1 \
  --format="value(spec.template.metadata.annotations['autoscaling.knative.dev/maxScale'],spec.template.spec.containerConcurrency)"

# Logs: sirve para VER el ciclo de sueño y despertar
gcloud logging read 'resource.labels.service_name=rag-api' --limit=10 --freshness=30m \
  --format='value(timestamp,textPayload)'
```

En los logs se lee el ciclo completo, que es la mejor forma de confirmar que el
keepalive funciona:

```
04:35:34  POST /ask -> 200 (13379 ms)
04:50:39  Shutting down                            ← escaló a cero, 15 min justos
04:57:10  Starting new instance. Reason: AUTOSCALING ← lo despertó el scheduler
```

## 6. Verificar el estado desde afuera

```bash
curl -X POST -H "Content-Type: application/json" \
  -d '{"question":"hola"}' \
  https://rag-api-505192322875.southamerica-east1.run.app/ask
```

El código dice todo: `200` = vivo · `429` = rate limit por IP · `401` = falta el
token con `RAG_REQUIRE_AUTH=true`.

---

## 6.b Deploy sin riesgo: revisión con tag y sin tráfico

Buildear NO es correr. Para validar una imagen contra la infraestructura real sin
exponer la demo, se despliega una revisión con URL propia y **cero tráfico**:

```bash
gcloud run deploy rag-api --image=<IMAGEN>:<tag> --region=southamerica-east1 \
  --no-traffic --tag=onnx
# queda en https://onnx---rag-api-<hash>-rj.a.run.app, con 0% del tráfico

# recién cuando se comprobó que anda:
gcloud run services update-traffic rag-api --region=southamerica-east1 \
  --to-revisions=rag-api-00024-juh=100
```

Así se midió el A/B de ONNX contra torch: dos revisiones, las dos sin tráfico, las
dos arrancando en frío, misma región y misma config. **33,24 s contra 15,70 s.**

### 🚨 `--to-latest` NO significa "la revisión que quiero"

Significa **la última CREADA**. Y después de un A/B, la última creada es la
revisión de PRUEBA, no la buena.

Pasó de verdad en esta migración: con producción ya migrada a ONNX, se corrió
`--to-latest` creyendo que dejaba el servicio "en estado normal". La última
revisión creada era la del baseline con la imagen VIEJA, así que el comando
**devolvió producción a torch en silencio** — salida exitosa, cero advertencias.

```bash
# Verificar SIEMPRE qué revisión quedó sirviendo, y con qué imagen:
gcloud run services describe rag-api --region=southamerica-east1 \
  --format="value(status.traffic[0].revisionName,spec.template.spec.containers[0].image)"
```

Para volver al modo "servir la última" de forma segura, el orden importa: primero
desplegar la imagen BUENA (queda como última creada), después borrar la de prueba,
y recién ahí `--to-latest`. Una revisión no se puede borrar mientras sea la última
creada (`FAILED_PRECONDITION`), que es justamente lo que fuerza ese orden.

## 7. Costo: limpieza de Artifact Registry

**Cada `gcloud run deploy --source .` deja una imagen nueva en Artifact Registry, y
nadie las borra.** Al 2026-08-01 había **15 imágenes acumuladas = 12,86 GB**, de las
cuales **una sola estaba en uso**. Las otras 14 eran cadáveres de deploys viejos.

Eso es lo que produjo el primer cargo real del proyecto ($0,08 en julio). No es un
gasto puntual: es una fuga que **crece ~$0,08/mes por cada deploy, para siempre**.

| Concepto | Valor |
|---|---|
| Free tier de Artifact Registry | 0,5 GB |
| Precio del excedente | $0,10 / GB / mes |
| 12,86 GB acumulados | ~$1,24 / mes si no se toca |

### La política (ya aplicada)

```bash
gcloud artifacts repositories set-cleanup-policies rag \
  --location=southamerica-east1 --policy=cleanup-policy.json --no-dry-run
```

```json
[
  { "name": "keep-minimum-1", "action": { "type": "Keep" },
    "mostRecentVersions": { "keepCount": 1 } },
  { "name": "delete-untagged", "action": { "type": "Delete" },
    "condition": { "tagState": "UNTAGGED", "olderThan": "3d" } },
  { "name": "delete-old", "action": { "type": "Delete" },
    "condition": { "olderThan": "7d" } }
]
```

⚠️ **`delete-untagged` NO alcanza: `deploy.sh` taggea cada build.** La regla de las
untagged parece la que limpia el goteo, y no limpia nada — `deploy/deploy.sh` buildea
con una tag nueva por deploy (`v12`, `meta`, `obs-evals`…), así que toda imagen vieja
nace **tagueada** y la única regla que la alcanza es `delete-old`. Con la ventana
original de 30 d, cada deploy dejaba 612 MB estacionados un mes. Medido el 2026-08-13:
dos imágenes tagueadas, 1,22 GB, ~$0,07/mes por una sola que sobraba. **Por eso la
ventana bajó de 30 d a 7 d.** Si algún día los deploys dejan de taggear, `delete-old`
deja de ser la regla que importa y vuelve a serlo `delete-untagged`.

⚠️ **`keep-minimum-1` protege la imagen MÁS RECIENTE, no la DESPLEGADA.** Coinciden
mientras el último deploy sea el que está sirviendo — que es el caso normal, pero no
un invariante. Después de un rollback a una imagen anterior, la que Cloud Run sirve ya
no es la más nueva, y `delete-old` la borra al cumplir la ventana. **Un rollback no se
hace apuntando a una imagen vieja: se rebuildea desde git y se deploya de nuevo.**

⚠️ **`keepCount: 1` significa que NO hay rollback.** Es una decisión consciente: con
0,61 GB por imagen (multi-etapa; eran 0,88 GB cuando torch viajaba en la imagen final)
y 0,5 GB de free tier, cada versión extra retenida se paga entera — las capas **no se
deduplican entre builds**, así que dos imágenes son 1,22 GB, no 0,61 + delta. Para
subir a 3 (y recuperar rollback a costa de ~$0,12/mes más), cambiar `keepCount` en
`deploy/cleanup-policy.json` y reaplicar.

⚠️ **`--no-dry-run` es lo que la vuelve real.** Sin esa flag la política se guarda
pero solo *reporta* en los logs lo que borraría, sin borrar nada. Verificar con:

```bash
gcloud artifacts repositories describe rag \
  --location=southamerica-east1 --format="value(cleanupPolicyDryRun)"
# vacío/False = está borrando de verdad
```

### Borrado manual (el arrastre inicial)

La política no retroactiva el pasado de golpe, así que las 14 viejas se borraron a
mano. **Nunca borrar sin antes averiguar cuál sirve tráfico**:

```bash
gcloud run services describe rag-api --region=southamerica-east1 \
  --format="value(spec.template.spec.containers[0].image)"

gcloud artifacts docker images delete <IMAGEN>@sha256:<digest> --delete-tags --quiet
```

⚠️ **Borrar una imagen inutiliza las revisiones viejas de Cloud Run que la
referencian**: siguen listadas, pero no pueden levantar instancias. El rollback a
esas revisiones deja de existir. Es irreversible.

### 🚨 Borrar las imágenes NO libera el espacio: hay que borrar el REPOSITORIO

Éste es el hallazgo más caro de la limpieza, y contradice lo que parecía sentido común.

Después de borrar 16 imágenes a lo largo del día, `repositories list` seguía marcando
**13,94 GB**. Lo primero fue asumir que era el reporte, que está cacheado. No lo era —
se midieron los bytes reales:

```bash
# Los bytes que se facturan de verdad, no el numero cacheado del repositorio
gcloud artifacts files list --repository=rag --location=southamerica-east1 --format=json \
  | python -c "import sys,json; d=json.load(sys.stdin); \
      print(sum(int(f.get('sizeBytes',0) or 0) for f in d)/1024**3, 'GB')"
```

**157 archivos, 13,61 GB almacenados** con UNA sola imagen viva de 0,57 GB. El repo
tenía 1 paquete y 1 versión: los otros 156 archivos eran capas sin dueño. La
recolección asincrónica **no había reclamado nada** y no hay API pública para
forzarla.

La salida fue recrear el repositorio, en un orden que no puede alterarse porque
producción depende del repo viejo hasta el paso 3:

```bash
# 1. repo nuevo, con su cleanup policy desde el minuto cero
gcloud artifacts repositories create rag --repository-format=docker \
  --location=southamerica-east1
gcloud artifacts repositories set-cleanup-policies rag \
  --location=southamerica-east1 --policy=deploy/cleanup-policy.json --no-dry-run

# 2. buildear ahi (`gcloud artifacts docker images copy` NO existe en gcloud 577)
gcloud builds submit --tag southamerica-east1-docker.pkg.dev/<proyecto>/rag/rag-api:<tag>

# 3. mover produccion al repo nuevo y VERIFICAR que responde
gcloud run deploy rag-api --image=.../rag/rag-api:<tag> --region=southamerica-east1 \
  --no-traffic --tag=repo2          # probar primero, ver §6.b
gcloud run services update-traffic rag-api --region=southamerica-east1 --to-latest

# 4. recien ahora, borrar el viejo entero
gcloud artifacts repositories delete cloud-run-source-deploy --location=southamerica-east1
```

Resultado, **verificado y no estimado**: `13,61 GB → 0,570 GB` (13 archivos), o sea
0,070 GB facturables sobre el free tier de 0,5 GB = **USD 0,007/mes**. Y el número
del repo nuevo es exacto de entrada, sin lag, porque nunca tuvo capas huérfanas.

⚠️ **Invertir el orden tira el servicio abajo.** Borrar el repositorio mientras la
revisión activa apunta a una imagen suya no rompe la instancia que ya está corriendo
—la imagen está bajada— pero el próximo arranque en frío falla al no poder hacer el
pull. Se cae cuando Cloud Run recicla, o sea más tarde y sin relación aparente con
el borrado.

### Las capas NO se comparten entre builds

Intuición razonable y equivocada: uno espera que la capa de `torch` (417,9 MB, idéntica
en todos los builds) se guarde una sola vez. **No pasa.** Los números:

| Medición | Valor |
|---|---|
| Una imagen (manifest, comprimido) | **0,88 GB** en 12 capas |
| 15 imágenes, si nada se compartiera | 13,2 GB |
| 15 imágenes, medido real | **12,86 GB** |

Apenas 0,34 GB de ahorro en 14 imágenes. **Cada deploy guarda 0,88 GB enteros de nuevo.**

¿Por qué? Cloud Build corre en máquinas limpias sin cache local, y `pip install` no es
determinístico byte a byte (timestamps, metadata, `.pyc`). La capa resultante tiene un
digest distinto en cada build, y Artifact Registry deduplica por digest.

**Corolario importante**: reordenar el `Dockerfile` para poner las deps antes del código
—la optimización obvia— **no deduplica nada por sí sola**. Haría falta cache de build
explícita (`--cache-from` o Kaniko). Sin eso, el reordenamiento acelera builds locales
y nada más.

Desglose de las capas (`docker manifest` de la imagen activa):

```
417,9 MB  torch (CPU-only, ya optimizado)
226,2 MB  deps de pip install -e . (chromadb, sentence-transformers…)
210,0 MB  modelo de embeddings horneado
 29,4 MB  python:3.11-slim
 13,8 MB  base debian
 ~1,4 MB  código + chroma_db
```

### Costo esperado y camino a cero

| Escenario | Storage | Facturable | Costo/mes |
|---|---|---|---|
| Sin política (15 imágenes) | 12,86 GB | 12,36 GB | ~$1,24 |
| `keepCount: 3` | 2,64 GB | 2,14 GB | ~$0,21 |
| **`keepCount: 1` (actual)** | **0,88 GB** | **0,38 GB** | **~$0,04** |
| Imagen < 0,5 GB | < 0,5 GB | 0 | **$0** |

El último renglón exige recortar ~0,4 GB, y los candidatos son `torch` (418 MB) + el
modelo horneado (210 MB): el 71 % de la imagen. La salida sería **ONNX Runtime** en vez
de `sentence-transformers` — mismo modelo MiniLM, mismos pesos, sin torch, y `chromadb`
**ya trae onnxruntime instalado** (su embedding function por defecto es MiniLM en ONNX).

**No se hizo, y la razón importa**: obliga a re-ingestar el corpus y re-validar el golden
set. Cambiar el motor de embeddings por 4 centavos es optimizar la métrica equivocada. El
argumento real a favor es otro: **el cold start de ~35 s es mayormente importar torch**, y
eso lo paga el visitante de la demo. Si alguna vez se encara, que sea por el cold start.

## 8. Alertas de presupuesto

Ya existen dos, y **cubren de sobra** (verificado 2026-08-13):

| Nombre | Monto | Alcance | Umbrales |
|---|---|---|---|
| `$1 Alerta de presupuesto mensual` | USD 1 | toda la cuenta de facturación | 50 / 90 / 100 / 150 % |
| `alerta-rag-hj` | USD 1,30 | `projects/505192322875` | 50 / 90 / 100 / 150 % |

La de USD 1 dispara su primer aviso en **USD 0,50** — muy por debajo de cualquier
desvío relevante para este proyecto. No hace falta ninguna más: un tercer presupuesto
solapado solo agrega mails, no información.

```bash
gcloud billing budgets list --billing-account=01CB2B-270C8A-110680
```

🚨 **`thresholdPercent` es una FRACCIÓN, no un porcentaje.** `0.5` es 50 %, `1.0` es
100 %, `1.5` es 150 %. Y `0.01` es **1 %**, no 1 % de nada razonable: sobre un budget
de USD 1,30 es un tripwire armado en **USD 0,013**.

`alerta-rag-hj` tenía exactamente eso — `[0.5, 0.9, 1.0, 0.01]`, con el `0.01` donde
el otro presupuesto tiene `1.5` — y mandaba un mail todos los meses alrededor del
día 3 por un centavo y medio. Corregido el 2026-08-13. **Una alerta que grita por
nada no es una alerta: es ruido, y el ruido hace tomar malas decisiones** — esta casi
motivó apagar la demo del portfolio para ahorrar doce centavos al año.

```bash
# El flag NO es --threshold-rule (no existe): es --add-threshold-rule,
# y para reemplazar la lista entera hay que combinarlo con --clear-threshold-rules.
gcloud billing budgets update <BUDGET_ID> \
  --billing-account=01CB2B-270C8A-110680 \
  --clear-threshold-rules \
  --add-threshold-rule=percent=0.5,basis=current-spend \
  --add-threshold-rule=percent=0.9,basis=current-spend \
  --add-threshold-rule=percent=1.0,basis=current-spend \
  --add-threshold-rule=percent=1.5,basis=current-spend
```

El monto de USD 1,30 es un `specifiedAmount` escrito a mano, no un número calculado.
GCP también acepta `lastPeriodAmount`, que auto-ajusta el budget al gasto del mes
anterior; acá no se usa. Si el monto parece arbitrario es porque lo es.

🚨 **Un presupuesto de GCP es una ALERTA, no un TOPE.** Avisa; no frena nada. Se puede
tener un budget de USD 1 y gastar USD 500 — GCP manda mails mientras se gastan. **No
existe un botón de "no me cobres más de X".**

El único freno real es un kill-switch (budget → Pub/Sub → Cloud Function que deshabilita
el billing del proyecto). **Deliberadamente NO se implementó**, y hay tres razones, no
una (reevaluado el 2026-08-13; la cuenta tiene `roles/billing.admin`, así que es
construible — no se descartó por no poder):

1. Deshabilitar el billing **apaga el proyecto entero**. Para una pieza de portfolio en
   búsqueda laboral, que un reclutador entre y encuentre el servicio muerto es peor que
   pagar unos dólares. La reactivación además es manual.
2. **Dispara TARDE.** Los datos de facturación de GCP no son en tiempo real: se
   actualizan cada varias horas. El kill-switch no ve el gasto cuando ocurre, lo ve
   después. No es un tope real-time, es un freno de mano con retraso — se puede pasar
   del monto igual.
3. Es un mecanismo cuyo **modo de falla es peor que el riesgo que cubre**: se dispara
   solo, tarde, y deja el portfolio caído sin intervención humana. Contra un gasto real
   de ~USD 0,01/mes y tráfico de usuarios reales igual a cero (medido el 2026-08-13 en
   los logs: los únicos hits a `/ask` en 7 días eran pruebas propias), la protección es
   más peligrosa que la amenaza.

Revisar esta decisión si alguna vez hay tráfico real sostenido. Hoy no lo hay.

### Cuál es el tope de daño real

No es el rate limit —es por IP y se esquiva con IPs distintas—: es **`maxScale=1`**.
Con una sola instancia, el peor caso es "lento para todos", no "carísimo".

Y se puede poner número: una instancia de 2 vCPU + 4 GiB saturada las 24 h en
`southamerica-east1` (Tier 2) ronda los **USD 0,29/hora ≈ USD 7/día**. Ese es el techo
*de velocidad* de gasto, y existe únicamente porque `maxScale=1` impide levantar una
segunda instancia: con el default de Cloud Run (100) se multiplica por cien. Con la
alerta en 50 % de USD 1,30, una saturación así manda mail en ~2 h. ⚠️ Las tarifas de
Tier 2 acá están de memoria, sin verificar contra la página de precios — sirven para el
orden de magnitud, no para presupuestar.

El free tier
de Cloud Run (180.000 vCPU-s/mes ÷ 2 vCPU = 90.000 s de instancia) alcanza para unas
**6.500 preguntas mensuales** a ~13 s cada una. Ver §"Escalado: `maxScale=1` NO es
arbitrario" — ese valor sostiene dos invariantes a la vez: el rate limit y el costo.

---

## Pendiente / no hecho

- **La CREACIÓN de infraestructura no está versionada.** Los jobs de Scheduler,
  los secretos y el repositorio de Artifact Registry viven solo en GCP: si se
  recrea el proyecto, se rehacen a mano con este documento. Un Terraform sería la
  mejora real acá.
  El DESPLIEGUE, en cambio, ya está codificado en `deploy/deploy.sh`, con sus
  invariantes validados antes y después (ver §"Escalado"). Se separó a propósito:
  retrofittear Terraform sobre un Cloud Run ya desplegado exige `terraform import`
  o destruir y recrear la URL pública que el portfolio linkea, y eso arriesga lo
  único que hoy funciona. El script da la parte del valor que no cuesta ese riesgo.
- El bucket de Cloud Storage para los documentos (idea original del Sprint 5)
  nunca se usó: la ingesta se hornea en la imagen vía `COPY chroma_db/`.

## Escalado: `maxScale=1` NO es arbitrario

```bash
gcloud run services update rag-api --region=southamerica-east1 --max-instances=1
```

El servicio está fijado en **una instancia a propósito**, y no por costo: el rate
limit por IP usa un contador **en memoria**, así que con más de una instancia cada
una lleva su propia cuenta y el límite efectivo se multiplica por la cantidad de
instancias. Se midió en producción con `maxScale=3`: el límite real era 3× el
configurado.

Se arregló el SUPUESTO (que corría en una sola instancia) en vez del contador. No
hace falta un sistema distribuido para sostener una escala que este servicio no
tiene, y un contador compartido cuesta una escritura + una lectura por request en
el camino crítico.

⚠️ **Si alguna vez hay que subir `maxScale`, hay que pasar `RATE_LIMIT_BACKEND` a
`firestore` EN EL MISMO CAMBIO.** El backend distribuido ya está escrito y testeado
(`api/ratelimit.py`), pero requiere habilitar la API de Firestore, crear la base
—la ubicación es PERMANENTE— y darle `roles/datastore.user` a la service account.
Sin eso, `RATE_LIMIT_BACKEND=firestore` degrada a memoria en silencio (ver
`api/main.py::_limite_ok`) y deja creyendo que hay protección distribuida.

Este invariante **SÍ está cubierto**, desde dos lados:

- `scripts/verificar_deploy.py` lo implementa una sola vez, y
  `tests/test_deploy_invariantes.py` lo cubre con 10 tests que corren en el
  carril rápido de CI (la lógica es pura: no llama a gcloud ni necesita
  credenciales).
- `deploy/deploy.sh` lo valida ANTES de buildear y otra vez DESPUÉS, contra el
  servicio ya desplegado.

Lo que sigue sin poder atajarse desde el repo es que alguien cambie la config a
mano desde la consola de GCP. Para eso está el control contra el servicio vivo,
que conviene correr cada tanto:

```bash
./deploy/deploy.sh --solo-verificar
```
