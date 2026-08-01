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

```bash
gcloud run deploy rag-api \
  --source . \
  --region=southamerica-east1
```

Buildea con Cloud Build usando el `Dockerfile` y publica la revisión nueva.

⚠️ **`--source` respeta `.gcloudignore`, NO `.gitignore`.** El `.gcloudignore` de
este repo deja subir `chroma_db/` a propósito: el `COPY chroma_db/` del Dockerfile
la necesita. Si se borra ese archivo, gcloud cae al `.gitignore` —que sí ignora
`chroma_db/`— y el build falla en la nube.

## 2. Variables de entorno

```bash
# AGREGA o actualiza, preservando el resto
gcloud run services update rag-api \
  --region=southamerica-east1 \
  --update-env-vars RAG_API_KEY=<token>
```

🚨 **Nunca uses `--set-env-vars` sobre este servicio.** Esa flag REEMPLAZA todas
las variables: borraría `COLLECTION_NAME`, `CATALOG_API_URL` y —lo peor— la
referencia de `GEMINI_API_KEY` a Secret Manager, dejando el servicio sin LLM.

Variables actuales:

| Variable | Origen |
|---|---|
| `GEMINI_API_KEY` | Secret Manager (`gemini-api-key`) |
| `COLLECTION_NAME` | `hermanos-jota` |
| `CATALOG_API_URL` | backend de la mueblería, `/api/productos` |
| `CATALOG_IMAGE_BASE` | sitio público de la tienda (Netlify) |
| `RAG_API_KEY` | token de servicio (ver `CLAUDE.md`) |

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

## Pendiente / no hecho

- **Nada de esto está versionado como infraestructura.** Los jobs de Scheduler y
  la config del servicio viven solo en GCP: si se recrea el proyecto, se rehacen a
  mano con este documento. Un Terraform sería la mejora real.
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

Este invariante NO está cubierto por ningún test: vive en la configuración de
Cloud Run, no en el repo.
