# RAG Pipeline sobre documentos propios

API de **Retrieval-Augmented Generation**: responde preguntas en lenguaje natural usando
documentos propios como fuente de verdad (*grounded*), no el conocimiento general del LLM.
Si la respuesta no está en los documentos, lo dice — no inventa. Proyecto de portfolio que
integra **Data Engineering**, **AI Engineering** y **Cloud / DevOps**.

## 🚀 Demo en vivo

**Chat web:** https://rag-api-505192322875.southamerica-east1.run.app/
· **Cómo se mide:** [`/eval`](https://rag-api-505192322875.southamerica-east1.run.app/eval)
· **Swagger:** [`/docs`](https://rag-api-505192322875.southamerica-east1.run.app/docs)

El corpus cargado es el de **Hermanos Jota**, una mueblería: políticas de envíos, garantía,
pagos y devoluciones. Probá con *"¿Qué cubre la garantía?"* o *"¿Cuál es el sillón más caro
del catálogo?"*. Cada respuesta incluye las **fuentes** de las que salió (trazabilidad).

> ⚠️ **La demo corre en el tier gratis de Gemini: ~500 consultas por día.** Agotado el cupo,
> `/ask` devuelve **503** con el mensaje *"El asistente alcanzó su límite de consultas del
> día"* y se repone al día siguiente. Es el tope del plan, no una falla: el servidor no se
> rompió, llegó a su techo — por eso responde 503 y no 500.
> El **eval comparte esa misma cuota** y cada corrida con `--judge` se lleva ~70 consultas
> (el 14 % del día), así que conviene no correrlo el día que se comparte el link.
> El primer visitante después de un rato de calma puede esperar unos segundos extra: el
> servicio escala a cero y el contenedor precalienta el modelo antes de aceptar tráfico
> (ver *Límites conocidos*).

## Arquitectura

```
docs (Cloud Storage) ──▶ ingest ──▶ Chroma ──┐
                   chunk+embeddings          ├──▶ FastAPI /ask ──▶ Gemini ──▶ respuesta
API de productos ────────────────────────────┘      retrieval      (grounded)   + fuentes
        (catálogo en vivo)
```

- **Ingesta desacoplada** — lee documentos desde **Cloud Storage** (o la carpeta local de
  `DOCS_DIR`), los divide en chunks respetando líneas, genera embeddings con **ONNX
  Runtime** y los persiste en **Chroma**. El pipeline de datos corre separado del deploy.
- **Retrieval híbrido** — combina similitud semántica (embeddings) con BM25 (palabras
  exactas) vía *Reciprocal Rank Fusion*, y reordena con **MMR** para que una pregunta de
  varios temas traiga contexto de cada uno, no cinco fragmentos del dominante.
- **Dos fuentes de contexto** — los documentos resuelven *"¿qué dice la política sobre X?"*;
  el **catálogo en vivo** (API de productos, completo en el prompt) resuelve *"¿cuál es el
  más caro?"*, que el retrieval no puede contestar: trae los K más parecidos, no el máximo
  de una columna. Si la API de productos se cae, el bot sigue respondiendo políticas.
- **LLM grounded** — `POST /ask` arma el prompt con ese contexto y llama a **Gemini**.
  Responde SOLO desde las fuentes; si algo no está, lo dice. `POST /ask/stream` devuelve lo
  mismo token a token (SSE), más los productos recomendados y preguntas de seguimiento.
- **Deploy** — imagen Docker en **Cloud Run** (São Paulo), buildeada con **Cloud Build**,
  API key gestionada en **Secret Manager**.

## Stack

| Capa         | Tecnología                                              |
|--------------|---------------------------------------------------------|
| Embeddings   | ONNX Runtime — MiniLM multilingüe, local, gratis        |
| Vector store | `chromadb`                                              |
| API          | `fastapi` + `uvicorn`                                    |
| LLM          | Google Gemini (`gemini-flash-lite-latest`, tier gratis) |
| Contenedor   | Docker multi-etapa (torch solo en el build)              |
| Cloud        | GCP — Cloud Storage · Cloud Run · Cloud Build · Secret Manager |

## Evaluación

Un RAG sin medición es una demo. Este tiene un **golden set de 35 casos** y un harness
que lo corre contra el sistema real.

Por **origen de la respuesta** — de dónde tiene que salir el dato. Suman 35:

| Origen | n | Qué mide |
|---|---|---|
| Documentos | 27 | Recuperación y respuesta sobre las políticas |
| Catálogo | 5 | Agregación (`MAX`), aritmética, filtro por presupuesto, regla de sin-stock — lo que un retrieval **no puede** contestar |
| Fuera de alcance | 3 | Que el bot sepa decir que no |

Y tres etiquetas que **cruzan** las categorías de arriba, no son un grupo aparte:

| Etiqueta | n | Qué ejercita |
|---|---|---|
| Difícil | 22 | Condicional numérico, premisa falsa del usuario, vocabulario fuera del corpus, casi-negativos |
| Multi-turno | 5 | Referencia elíptica, contexto arrastrado y un caso con el **historial falsificado** por el cliente |
| Síntesis | 2 | Exige que lleguen TODAS las fuentes, no una |

Cinco métricas, cada una tapando el punto ciego de la anterior:

- **`retrieval_hit_rate`** — ¿vino el documento correcto? Los casos negativos salen `n/a`,
  no `MISS`: el retrieval siempre devuelve K chunks, así que nunca podrían acertar y
  contarlos hundía el promedio con un fracaso imposible de evitar.
- **`seccion_hit_rate`** — ¿vino la **sección** correcta? El hit de archivo esconde el caso
  de traer el documento bueno y el fragmento equivocado, que responde mal igual.
- **`dato_hit_rate`** — ¿vino el **hecho** que la pregunta pide? Las dos métricas de arriba
  dieron **1.0 sobre un retrieval que había fallado**: los archivos y las secciones
  esperadas llegaron, y el dato no estaba en ninguno de los 5 chunks. El LLM respondió que
  las fuentes no lo detallaban —era la verdad— y el juez lo reprobó. Medir el archivo no es
  medir la información.
- **similitud coseno** — señal barata contra la respuesta esperada.
- **LLM-as-judge** — el desempate. El coseno aprueba *"la garantía es de 1 año"* contra
  *"la garantía es de 5 años"*, porque mide parecido de texto y no si es cierto.

Y una métrica sobre el **instrumento**, no sobre el sistema: **`volatilidad`** cuenta cuántos
casos cambian de veredicto entre dos pasadas idénticas. El rango del promedio no alcanza —
dos flips en direcciones opuestas se cancelan y el promedio queda clavado mientras el
benchmark tiembla. Medido acá: rango del juez 0.05, que se lee sólido, con 3 de 30 casos
flipeando — cifra tomada **cuando el set tenía 30 casos**, antes de sumar los 5 duros; no
se volvió a medir la volatilidad sobre los 35.

```bash
python eval/run_eval.py --solo-retrieval        # sin LLM: CERO cuota, segundos
python eval/run_eval.py --calibrar-umbral       # CERO cuota
python eval/run_eval.py --judge --repeticiones 2
python eval/run_eval.py --solo-retrieval --reporte   # + publica el snapshot de /eval
```

Todo esto vive en el repo, y ahí estaba el problema: **desde el link no se veía nada**.
Un revisor externo que miró solo la superficie pública concluyó *"no hay evaluación"* —
una conclusión falsa y, con lo que se veía, la correcta. La página [`/eval`](https://rag-api-505192322875.southamerica-east1.run.app/eval)
publica estas métricas, incluida la parte incómoda (la saturación del benchmark y la
volatilidad del juez). Los números **no están escritos en el HTML**: `--reporte` deja un
JSON que la página lee, y un test falla si ese snapshot deja de corresponder al golden
set vigente. Un número copiado a mano no tiene forma de enterarse de que envejeció.
El flag **mergea**: regenerar el retrieval (gratis) no borra lo último que midió el juez
(~70 consultas de la cuota diaria).

**El retrieval se evalúa gratis.** Embeddings y Chroma corren locales; solo la generación
le pega a la API. Eso permite iterar chunking, umbral, MMR o hybrid sin límite — y fue con
`--solo-retrieval`, con la cuota diaria agotada, como se encontró que **MMR descartaba el
mejor candidato del hybrid search**: el chunk salía 1.º en BM25 y 1.º en la fusión RRF, y el
reranker lo tiraba porque reordenaba por coseno crudo, ignorando la fusión.

El mismo camino destapó un fallo más sutil: una sección se partía en 60 + 22 palabras y esa
cola de 22 quedaba como **chunk huérfano**. Era un matiz del bloque anterior —suelto perdía
la señal que lo hacía encontrable— y rankeaba 9.º con una ventana de 5: el dato estaba
ingestado y era irrecuperable igual. Lo interesante es lo que la medición evitó. Un barrido
de `MMR_LAMBDA` decía que bajarlo arreglaba el caso; después de recomponer el chunk, bajarlo
lo **empeora**. Calibrar el reranker habría movido una constante global para tapar un defecto
de chunking: el síntoma se iba, la causa quedaba, y el resto del sistema empeoraba. El fix
fue `CHUNK_MIN_WORDS`, y `MMR_LAMBDA` quedó donde estaba.

## Seguridad y operación

- **IP real detrás del proxy** — Cloud Run no expone la IP del visitante al contenedor. Se
  lee de `X-Forwarded-For` tomando la **última** entrada: la cabecera la puede empezar el
  cliente y la infraestructura agrega al final, así que confiar en la primera dejaría rotar
  IPs falsas. Sin esto, el "límite por IP" era un límite global.
- **Rate limiting** por IP con purga automática, y bucket propio con techo para el cliente de
  servicio (exento ≠ ilimitado: un token filtrado sin tope vacía la cuota).
- **Topes de payload** por Pydantic (422 en el borde). En un RAG un texto sin límite no es un
  string largo: es cuota quemada, porque todo lo que entra viaja al prompt.
- **Los errores no filtran las tripas** — el texto de la excepción se loguea del lado del
  servidor y afuera va un mensaje genérico. Quedarse sin cuota devuelve **503**, no 500: el
  servidor no se rompió, llegó a su tope.
- **Historial no confiable** — el cliente manda la conversación previa, así que entra como
  transcripción rotulada y no como turnos `role: model`. Mínimo privilegio: el cliente no
  puede escribir las líneas del asistente.
- **Saneado del catálogo** — es la única fuente del prompt que no controlamos.
- **Costo acotado por política, no por buena memoria** — cada `deploy --source` deja una
  imagen de 0,88 GB en Artifact Registry y nadie las borra: llegaron a acumularse 15
  (12,86 GB) con una sola en uso. Hay una cleanup policy que retiene 1 versión, y la regla
  `Keep` no está por el rollback sino para que el propio `delete-old` (>30 d) no borre la
  imagen en producción de un servicio que hace un mes que no se redeploya. Un presupuesto
  de GCP **avisa pero no frena**: el tope de daño real es `maxScale=1`.

## Setup local

```bash
python -m venv .venv && .venv\Scripts\activate     # Windows PowerShell
pip install -e .
cp .env.example .env                                # completar GEMINI_API_KEY
python scripts/run_ingest.py                        # ingesta (docs-hermanos-jota/ local)
uvicorn api.main:app --reload                       # http://127.0.0.1:8000
pytest -q                                           # suite de tests
```

Origen flexible: por defecto lee la carpeta de `DOCS_DIR`; con `GCS_BUCKET` seteada, lee de
Cloud Storage — mismo código, sin cambios. `DOCS_DIR` y `COLLECTION_NAME` se mueven en
pareja: apuntarlos a dominios distintos ingesta un corpus adentro de la colección de otro.

## Estructura

```
rag/       config · ingest · retrieval · generation · catalog   (núcleo importable)
api/       main.py — FastAPI: POST /ask, /ask/stream, GET /health, /eval
api/static index.html (chat) · eval.html (métricas) · eval.json (snapshot medido)
scripts/   run_ingest · query · ask                    (entry points de CLI)
eval/      golden set · métricas · LLM-as-judge · catálogo congelado · reporte
tests/     329 tests (pytest) — incluye integración HTTP y el JS de las dos páginas
```

Los tests del frontend corren el `<script>` de `index.html` con un DOM mínimo desde node,
sin jsdom ni framework; se saltean solos si node no está instalado.

## Límites conocidos

Un número sin sus límites es marketing. Estos están medidos, no supuestos:

- **El eval no es un instrumento de precisión, pero se lo puede calibrar.** Dos corridas
  idénticas, con el mismo código y el RAG en `temperature=0`, difirieron en **12 de 30
  casos**. La inferencia de un LLM en servidores compartidos no es determinista: batching
  dinámico y punto flotante no asociativo en GPU.
  Fijarle al **juez** su propia `temperature=0` bajó esa cifra a **3 de 30** — medido, no
  supuesto. Y los 3 que quedaron no eran ruido: iban los tres en la misma dirección y por el
  mismo motivo, lo que delató un **defecto de la consigna**, no del sampling. La regla decía
  penalizar lo "no verificable" y el juez nunca ve los documentos fuente: se le pedía un
  juicio imposible con sus propios inputs. Reescribirla en términos de lo que sí puede ver
  (el agregado no penaliza salvo que contradiga) llevó la cifra a **0 de 30**: 12 → 3 → 0,
  cada paso medido.
  Conclusión práctica: una diferencia menor que el rango observado es ruido, y por eso el
  harness reporta `volatilidad` además del rango — el promedio no se mueve cuando dos casos
  flipean en direcciones opuestas.
  **Y el harness también se rompía por su cuenta, en silencio.** Tres corridas seguidas se
  cortaron a mitad —casos 25, 14 y 8— por fallos de red transitorios que
  `_es_transitorio()` clasificaba como permanentes. El daño no se veía como un error: se
  veía como una corrida corta, y una corrida corta reporta métricas sobre una muestra
  parcial **con el mismo formato que una completa** (una informó `juez_puntaje: 1.0` sobre
  13 de 35 casos). El primer parche —sumar `"getaddrinfo"` y compañía a la lista de
  substrings— duró exactamente una corrida: la siguiente murió con
  `[WinError 10054] Se ha forzado la interrupción de una conexión existente`, **traducido
  al idioma del sistema**, contra una lista que buscaba `"connection"`. El arreglo real fue
  cambiar de criterio: los fallos de red se detectan por **tipo** (`OSError`, `TimeoutError`,
  recorriendo `__cause__`/`__context__` porque el SDK envuelve) y el texto queda solo para
  lo que el proveedor manda como texto (429, 503). El tipo no se traduce.
  **Y se rompía una vez más, con el mismo error de categoría y el signo cambiado.** El
  juez devolvió un JSON cortado en un caso, y el parseo lo anotaba como `INCORRECTA` con
  puntaje 0.0: un fallo del INSTRUMENTO entrando al promedio como una respuesta mal del
  RAG. La corrida informó `juez_correctas: 33/35`, y uno de esos dos "fallos" era el
  propio juez sin contestar. Publicar ese número en `/eval` habría sido afirmar sobre el
  sistema algo que nadie midió — en la página cuyo punto entero es no hacer eso.
  El arreglo reusa la forma que ya existía en el proyecto: igual que `dato_hit` devuelve
  `None` cuando el caso no aplica, un veredicto ilegible sale `ILEGIBLE` con puntaje
  `None` y queda FUERA del denominador. Con un reintento antes de darlo por perdido, y
  con el hueco **publicado** (`no_evaluados`) en vez de escondido: contar los fallos del
  juez como reprobados castiga al sistema por algo ajeno, pero ocultarlos deja un
  promedio impecable sostenido por menos casos de los que declara. Las dos formas mienten;
  la única honesta es contarlos aparte y mostrarlos.
- **El golden set está saturado, y eso es una limitación, no un logro.** La última corrida
  dio 30/30 en el juez. Pero de los 5 casos que subieron, **solo uno fue una mejora del
  sistema** (el multi-hop, verificado aparte con `--solo-retrieval`, sin depender del juez);
  los otros 4 puntuaban PARCIAL por agregar información correcta y con la regla nueva son
  CORRECTA **por definición**. No mejoró el RAG: cambió el criterio, y mezclar las dos cosas
  fabrica un número que no significa nada.
  Peor todavía para la medición: con todos los casos en CORRECTA **no queda nada que pueda
  flipear**, así que el `0/30` de volatilidad no distingue "el juez es estable" de "no hay
  margen para moverse". Un benchmark que se aprueba entero dejó de informar. El próximo paso
  útil no es subir una métrica: es escribir casos que hoy fallen.
  **Se escribieron, y uno falla.** Con los 5 casos duros agregados, el golden set pasó a 35
  y la última corrida da **34/35** (`juez_puntaje_promedio` 0.986, `answer_similarity` 0.835).
  El que no pasa es este:

  > *"Encargué un mueble a medida y vivo en Córdoba. ¿Cuánto adelanto, cuánto tarda y me lo
  > entregan armado?"* → **PARCIAL**: *"omite responder si el mueble se entrega armado"*.

  Lo interesante es **de quién es la culpa**, y las métricas lo dicen sin ambigüedad:
  `retrieval_hit_rate` 1.0, `seccion_hit_rate` 1.0 y `dato_hit_rate` 1.0 en esa corrida
  significan que **la información llegó al contexto**. No fue un fallo de recuperación: el
  LLM contestó dos de las tres sub-preguntas y se comió la tercera. Era el **prompt**.
  Poder atribuir la falla a la generación y no al retrieval —sin discutirlo, leyendo tres
  números— es el argumento entero a favor de tener métricas a distinto grano.
  **Arreglado**: la instrucción del sistema pedía respuestas *"claras y concisas"* y nada
  más, y ante una pregunta de tres partes ser conciso se resuelve callando las que sobran.
  Se agregó una regla de COBERTURA que obliga a repasar la pregunta antes de cerrar y a
  decir explícitamente si de alguna parte no hay dato. El caso pasó a CORRECTA (`sim` 0.77
  → 0.86) y la corrida completa volvió a **35/35**.
- **El eval vuelve a estar saturado, y esta vez se sabe por qué.** Arreglar el prompt
  devolvió el golden set a 35/35: el margen que habían abierto los 5 casos duros se cerró
  en cuanto el defecto que exponían quedó resuelto. Es el ciclo sano —el benchmark señaló,
  se arregló, el benchmark dejó de señalar— pero deja al instrumento otra vez sin capacidad
  de informar, y por las mismas razones de siempre.
  Y hay una medición del instrumento que conviene no tapar: **tres corridas idénticas tras
  el arreglo dieron `juez_puntaje` 0.971, 1.0 y 1.0** — un caso flipeando en una de tres. El
  caso multi-parte salió CORRECTA en las tres, así que el arreglo es sólido y lo que se
  mueve es otra cosa. Pero el 0.971 llegó primero, y por poco no manda a revisar una regla
  que funcionaba: **una sola corrida no distingue una regresión chica del ruido**.
- **El umbral de relevancia no evita alucinaciones.** Calibrado contra el golden set, los
  grupos **se solapan**: una pregunta fuera de alcance puntúa 0.568, más alto que 14 de las
  22 legítimas. No existe umbral que los separe. Lo que evita las invenciones es el
  *grounding* del prompt; el umbral es un ahorro de cuota.
- **El rate limit es exacto solo porque el servicio corre en UNA instancia.** El contador
  vive en memoria, así que con `maxScale=3` el límite efectivo por IP era hasta 3× el
  configurado: cada instancia llevaba su propia cuenta. Se resolvió fijando `maxScale=1`
  en Cloud Run, no agregando un contador distribuido — el contador simple no estaba mal,
  estaba mal el supuesto de que corría solo. Hay backend Firestore opt-in
  (`RATE_LIMIT_BACKEND=firestore`) para cuando una instancia deje de alcanzar.
  **La contrapartida es que la correctitud ahora depende de una config de infraestructura
  que no vive en el repo**: subir `maxScale` sin cambiar el backend rompe el límite en
  silencio, y ningún test lo ve.
- **El corpus es chico y limpio** (5 documentos, sin contradicciones). Sobre eso el sistema
  da ~100% y el benchmark deja de informar: lo que falta no son más preguntas, es un corpus
  más sucio.
- **El cold start era un problema de arranque, no de inferencia — y se midió antes de
  tocar nada.** El desglose en caliente daba **10,97 s** para dejar el encoder listo:
  1,49 s de `import torch`, 3,84 s de `import sentence_transformers` y 5,56 s de cargar el
  modelo, contra **0,08 s** del encode en sí. El modelo nunca fue lento: era lento de
  ARRANCAR. Migrar el runtime a **ONNX Runtime** (mismo modelo, mismos pesos, fp32) lo dejó
  en **1,50 s** — 7,3× — y el encode caliente en 0,007 s.
  Lo que hizo segura la migración no fue el eval, fue un **test de paridad numérica**
  (`tests/test_embeddings_onnx.py`): compara vector contra vector el encoder nuevo con
  `sentence-transformers` sobre el corpus real y exige coseno ≥ 0,9999. Hacía falta porque
  este cambio es SILENCIOSO — un encoder que devuelve vectores parecidos-pero-no-iguales no
  rompe nada, solo cambia qué chunk queda primero. El golden set no servía de gate: está
  saturado en 1.0, así que no puede detectar una regresión chica.
  Cerrada la migración, el eval completo **con juez** confirmó que tampoco se movió nada de
  punta a punta: `retrieval_hit_rate`, `seccion_hit_rate` y `dato_hit_rate` los tres en 1.0.
  El gate fue el test de paridad; el eval es la confirmación, no al revés — y la distinción
  importa porque el eval solo puede decir "no vi nada", que no es lo mismo que "no pasó nada".
  **Medido después en Cloud Run**, con un A/B de dos revisiones sin tráfico arrancando en
  frío en la misma región: **33,24 s → 15,70 s**. El tiempo en caliente no se movió, y tenía
  que ser así — el cache de respuestas corta antes de llegar al encoder.
  La imagen bajó de **898,7 MB a 583,5 MB** (−35%), no a los ~460 MB estimados: el ONNX
  comprime mucho peor que los pesos de HuggingFace (11% contra 55%, mismos pesos y mismo
  fp32), así que la capa del modelo pesa 417,8 MB en vez de los 210 MB que ocupaba antes. Lo
  que sí desapareció entero es torch.
- **El cold start que quedaba era I/O, y el keepalive mantenía viva una instancia VACÍA.**
  Perfilar los 15,7 s restantes exigió instrumentar el arranque, porque desde afuera no se
  puede atribuir: las piezas suman ~1,9 s en local y tardaban ~9,9 s en Cloud Run. Los logs
  por etapa lo cerraron:

  ```
  warmup: modelo ONNX listo      (11274 ms)   ← el 90%
  warmup: coleccion Chroma listo   (651 ms)
  warmup: catalogo listo           (446 ms)
  warmup: cliente Gemini listo     (152 ms)
  warmup: indice BM25 listo          (1 ms)
  ```

  El mismo modelo carga en **1.511 ms en local y 11.274 ms en Cloud Run** (7,5×). **No es
  CPU: es I/O** — leer 465 MB desde el filesystem del contenedor en frío, donde la capa hay
  que traerla y descomprimirla. Todo lo demás junto: 1,25 s.
  El agravante era el keepalive. Cloud Scheduler pega a `/health` cada 10 minutos para que
  la instancia no escale a cero, y lo lograba: la instancia quedaba viva **y vacía**, porque
  `/health` responde en **3 ms** sin tocar ninguna de esas piezas —todas están detrás de
  `lru_cache`—. Se pagaba por mantener despierto a alguien que seguía durmiendo, y cada
  reciclado de contenedor hacía que el siguiente visitante real pagara los 10,7 s completos.
  Precalentar en el arranque (`api/main.py::precalentar`) dejó el primer `POST /ask` en
  **~1,0 s**. El costo honesto: quien llegue justo durante el arranque espera ~18 s en vez
  de ~15,7 s. Conviene igual porque con el keepalive ese caso casi no ocurre, mientras que
  el otro ocurría en cada reciclado. Y el warmup **no puede tumbar el arranque**: cada etapa
  va en su propio `try` y un fallo vuelve al comportamiento perezoso — uno que propaga la
  excepción cambia una degradación de latencia por una caída total.
- **Cuantizar el modelo a int8 se evaluó y se DESCARTÓ, con números.** Con el modelo pesando
  el 90 % del arranque, achicarlo 4× era la mejora obvia. Se midió antes de creerle:

  | Variante | Tamaño | Coseno vs fp32 | top-1 igual | top-5 mismo conjunto |
  |---|---|---|---|---|
  | int8 plano | 112,7 MB | 0,98471 | 28/35 | 20/35 |
  | per-channel | 112,9 MB | 0,99379 | 31/35 | 23/35 |
  | uint8 + per-channel | 112,9 MB | 0,99383 | **33/35** | **25/35** |

  El gate tuvo que cambiar, y ese es el punto transferible: el test de paridad que protegió
  la migración a ONNX (coseno ≥ 0,9999) **no aplica acá**, porque int8 cambia los vectores a
  propósito. La pregunta correcta deja de ser *"¿son los mismos números?"* y pasa a ser
  *"¿sale el mismo ranking?"*. Ni la mejor variante lo logra: le cambia el conjunto
  recuperado a **10 de 35** preguntas.
  Lo más instructivo fue el eval. Ingestando con int8 en una colección aparte:
  `retrieval_hit_rate` **1.0** y `seccion_hit_rate` **1.0** —las dos habrían aprobado el
  cambio— y **`dato_hit_rate` cayó a 0.941**: un hecho dejó de llegar al contexto. Es
  exactamente el fallo que motivó crear esa métrica, atrapado por segunda vez por la única
  métrica capaz de verlo.
  Y del otro lado de la balanza: el beneficio real era **USD 0,008 por mes** —la imagen
  entraba en el free tier— más un arranque de contenedor más corto que **el precalentado ya
  había sacado del camino del usuario**. Cambiar una regresión medida por ocho milésimas de
  dólar es optimizar la métrica equivocada. Queda descartado, no pendiente.

## Qué demuestra

- **Data Engineering** — pipeline reproducible de ingesta, chunking consciente de la
  estructura del documento, embeddings y almacenamiento vectorial, con origen en Cloud
  Storage y la ingesta desacoplada del deploy.
- **AI Engineering** — retrieval híbrido (semántico + BM25 vía RRF) con reranking MMR,
  *grounding* con un LLM en producción, contextualización de la consulta en multi-turno, y
  **evaluación con golden set y LLM-as-judge** — incluyendo saber qué mide cada métrica y
  qué no.
- **Cloud / DevOps** — containerización, deploy en servicio administrado, secretos
  gestionados, rate limiting, observabilidad y degradación honesta ante falta de capacidad.

Lo que más se trabajó no fue hacerlo andar, sino **saber por qué anda y dónde no**. La
sección de *Límites conocidos* está medida: tres mecanismos que se veían bien en el código
—el hybrid search, el umbral de relevancia y la redundancia del corpus— resultaron no hacer
lo que parecía, y se descubrió midiendo, no leyendo.
