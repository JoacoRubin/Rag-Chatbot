// Arnés de tests del JS de api/static/eval.html.
//
// Mismo enfoque que `frontend_harness.js`: se extrae el <script> del HTML, se le
// da un DOM mínimo y se lo ejecuta. Sin jsdom ni framework.
//
// Qué se vigila acá y no en Python. Esta página PUBLICA NÚMEROS, y su JS es el
// último tramo entre el snapshot medido y lo que un lector va a creer. Los modos
// de fallar son todos silenciosos: una tasa sin su denominador se lee como si
// midiera sobre los 35 casos; una corrida parcial dibujada como una completa
// afirma algo que nadie midió; un bloque faltante renderizado como 0 inventa un
// fracaso. Ninguno rompe la página — todos mienten con cara de estar bien.
//
// Uso: node tests/eval_page_harness.js api/static/eval.html

const fs = require("fs");

const html = fs.readFileSync(process.argv[2], "utf8");
const script = html.match(/<script>([\s\S]*?)<\/script>/)[1];

// ─── DOM mínimo ───────────────────────────────────────────────────────────────
const escapar = (v) => String(v)
  .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
  .replace(/"/g, "&quot;");

function crearElemento() {
  return {
    _html: "", _text: "",
    set textContent(v) { this._text = String(v); this._html = escapar(v); },
    get textContent() { return this._text; },
    set innerHTML(v) { this._html = String(v); },
    get innerHTML() { return this._html; },
  };
}

const elementos = {};
global.document = {
  getElementById(id) { return (elementos[id] ||= crearElemento()); },
  createElement() { return crearElemento(); },
};
// La página llama a `cargar()` al final. Sin un fetch definido explotaría con un
// ReferenceError antes de exportar nada; con este, se ejercita de paso la rama de
// error, que es la que dibuja el aviso cuando el snapshot no está.
global.fetch = async () => { throw new Error("sin red en el arnés"); };

const mod = new Function(
  script + "\nreturn { tarjetas, composicion, generacion, metaDe, fecha, pintar };"
)();

// ─── Mini runner ──────────────────────────────────────────────────────────────
let fallos = 0;
function chequear(nombre, condicion, detalle) {
  if (condicion) { console.log(`  ok   ${nombre}`); }
  else { fallos++; console.log(`  FALLA ${nombre}${detalle ? "\n         " + detalle : ""}`); }
}

const SNAPSHOT = {
  golden_set: {
    n: 35,
    por_origen: { documentos: 27, catalogo: 5, ninguno: 3 },
    etiquetas: { dificil: 22, multiturno: 5, sintesis: 2 },
    declaran: { seccion: 24, dato: 17 },
  },
  retrieval: {
    fecha: "2026-08-03T01:10:57Z",
    comando: "python eval/run_eval.py --solo-retrieval",
    casos_evaluados: 35, casos_totales: 35,
    retrieval_hit_rate: { valor: 1.0, n: 27 },
    seccion_hit_rate: { valor: 1.0, n: 24 },
    dato_hit_rate: { valor: 0.941, n: 17 },
  },
};

// ─── Las tarjetas ─────────────────────────────────────────────────────────────
console.log("tarjetas:");
let out = mod.tarjetas(SNAPSHOT);
chequear("dibuja una tarjeta por tasa", (out.match(/tile-valor/g) || []).length === 3, out);
chequear("cada tasa muestra su denominador",
  out.includes("27 casos") && out.includes("24 casos") && out.includes("17 casos"), out);
chequear("no redondea 0.941 a 0.94", out.includes("0.941"), out);
chequear("un 1.0 se muestra con los decimales, no como '1'", out.includes("1.000"), out);
chequear("sin snapshot avisa en vez de dibujar tarjetas vacías",
  mod.tarjetas({}).includes("Todavía no hay"), mod.tarjetas({}));

// ─── La procedencia del número ────────────────────────────────────────────────
console.log("metaDe:");
out = mod.metaDe(SNAPSHOT.retrieval);
chequear("dice la fecha", out.includes("2026-08-03"), out);
chequear("dice el comando que lo produjo", out.includes("--solo-retrieval"), out);
chequear("no muestra la hora (falsa precisión)", !out.includes("01:10"), out);
chequear("una corrida completa no lleva aviso", !out.includes("aviso"), out);

// El fallo que ya pasó en este proyecto: una corrida cortada por cuota reportó
// métricas perfectas sobre 13 de 35 casos, con el mismo formato que una completa.
out = mod.metaDe({ ...SNAPSHOT.retrieval, casos_evaluados: 13 });
chequear("una corrida PARCIAL se avisa", out.includes("aviso") && out.includes("parcial"), out);
chequear("la parcial dice sobre cuántos casos se calculó", out.includes("13 de 35"), out);

// ─── La composición del set ───────────────────────────────────────────────────
console.log("composicion:");
out = mod.composicion(SNAPSHOT);
chequear("separa origen de etiquetas en dos tablas",
  (out.match(/<table/g) || []).length === 2, out);
chequear("avisa que las etiquetas NO suman el total", out.includes("no suman 35"), out);
chequear("muestra los tres orígenes",
  out.includes("documentos") && out.includes("catalogo") && out.includes("ninguno"), out);
chequear("sin snapshot no explota", typeof mod.composicion({}) === "string");

// ─── El bloque de generación ──────────────────────────────────────────────────
console.log("generacion:");
out = mod.generacion({});
chequear("sin medición explica por qué falta, no dibuja un cero",
  !out.includes("tile-valor") && out.includes("cuota"), out);

out = mod.generacion({
  generacion: {
    fecha: "2026-08-02T00:00:00Z", comando: "python eval/run_eval.py --judge",
    casos_evaluados: 35, casos_totales: 35,
    answer_similarity_promedio: 0.86,
    juez: { correctas: 35, n: 35, puntaje_promedio: 1.0 },
    volatilidad: { inestables: 0, n_casos: 35, n_pasadas: 2 },
  },
});
chequear("muestra el veredicto con su denominador", out.includes("35/35"), out);
chequear("muestra la similitud", out.includes("0.86"), out);
chequear("muestra la volatilidad con las pasadas que la midieron",
  out.includes("0/35") && out.includes("2 pasadas"), out);

chequear("sin huecos no menciona casos sin evaluar", !out.includes("sin evaluar"), out);

// Un caso que el juez no llegó a dictaminar sale del promedio — pero tiene que
// SALIR A LA VISTA. Si el hueco se esconde, el denominador encoge en silencio y
// queda un promedio impecable sostenido por menos casos de los que dice. Es la
// forma optimista del mismo error que se acaba de arreglar.
out = mod.generacion({
  generacion: {
    fecha: "2026-08-03T00:00:00Z", comando: "python eval/run_eval.py --judge",
    casos_evaluados: 35, casos_totales: 35,
    answer_similarity_promedio: 0.827,
    juez: { correctas: 33, n: 34, puntaje_promedio: 0.985, no_evaluados: 1 },
  },
});
chequear("el denominador del juez son los casos DICTAMINADOS", out.includes("33/34"), out);
chequear("el hueco de medición se muestra", out.includes("sin evaluar"), out);
chequear("y se aclara que no es un fallo del RAG",
  out.toLowerCase().includes("no cuenta"), out);

// Sin juez pero con generación: el coseno sale gratis de la misma corrida, el juez
// no. Un bloque a medias tiene que mostrar lo que hay sin fingir lo que falta.
out = mod.generacion({
  generacion: { fecha: "2026-08-02T00:00:00Z", comando: "x", casos_evaluados: 35,
                casos_totales: 35, answer_similarity_promedio: 0.86 },
});
chequear("sin juez muestra el coseno y no inventa un veredicto",
  out.includes("0.86") && !out.includes("CORRECTAS"), out);

// ─── Datos que no controlamos ─────────────────────────────────────────────────
console.log("escapado:");
out = mod.metaDe({ ...SNAPSHOT.retrieval, comando: "<script>alert(1)</script>" });
chequear("el comando publicado se escapa", !out.includes("<script>alert"), out);

console.log(fallos === 0 ? "\nTODO OK" : `\n${fallos} FALLA(S)`);
process.exit(fallos === 0 ? 0 : 1);
