// Arnés de tests del JS de api/static/index.html.
//
// El frontend no tenía NINGÚN test. Es la única pieza que el visitante ve, y su
// lógica no es trivial: parsea un stream SSE que puede partir un evento entre dos
// chunks, escapa HTML de datos que vienen de una API externa, y arma tarjetas.
//
// No se usa jsdom ni un framework: se extrae el <script> del HTML, se le da un DOM
// mínimo y se lo ejecuta. Cero dependencias nuevas para el proyecto.
//
// Uso: node tests/frontend_harness.js api/static/index.html
//      Sale con código 1 si algo falla (lo levanta pytest).

const fs = require("fs");

const html = fs.readFileSync(process.argv[2], "utf8");
const script = html.match(/<script>([\s\S]*?)<\/script>/)[1];

// ─── DOM mínimo ───────────────────────────────────────────────────────────────
const escapar = (v) => String(v)
  .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
  .replace(/"/g, "&quot;");

function crearElemento() {
  return {
    className: "", _html: "", _text: "", style: {},
    classList: { contains: () => false, add() {}, remove() {} },
    set textContent(v) { this._text = String(v); this._html = escapar(v); },
    get textContent() { return this._text; },
    set innerHTML(v) { this._html = String(v); },
    get innerHTML() { return this._html; },
    appendChild() {}, scrollIntoView() {}, focus() {}, addEventListener() {},
    remove() {},
  };
}

const elementos = {};
global.document = {
  getElementById(id) { return (elementos[id] ||= crearElemento()); },
  createElement() { return crearElemento(); },
  addEventListener(tipo, fn) { this._click = fn; },
};
global.TextDecoder = require("util").TextDecoder;

const mod = new Function(
  script + "\nreturn { renderProductos, renderSugerencias, renderSources, preguntar };"
)();

// ─── Mini runner ──────────────────────────────────────────────────────────────
let fallos = 0;
function chequear(nombre, condicion, detalle) {
  if (condicion) { console.log(`  ok   ${nombre}`); }
  else { fallos++; console.log(`  FALLA ${nombre}${detalle ? "\n         " + detalle : ""}`); }
}

// ─── Renderers ────────────────────────────────────────────────────────────────
console.log("renderProductos:");
const conStock = [{ nombre: "Butaca Mendoza", precio: 95000, disponible: true,
                    imagenAbsoluta: "https://sitio/img%20a.png" }];
let out = mod.renderProductos(conStock);
chequear("incluye la imagen resuelta", out.includes("https://sitio/img%20a.png"));
chequear("formatea el precio en pesos", /95\.000/.test(out), out);
chequear("no marca sin stock si hay stock", !out.includes("Sin stock"));

out = mod.renderProductos([{ nombre: "Sofá Patagonia", precio: 245000, disponible: false,
                             imagenAbsoluta: "" }]);
chequear("marca el agotado", out.includes("Sin stock"));
chequear("sin imagen no emite <img>", !out.includes("<img"), out);

out = mod.renderProductos([{ nombre: 'Mesa <script>alert(1)</script>', precio: 1,
                             disponible: true, imagenAbsoluta: "" }]);
chequear("escapa el nombre (XSS)", !out.includes("<script>alert"), out);
chequear("lista vacía no renderiza nada", mod.renderProductos([]) === "");
chequear("undefined no renderiza nada", mod.renderProductos(undefined) === "");

console.log("renderSugerencias:");
out = mod.renderSugerencias(["¿Y a GBA?", "<b>x</b>"]);
chequear("arma un chip por sugerencia", (out.match(/class="chip"/g) || []).length === 2);
chequear("escapa la sugerencia", !out.includes("<b>x</b>"), out);
chequear("vacío no renderiza nada", mod.renderSugerencias([]) === "");

console.log("renderSources:");
out = mod.renderSources([
  { fuente: "a.txt", chunk: 0, texto: "hola", distancia: 0.1 },
  { fuente: "b.txt", chunk: 1, texto: "chau", distancia: 0.9 },
]);
chequear("muestra las dos fuentes", out.includes("a.txt") && out.includes("b.txt"));
chequear("el más cercano puntúa 100%", out.includes("100%"), out);
chequear("vacío no renderiza nada", mod.renderSources([]) === "");

// ─── El bucle del stream, que es lo más frágil ────────────────────────────────
function fetchFalso(trozos, ok = true) {
  global.fetch = async () => ({
    ok, body: {
      getReader() {
        let i = 0;
        return { read: async () =>
          i < trozos.length
            ? { done: false, value: new TextEncoder().encode(trozos[i++]) }
            : { done: true } };
      },
    },
    json: async () => ({ detail: "error del server" }),
  });
}

async function correrStream(trozos) {
  const q = document.getElementById("q");
  q.value = "¿cuánto sale el envío?";
  fetchFalso(trozos);
  await mod.preguntar();
  return elementos.chat;   // no se usa; lo que importa es que no explote
}

(async () => {
  console.log("stream SSE:");

  // Evento partido entre dos trozos: el caso que rompe un parser ingenuo.
  const partido = [
    'data: {"type":"token","text":"Hola "}\n\n' + 'data: {"type":"to',
    'ken","text":"mundo."}\n\ndata: {"type":"sources","sources":[]}\n\n',
    'data: {"type":"done"}\n\n',
  ];
  let exploto = false;
  try { await correrStream(partido); } catch (e) { exploto = true; console.log("   " + e); }
  chequear("un evento partido entre trozos no rompe el parseo", !exploto);

  // Evento de error: el backend lo emite cuando falla la generación.
  exploto = false;
  try {
    await correrStream(['data: {"type":"error","message":"Sin cuota hasta mañana."}\n\n']);
  } catch (e) { exploto = true; console.log("   " + e); }
  chequear("el evento de error se maneja sin romper", !exploto);

  console.log(fallos === 0 ? "\nTODO OK" : `\n${fallos} FALLA(S)`);
  process.exit(fallos === 0 ? 0 : 1);
})();
