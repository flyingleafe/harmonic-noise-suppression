// Print the default views. Playback and interactive controls require the HTML deck.
import { fileURLToPath } from "node:url";

const [endpoint, variant = "slides"] = process.argv.slice(2);
if (!["slides", "handout"].includes(variant)) throw new Error("Expected slides or handout");
if (!endpoint) throw new Error("Pass the HTTP endpoint of an existing private Brave/Chromium CDP browser.");
const origin = new URL(endpoint);
if (!['127.0.0.1', 'localhost', '[::1]'].includes(origin.hostname)) {
  throw new Error("Only a loopback CDP endpoint is accepted.");
}
const deck = variant === "handout" ? new URL("./handout.html", import.meta.url) : new URL("http://127.0.0.1:8779/slides.html");
const result = new URL(`./${variant}.pdf`, import.meta.url);
const cdp = async path => {
  const response = await fetch(new URL(path, origin), { method: path.startsWith('/json/new') ? 'PUT' : 'GET' });
  if (!response.ok) throw new Error(`${path}: ${response.status}`);
  return response;
};

const target = await (await cdp("/json/new?about:blank")).json();
const socket = new WebSocket(target.webSocketDebuggerUrl);
const pending = new Map();
const errors = [];
let seq = 0;
socket.addEventListener("message", ({ data }) => {
  const msg = JSON.parse(data);
  if (msg.id) {
    const match = pending.get(msg.id);
    if (!match) return;
    pending.delete(msg.id);
    if (msg.error) match.reject(new Error(JSON.stringify(msg.error)));
    else match.resolve(msg.result);
  } else if (msg.method === "Runtime.exceptionThrown") {
    errors.push(msg.params.exceptionDetails.text + ": " + msg.params.exceptionDetails.exception?.description);
  }
});
const send = (method, params = {}) => new Promise((resolve, reject) => {
  const id = ++seq;
  pending.set(id, { resolve, reject });
  socket.send(JSON.stringify({ id, method, params }));
});
const value = async (expression) => {
  const response = await send("Runtime.evaluate", { expression, returnByValue: true, awaitPromise: true });
  if (response.exceptionDetails) throw new Error(response.exceptionDetails.exception?.description ?? response.exceptionDetails.text);
  return response.result.value;
};
const waitFor = async (expression) => {
  for (let i = 0; i < 100; i++) {
    if (await value(expression)) return;
    await Bun.sleep(100);
  }
  throw new Error(`Timed out waiting for ${expression}`);
};

try {
  await new Promise((resolve, reject) => {
    socket.addEventListener("open", resolve, { once: true });
    socket.addEventListener("error", reject, { once: true });
  });
  await Promise.all([send("Runtime.enable"), send("Page.enable")]);
  await send("Emulation.setDeviceMetricsOverride", {width: 1440, height: 810, deviceScaleFactor: 1, mobile: false});
  await send("Page.navigate", {url: deck.href});
  await waitFor(`globalThis.Reveal?.isReady() && document.readyState === "complete" && document.fonts.status === "loaded"`);
  const expected = await value("Reveal.getTotalSlides()");
  if (!expected) throw new Error("No slides");
  deck.search = "print-pdf";
  await send("Page.navigate", {url: deck.href});
  await waitFor(`document.querySelectorAll('.pdf-page').length === ${expected} && document.fonts.status === 'loaded'`);
  await waitFor(`document.querySelector('#survey .sv-readout strong') &&
    [...document.querySelectorAll('.comparison-gallery')].every(g => {
      const images = [...g.querySelectorAll('.cg-panel img')];
      return images.length === 2 && images.every(i => i.complete && i.naturalWidth > 0);
    })`);
  await value(`Promise.all([...document.querySelectorAll('.pdf-page img')].map(i => i.decode())).then(() => true)`);
  const {data} = await send("Page.printToPDF", { landscape: true, printBackground: true, preferCSSPageSize: true, displayHeaderFooter: false });
  if (errors.length) throw new Error(errors.join("\n"));
  await Bun.write(result, Buffer.from(data, "base64"));
  const info = Bun.spawnSync(["pdfinfo", fileURLToPath(result)]);
  const pages = /^Pages:\s*(\d+)/m.exec(info.stdout.toString());
  if (info.exitCode || Number(pages?.[1]) !== expected) throw new Error(`Expected ${expected} pages; got ${pages?.[1]}.`);
  console.log(`Printed ${expected} slides to ${fileURLToPath(result)}`);
} finally {
  socket.close();
  await cdp(`/json/close/${target.id}`);
}
