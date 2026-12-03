// Harmonic-noise dataset browser: browser side.
// Served by docs/explainers/harmonic-noise-datasets/server.py at /app.js; the Quarto page's
// OJS boot cell imports this module and mounts the node returned by mountBrowser().
// Every decode, resample, spectrogram and WAV is made by the backend on request; this module
// only lists what the backend reports and asks for one sample at a time.

import { buildSpectrumInspector, discardSpectra, updateSpectrumAxes } from "./fft-inspector.js";

const LAUNCH_CMD =
  "systemd-run --user --scope --quiet --collect -p MemoryMax=1500M -p MemorySwapMax=0 -- " +
  ".venv/bin/python docs/explainers/harmonic-noise-datasets/server.py --port 8767";
const MAX_IN_FLIGHT = 2;
const MAX_DUR_S = 30;

// ---------------------------------------------------------------- helpers

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v === undefined || v === null || v === false) continue;
    if (k === "class") node.className = v;
    else if (k === "text") node.textContent = v;
    else if (k.startsWith("on") && typeof v === "function") node.addEventListener(k.slice(2), v);
    else if (k in node && typeof v !== "string") node[k] = v;
    else node.setAttribute(k, v === true ? "" : String(v));
  }
  for (const c of children.flat(Infinity)) {
    if (c === undefined || c === null || c === false) continue;
    node.append(c instanceof Node ? c : document.createTextNode(String(c)));
  }
  return node;
}

// Plain text with `code spans` turned into <code> elements; nothing else is interpreted.
function rich(text) {
  const out = [];
  String(text ?? "")
    .split(/(`[^`]*`)/)
    .forEach((part) => {
      if (part.length > 1 && part.startsWith("`") && part.endsWith("`")) out.push(el("code", { text: part.slice(1, -1) }));
      else if (part) out.push(document.createTextNode(part));
    });
  return out;
}

function fmtBytes(n) {
  if (typeof n !== "number") return "–";
  const units = ["B", "KiB", "MiB", "GiB", "TiB"];
  let i = 0;
  while (n >= 1024 && i < units.length - 1) {
    n /= 1024;
    i += 1;
  }
  return `${n >= 100 || i === 0 ? n.toFixed(0) : n.toFixed(1)} ${units[i]}`;
}

function fmtInt(n) {
  return typeof n === "number" ? n.toLocaleString("en-GB") : "–";
}

function fmtDb(v) {
  if (v === null || v === undefined) return "−∞";
  const s = v.toFixed(1);
  return s.startsWith("-") ? `−${s.slice(1)}` : s;
}

function fmtSigned(v) {
  const s = fmtDb(v);
  return v > 0 ? `+${s}` : s;
}

// A time on a recording clock: microsecond precision, trailing zeros dropped.
function fmtS(v) {
  return `${Number(v.toFixed(6))} s`;
}

// A length: milliseconds below one second, so a 0.05 s Frame reads "50 ms".
function fmtDur(v) {
  return v < 1 ? `${Number((v * 1000).toPrecision(4))} ms` : `${Number(v.toFixed(3))} s`;
}

function fmtHz(v) {
  return v >= 1000 ? `${Number((v / 1000).toPrecision(5))} kHz` : `${Number(v.toPrecision(5))} Hz`;
}

// One line on what a request read: ranged GETs to the object store, local dload-cache bytes.
function fmtFetch(f) {
  if (!f) return null;
  const parts = [];
  if (f.remote_requests) {
    parts.push(`${fmtInt(f.remote_requests)} ranged GET${f.remote_requests === 1 ? "" : "s"} to R2: ` +
      `${fmtBytes(f.requested_bytes)} requested, ${fmtBytes(f.received_bytes)} received` +
      (f.refused_requests ? `, ${f.refused_requests} refused (range not honoured)` : ""));
  }
  if (f.local_bytes) parts.push(`${fmtBytes(f.local_bytes)} from shards already in the local dload cache`);
  if (f.preview_bytes) parts.push(`${fmtBytes(f.preview_bytes)} read by range from the candidate preview store`);
  if (f.manifest_requests) parts.push(`${f.manifest_requests} manifest GET${f.manifest_requests === 1 ? "" : "s"}`);
  return parts.length ? parts.join("; ") : "no dload or R2 read";
}

function fmtCache(c) {
  if (!c) return null;
  return `page cache ${fmtBytes(c.bytes)} of ${fmtBytes(c.cap_bytes)} (indexes and manifests ${fmtBytes(c.index_bytes)} of ${fmtBytes(c.index_cap_bytes)})`;
}

class ApiError extends Error {}

async function api(path, signal) {
  let resp;
  try {
    resp = await fetch(path, { cache: "no-store", headers: { Accept: "application/json" }, signal });
  } catch (err) {
    if (signal?.aborted) throw err;
    throw new ApiError(`Cannot reach the backend at ${window.location.origin}${path} (${err.message}). Is server.py still running?`);
  }
  const text = await resp.text();
  let data = null;
  try {
    data = text ? JSON.parse(text) : null;
  } catch {
    data = null;
  }
  if (!resp.ok) {
    const msg = data && typeof data.error === "string" ? data.error : text.slice(0, 600) || resp.statusText;
    throw new ApiError(`GET ${path} failed with HTTP ${resp.status}: ${msg}`);
  }
  if (data === null || typeof data !== "object") throw new ApiError(`GET ${path} returned non-JSON content`);
  return data;
}

function loadStyle(href) {
  if (document.querySelector("link[data-hnd-style]")) return Promise.resolve(true);
  return new Promise((resolve) => {
    const link = el("link", { rel: "stylesheet", href, "data-hnd-style": "1" });
    link.addEventListener("load", () => resolve(true));
    link.addEventListener("error", () => resolve(false));
    document.head.append(link);
  });
}

// At most MAX_IN_FLIGHT sample requests at a time, page-wide.
const queue = [];
let inFlight = 0;
function limited(task) {
  return new Promise((resolve, reject) => {
    queue.push({ task, resolve, reject });
    pump();
  });
}
function pump() {
  while (inFlight < MAX_IN_FLIGHT && queue.length) {
    const { task, resolve, reject } = queue.shift();
    inFlight += 1;
    task()
      .then(resolve, reject)
      .finally(() => {
        inFlight -= 1;
        pump();
      });
  }
}

function fetchSpectrum(params, signal) {
  return limited(async () => {
    signal.throwIfAborted();
    return api(`/api/spectrum?${params}`, signal);
  });
}

// ---------------------------------------------------------------- application

export async function mountBrowser() {
  const root = el("div", { id: "hnd", class: "hnd" });
  const bootStatus = el("p", { class: "hnd-boot", role: "status", "aria-live": "polite" }, "Connecting to the local backend…");
  root.append(bootStatus);
  const styleOk = await loadStyle("/style.css");
  const boot = async () => {
    root.replaceChildren(bootStatus);
    bootStatus.textContent = "Reading the dload manifests…";
    try {
      const catalog = await api("/api/catalog");
      root.replaceChildren(buildApp(catalog, styleOk));
    } catch (err) {
      root.replaceChildren(
        el("div", { class: "hnd-offline", role: "alert" },
          el("p", {}, el("strong", { text: "The dataset browser could not start." }), " ", err.message),
          el("p", { text: "Start the backend from the repository root:" }),
          el("pre", {}, el("code", { text: LAUNCH_CMD })),
          el("button", { type: "button", class: "hnd-btn", onclick: boot }, "Retry"))
      );
    }
  };
  boot();
  return root;
}

const state = {
  rate: "native",
  // Playback of an excerpt above 48 kHz: "audible" (anti-aliased to 48 kHz on the
  // server), "te" (time expansion: the native samples at 1/10 of the rate) or "native"
  // (the native-rate WAV; the browser converts it to the output device's rate).
  listen: "audible",
  loadedRows: new Set(), // row controllers with a loaded sample
};

function buildApp(catalog, styleOk) {
  const app = el("div", { class: "hnd-app" });
  document.documentElement.dataset.hndFreq = "log";

  // ---------- one player at a time, page-wide
  document.addEventListener(
    "play",
    (event) => {
      if (!(event.target instanceof HTMLAudioElement)) return;
      document.querySelectorAll(".hnd audio").forEach((p) => {
        if (p !== event.target) p.pause();
      });
    },
    true
  );

  // ---------- sticky global controls
  const freqSel = el("select", { id: "hnd-freq" },
    el("option", { value: "log", text: "Logarithmic" }),
    el("option", { value: "linear", text: "Linear" }));
  freqSel.addEventListener("change", () => {
    document.documentElement.dataset.hndFreq = freqSel.value;
    updateSpectrumAxes(app);
  });
  const rateSel = el("select", { id: "hnd-rate" },
    el("option", { value: "native", text: "Native" }),
    el("option", { value: "16k", text: "16 kHz (as fed to the models)" }));
  rateSel.addEventListener("change", () => {
    state.rate = rateSel.value;
    // Loaded rows follow the new rate, keeping their excerpt and channel.
    [...state.loadedRows].forEach((row) => row.reload());
  });
  const listenSel = el("select", { id: "hnd-listen" },
    el("option", { value: "audible", text: "Audible band, anti-aliased to 48 kHz" }),
    el("option", { value: "te", text: "Time expansion ×10 (native samples, 1/10 speed)" }),
    el("option", { value: "native", text: "Native-rate WAV (browser converts the rate)" }));
  listenSel.addEventListener("change", () => {
    state.listen = listenSel.value;
    // Only the player source changes: the spectrogram stays the native analysis.
    [...state.loadedRows].forEach((row) => row.relisten());
  });
  const progress = el("span", { class: "hnd-progress", role: "status", "aria-live": "polite" });
  app.append(
    el("div", { class: "hnd-controls" },
      el("label", {}, "Frequency axis (spectrogram and FFT) ", freqSel),
      el("label", {}, "Analysis and playback rate ", rateSel),
      el("label", { title: "Applies only to excerpts whose analysis rate is above 48 kHz; the spectrogram is always computed at the analysis rate." }, "Playback above 48 kHz ", listenSel),
      progress)
  );
  if (!styleOk) app.append(el("p", { class: "hnd-error", role: "alert", text: "Warning: /style.css failed to load; layout is unstyled." }));

  // ---------- search by recording condition (annotation release)
  app.append(buildConditions());

  // ---------- overview table
  const table = el("table", { class: "hnd-table" },
    el("thead", {}, el("tr", {},
      ["Family", "Entry", "dload dataset", "Samples", "Size", "Native sample rate", "Channels", "Licence", "July F1 runs"].map((h) => el("th", { text: h })))));
  const tbody = el("tbody");
  table.append(tbody);
  const fillers = new Map(); // entry id -> fills the rate/channel cells from first samples
  catalog.families.forEach((fam, fi) => {
    fam.entries.forEach((e, ei) => {
      const ds = e.datasets;
      const join = (f) => {
        const vals = ds.map((d) => (d.error ? "error" : f(d) ?? "not in manifest"));
        return [...new Set(vals)].join(" / ");
      };
      const srCell = el("td");
      const chCell = el("td");
      // Manifest values; where the manifest has none, the first indexed sample's once known.
      const fill = (first = {}) => {
        const fb = (d, key, fmt) => {
          const fs = first[d.name];
          return fs && fs[key] !== null && fs[key] !== undefined ? `${fmt(fs[key])} (first sample)` : null;
        };
        srCell.textContent = join((d) => (d.sample_rate ? `${d.sample_rate} Hz` : fb(d, "sample_rate", (v) => `${v} Hz`)));
        chCell.textContent = join((d) => d.channels ?? fb(d, "channels", String));
      };
      fill();
      fillers.set(e.id, fill);
      tbody.append(el("tr", {},
        el("td", { text: ei === 0 ? `${fi + 1}. ${fam.title}` : "" }),
        el("td", {}, el("a", { href: `#hnd-entry-${e.id}`, text: e.name })),
        el("td", {}, ds.map((d, k) => [k ? ", " : "", el("code", { text: d.name })])),
        el("td", { class: "num", text: fmtInt(ds.reduce((s, d) => s + (d.samples || 0), 0)) }),
        el("td", { class: "num", text: fmtBytes(ds.reduce((s, d) => s + (d.size_bytes || 0), 0)) }),
        srCell,
        chCell,
        el("td", { text: join((d) => d.license) }),
        el("td", { text: e.used })));
    });
  });
  app.append(
    el("div", { class: "hnd-table-wrap" }, table),
    el("p", { class: "hnd-note", text: "Samples, size, sample rate, channels and licence come from the dload manifests (the version pinned in dload.lock, or the latest for unpinned names). “not in manifest” means the manifest does not state it; once the dataset is opened, the value read from its first indexed sample is shown instead, marked “(first sample)”. A loaded sample always shows its own values." })
  );

  // ---------- entries
  catalog.families.forEach((fam, fi) => {
    app.append(el("h3", { class: "hnd-family", text: `${fi + 1}. ${fam.title}` }));
    fam.entries.forEach((e) => app.append(buildEntry(e, progress, fillers.get(e.id))));
    if (fam.withheld && fam.withheld.length) {
      app.append(el("div", { class: "hnd-withheld" },
        el("p", { text: "Registered but not listed (only a dataset pinned in dload.lock, whose pinned manifest carries the browse key, is listed):" }),
        el("ul", {}, fam.withheld.map((w) => el("li", {}, el("code", { text: w.name }), ` — ${w.reason}`)))));
    } else if (!fam.entries.length) {
      app.append(el("p", { class: "hnd-note", text: "No dataset of this family is published yet." }));
    }
  });
  return app;
}

function buildEntry(e, progress, fillTable) {
  const body = el("div", { class: "hnd-entry-body" });
  const details = el("details", { class: "hnd-entry", id: `hnd-entry-${e.id}` },
    el("summary", {},
      el("span", { class: "hnd-entry-name", text: e.name }), " ",
      el("span", { class: "hnd-entry-ds" }, "dload ", e.datasets.map((d, k) => [k ? ", " : "", el("code", { text: d.name })]))),
    body);

  body.append(el("p", {}, rich(e.header)), el("p", { class: "hnd-july" }, rich(e.july)));
  e.datasets.forEach((d) => body.append(factsBlock(d)));
  const status = el("p", { class: "hnd-status", role: "status", "aria-live": "polite" });
  const sectionsBox = el("div", { class: "hnd-sections" });
  const loadAll = el("button", { type: "button", class: "hnd-btn", disabled: true }, "Load one sample of every row");
  body.append(el("div", { class: "hnd-btnrow" }, loadAll), status, sectionsBox);

  let rows = [];
  let loading = null;
  const open = () => {
    if (loading) return loading;
    loading = (async () => {
      status.textContent = "Indexing… (first use of a large dataset can take about 20 s)";
      const poll = setInterval(async () => {
        try {
          const st = await api("/api/status");
          const parts = Object.entries(st.indexing).map(([name, p]) => `${name}: ${p.stage} ${p.done} of ${p.total}`);
          progress.textContent = parts.length ? `Indexing ${parts.join("; ")}` : "";
          if (parts.length) status.textContent = `Indexing ${parts.join("; ")}`;
        } catch {
          /* the entry request reports errors */
        }
      }, 1000);
      try {
        const data = await api(`/api/entry/${encodeURIComponent(e.id)}`);
        status.textContent = entryStatus(data);
        fillTable(Object.fromEntries(data.datasets
          .filter((d) => d.first_sample && !d.first_sample.error)
          .map((d) => [d.name, d.first_sample])));
        rows = renderSections(e, data, sectionsBox);
        loadAll.disabled = false;
      } catch (err) {
        status.textContent = "";
        status.append(el("span", { class: "hnd-error", text: err.message }));
        loading = null;
      } finally {
        clearInterval(poll);
        progress.textContent = "";
      }
    })();
    return loading;
  };
  details.addEventListener("toggle", () => {
    if (details.open) open();
  });
  loadAll.addEventListener("click", async () => {
    loadAll.disabled = true;
    await open();
    await Promise.allSettled(rows.map((r) => r.load(true)));
    loadAll.disabled = false;
  });
  return details;
}

function entryStatus(data) {
  const ds = data.datasets
    .map((d) => `${d.name}@${d.version.slice(0, 12)}: ${fmtInt(d.samples_indexed)} samples indexed` +
      (d.index_build_s ? ` (index built in ${d.index_build_s} s)` : ""))
    .join("; ");
  const extra = [];
  if (data.skipped) extra.push(`${data.skipped} keys without audio left out`);
  if (data.unmatched && data.unmatched.count) extra.push(`${data.unmatched.count} keys outside the expected patterns (listed in the last section)`);
  const built = data.fetch_at_build ? ` Building this listing read: ${fmtFetch(data.fetch_at_build)}.` : "";
  return ds + (extra.length ? `. ${extra.join("; ")}.` : ".") + built;
}

function factsBlock(d) {
  if (d.error) return el("p", { class: "hnd-error", text: `${d.name}: manifest not readable (${d.error})` });
  const rows = [
    ["dload version", [el("code", { text: d.version.slice(0, 12) }), d.version_source ? ` (${d.version_source})` : ""]],
    ["Created", d.created],
    ["Samples", `${fmtInt(d.samples)} in ${fmtInt(d.shards)} shards`],
    ["Size", fmtBytes(d.size_bytes)],
    ["Sample rate", d.sample_rate ? `${d.sample_rate} Hz` : "not in manifest"],
    ["Channels", d.channels ?? "not in manifest"],
    ["Description", d.description],
    ["Licence", d.license],
    ["Citation", d.citation],
    ["Source", d.source_url ? el("a", { href: d.source_url, target: "_blank", rel: "noopener", text: d.source_url }) : null],
    ["DOI", d.doi ? el("a", { href: `https://doi.org/${d.doi}`, target: "_blank", rel: "noopener", text: d.doi }) : null],
  ].filter(([, v]) => v !== null && v !== undefined && v !== "");
  return el("details", { class: "hnd-facts" },
    el("summary", {}, "Manifest of ", el("code", { text: d.name })),
    el("dl", {}, rows.map(([k, v]) => [el("dt", { text: k }), el("dd", {}, v)])));
}

function renderSections(e, data, box) {
  const controllers = [];
  box.replaceChildren();
  data.sections.forEach((s) => {
    const sec = el("section", { class: "hnd-section" }, el("h4", { text: s.title }));
    if (s.note) sec.append(el("p", { class: "hnd-note" }, rich(s.note)));
    s.rows.forEach((r) => {
      const c = rowController(e, r);
      controllers.push(c);
      sec.append(c.node);
    });
    box.append(sec);
  });
  return controllers;
}

// ---------------------------------------------------------------- one row

// `direct` ({dataset, version, key}) names one exact sample instead of a row of an entry:
// the search results of the condition panel listen through the same controller.
function rowController(e, r, direct = null) {
  let pick = 0;
  let last = null; // last successful response
  let busy = false;
  let pending = null;

  const status = el("span", { class: "hnd-row-status", role: "status", "aria-live": "polite" });
  const loadBtn = el("button", { type: "button", class: "hnd-btn hnd-btn-primary" }, "Load");
  const result = el("div", { class: "hnd-result" });

  let selector;
  if (Array.isArray(r.samples)) {
    const sel = el("select", { "aria-label": `Sample of ${r.label}` },
      r.samples.map((label, k) => el("option", { value: String(k), text: label })));
    sel.addEventListener("change", () => {
      pick = Number(sel.value);
      if (last || busy) load(false);
    });
    selector = r.n > 1 ? sel : el("span", { class: "hnd-one", text: r.samples[0] });
  } else {
    const num = el("input", { type: "number", min: "1", max: String(r.n), step: "1", value: "1", class: "hnd-num", "aria-label": "Sample number" });
    const set = (k) => {
      pick = ((k % r.n) + r.n) % r.n;
      num.value = String(pick + 1);
      if (last || busy) load(false);
    };
    num.addEventListener("change", () => {
      const k = Math.round(Number(num.value));
      if (Number.isFinite(k)) set(k - 1);
    });
    selector = el("span", { class: "hnd-stepper" },
      el("button", { type: "button", class: "hnd-btn hnd-btn-small", "aria-label": "Previous sample", onclick: () => set(pick - 1) }, "‹"),
      " sample ", num, ` of ${fmtInt(r.n)} `,
      el("button", { type: "button", class: "hnd-btn hnd-btn-small", "aria-label": "Next sample", onclick: () => set(pick + 1) }, "›"));
  }

  const node = el("div", { class: direct ? "hnd-row hnd-row-direct" : "hnd-row" },
    direct ? null : el("div", { class: "hnd-row-head" },
      el("span", { class: "hnd-row-label", text: r.label }),
      r.flags.map((f) => el("span", { class: "hnd-flag", text: f })),
      el("span", { class: "hnd-row-n", text: `${fmtInt(r.n)} sample${r.n === 1 ? "" : "s"}` })),
    r.note ? el("p", { class: "hnd-row-note" }, rich(r.note)) : null,
    el("div", { class: "hnd-row-controls" }, direct ? null : selector, loadBtn, status),
    result);

  // Excerpt controls, created on first load. Times are on the selected role's recording clock.
  const roleSel = el("select", { "aria-label": "Audio role" });
  const startIn = el("input", { type: "number", min: "0", step: "any", class: "hnd-num" });
  const durIn = el("input", { type: "number", min: "0.0001", max: String(MAX_DUR_S), step: "any", class: "hnd-num" });
  const chIn = el("input", { type: "number", min: "0", step: "1", value: "0", class: "hnd-num hnd-num-small" });
  const frameIn = el("input", { type: "number", min: "0.01", step: "any", placeholder: "auto", class: "hnd-num", "aria-label": "STFT frame in milliseconds (empty: automatic)" });
  const reloadBtn = el("button", { type: "button", class: "hnd-btn" }, "Reload");
  roleSel.addEventListener("change", () => {
    if (last) load(false);
  });
  const players = []; // [audio element, track, caption element] of the loaded sample
  const spectra = [];

  async function load(fresh, viaAll = false) {
    if (busy) {
      pending = [fresh, viaAll];
      return;
    }
    busy = true;
    spectra.forEach((s) => s.suspend(true));
    const requestedPick = pick;
    loadBtn.disabled = true;
    reloadBtn.disabled = true;
    status.textContent = viaAll ? "queued…" : "loading…";
    const params = direct
      ? new URLSearchParams({ dataset: direct.dataset, version: direct.version, key: direct.key, rate: state.rate })
      : new URLSearchParams({ entry: e.id, row: r.id, pick: String(pick), rate: state.rate });
    // A different sample starts from its default role, excerpt, channel and frame.
    if (!fresh && last && last.key_pick === pick) {
      if (roleSel.value !== "") params.set("role", roleSel.value);
      if (startIn.value !== "") params.set("start", startIn.value);
      if (durIn.value !== "") params.set("dur", durIn.value);
      if (chIn.value !== "") params.set("ch", chIn.value);
      if (frameIn.value !== "") params.set("frame_ms", frameIn.value);
    } else if (direct) {
      // An exact sample may name the audio role and channel to start from (canonical media).
      if (direct.role) params.set("role", direct.role);
      if (direct.ch !== null && direct.ch !== undefined) params.set("ch", String(direct.ch));
    }
    try {
      const data = await limited(() => {
        status.textContent = "loading…";
        return api(`/api/sample?${params}`);
      });
      if (!node.isConnected || pending) return;
      if (params.get("rate") !== state.rate) {
        pending = [false, viaAll];
        return;
      }
      data.key_pick = requestedPick;
      last = data;
      showResult(data);
      state.loadedRows.add(controller);
      status.textContent = data.cached ? "from cache" : `${data.elapsed_s.toFixed(1)} s`;
    } catch (err) {
      if (!node.isConnected || pending) return;
      status.textContent = "";
      status.append(el("span", { class: "hnd-error", text: err.message }));
    } finally {
      busy = false;
      if (pending && node.isConnected) {
        const next = pending;
        pending = null;
        await load(...next);
      } else {
        spectra.forEach((s) => s.suspend(false));
        loadBtn.disabled = false;
        reloadBtn.disabled = false;
      }
    }
  }

  // What one player plays, per state.listen; excerpts at or below 48 kHz play as analysed.
  function playback(d, t) {
    const levels = (peak, gain) => `peak ${fmtDb(peak)} dBFS before gain · gain ${fmtSigned(gain)} dB`;
    const nat = `${levels(t.peak_dbfs, t.gain_db)} · RMS ${fmtDb(t.rms_dbfs)} dBFS`;
    if (!t.audible_url) {
      return { src: t.audio_url, text: `Plays the analysed excerpt in real time at ${fmtHz(d.sr)} (mono 16-bit WAV) · ${nat}` };
    }
    const pb = d.playback || {};
    if (state.listen === "te" && t.te_url) {
      return {
        src: t.te_url,
        text: `Time expansion ×${pb.te_factor}: the same ${fmtInt(t.samples)} samples played at ${fmtHz(pb.te_sr)}, ` +
          `${pb.te_factor}× slower (${fmtDur(d.excerpt.dur_s * pb.te_factor)}); every frequency is divided by ${pb.te_factor} ` +
          `(${fmtHz(d.sr / 2)} → ${fmtHz(d.sr / 2 / pb.te_factor)}). No filter · ${nat}`,
      };
    }
    if (state.listen === "native") {
      return {
        src: t.audio_url,
        text: `Native-rate WAV at ${fmtHz(d.sr)} in real time. The browser converts it to the output device's rate ` +
          `(often 48 kHz), so content above half that rate is not heard · ${nat}`,
      };
    }
    return {
      src: t.audible_url,
      text: `Audible preview in real time: resampled on the server from ${fmtHz(d.sr)} to ${fmtHz(pb.audible_sr)} ` +
        `(scipy resample_poly, anti-aliasing filter), so content above ${fmtHz(pb.audible_sr / 2)} is removed; ` +
        `the spectrogram above is the full native band · ${levels(t.audible_peak_dbfs, t.audible_gain_db)}`,
    };
  }

  function relisten() {
    if (!last) return;
    players.forEach(([audio, t, caption]) => {
      const p = playback(last, t);
      if (audio.getAttribute("src") !== p.src) {
        audio.pause();
        audio.src = p.src;
      }
      caption.textContent = p.text;
    });
  }

  function showResult(d) {
    const recInfo = [
      el("code", { text: d.key }),
      ` · `, el("code", { text: `${d.dataset}@${d.version.slice(0, 12)}` }),
    ];
    const metaBits = [];
    if (d.meta_line) metaBits.push(el("p", { class: "hnd-meta-line", text: d.meta_line }));
    if (d.description) metaBits.push(el("p", { class: "hnd-desc" }, el("strong", { text: "Description: " }), d.description));
    if (d.band_evidence && d.band_evidence.length) {
      metaBits.push(el("p", { class: "hnd-desc" }, el("strong", { text: "Band limits documented in the metadata: " }), d.band_evidence.join("; ")));
    }
    d.notes.forEach((n) => metaBits.push(el("p", { class: "hnd-warn" }, rich(n))));
    const cond = conditionsBlock(d, !direct);
    if (d.fetch) {
      const now = d.cached
        ? `Served from the page cache: ${fmtFetch(d.fetch)}` + (d.fetch_at_render ? ` now (rendering it read: ${fmtFetch(d.fetch_at_render)})` : " now")
        : `Data read for this sample: ${fmtFetch(d.fetch)}`;
      metaBits.push(el("p", { class: "hnd-fetch" }, now, d.cache ? ` · ${fmtCache(d.cache)}` : "", d.layout ? ` · layout ${d.layout}.` : "."));
    }
    const metaJson = d.meta ? el("details", { class: "hnd-meta" },
      el("summary", { text: "All metadata of this sample" }),
      el("pre", {}, el("code", { text: JSON.stringify(d.meta, null, 2) }))) : null;
    const seriesList = d.series && d.series.length ? el("details", { class: "hnd-meta", open: d.log_only || undefined },
      el("summary", { text: `Series stored with this sample (${d.series.length}; only the selected audio is read)` }),
      el("ul", {}, d.series.map((s) => el("li", {}, el("code", { text: s.name }), ` (${s.dims.map((x) => x ?? "·").join(", ")})`, s.index ? ` · ${s.index}` : "")))) : null;
    players.length = 0;
    spectra.length = 0;
    if (d.log_only) {
      // replaceChildren would print a missing (null) part as the text "null".
      result.replaceChildren(...[el("p", { class: "hnd-rec" }, recInfo), cond, ...metaBits, seriesList, metaJson].filter(Boolean));
      return;
    }

    const t0 = d.t0_s ?? 0;
    const total = d.samples_total;
    startIn.value = String(Number(d.excerpt.start_s.toFixed(6)));
    durIn.value = String(Number(d.excerpt.dur_s.toFixed(6)));
    chIn.max = String(d.channels - 1);
    chIn.value = String(d.channel);
    // Channel names from the Frame (label index or metadata); the API index stays 0-based.
    const labels = Array.isArray(d.channel_labels) && d.channel_labels.length === d.channels ? d.channel_labels : null;
    const chName = (i) => (labels ? `index ${i} · ${labels[i]}` : `index ${i}`);
    const chSel = labels ? el("select", { "aria-label": "Channel" },
      labels.map((_l, i) => el("option", { value: String(i), text: chName(i), selected: i === d.channel }))) : null;
    if (chSel) {
      chSel.addEventListener("change", () => {
        chIn.value = chSel.value;
        load(false);
      });
    }
    const roles = d.roles || [];
    roleSel.replaceChildren(...roles.map((ro) => el("option", {
      value: ro.path,
      text: `${ro.path} · ${fmtHz(ro.sr)} · ${fmtDur(ro.duration_s)} from ${fmtS(ro.t0_s)}`,
    })));
    roleSel.value = d.role ?? "";
    recInfo.push(` · native ${fmtHz(d.native_sr)} · ${d.channels} channel${d.channels === 1 ? "" : "s"}`);
    const roleInfo = total !== undefined
      ? `Audio role \`${d.role}\`${roles.length > 1 ? ` (one of ${roles.length} in this Frame)` : ""}: ` +
        `${fmtInt(total)} samples per channel at ${fmtHz(d.native_sr)} = ${fmtDur(d.duration_s)}, ` +
        `recording time ${fmtS(t0)} – ${fmtS(t0 + d.duration_s)}` +
        (d.valid_samples !== null && d.valid_samples !== undefined && d.valid_samples < total
          ? `; channel ${d.channel} recorded ${fmtInt(d.valid_samples)} of them` : "")
      : `Recording ${fmtDur(d.duration_s)}`;
    const ex = d.excerpt;
    const excerptInfo = `Excerpt ${fmtS(ex.start_s)} – ${fmtS(ex.start_s + ex.dur_s)} (${fmtDur(ex.dur_s)}` +
      (ex.samples !== undefined ? `, ${fmtInt(ex.samples)} samples` : "") + `), channel ${chName(d.channel)}` +
      (ex.whole ? ": all stored samples of this role in this Frame." : ".") +
      (labels ? ` Channel names from ${d.channel_label_source}.` : "");
    const st = d.stft;
    const analysis = st
      ? `Spectrogram at ${fmtHz(d.sr)} (band: ${fmtHz(st.f_lo_hz)}–${fmtHz(d.sr / 2)}, the Nyquist frequency): Hann frame ${fmtInt(st.frame)} samples ` +
        `(${fmtDur(st.frame_s)}${st.auto ? ", automatic" : ""}), hop ${fmtInt(st.hop)}, bin spacing ${fmtHz(st.df_hz)}; ` +
        `image rows show the strongest bin of their band, the right panel the mean power of every bin over the excerpt; ` +
        `colour ${fmtDb(d.colour_range_db[0])} to ${fmtDb(d.colour_range_db[1])} dB re full scale²` +
        (st.blank_frames ? `; ${st.blank_frames} edge frames blank (grey): no recorded samples beyond the role's ends` : "") + "."
      : `Shown at ${fmtHz(d.sr)} · colour scale ${fmtDb(d.colour_range_db[0])} to ${fmtDb(d.colour_range_db[1])} dB re full scale²`;
    const tracks = el("div", { class: d.tracks.length > 1 ? "hnd-tracks hnd-tracks-multi" : "hnd-tracks" },
      d.tracks.map((t, i) => {
        const p = playback(d, t);
        const audio = el("audio", { controls: true, preload: "none", src: p.src });
        const caption = el("span", { class: "hnd-levels", text: p.text });
        players.push([audio, t, caption]);
        const spectrum = buildSpectrumInspector(d, t, i, { el, svg, niceTicks, fetchSpectrum, fmtInt });
        spectra.push(spectrum);
        return el("figure", { class: "hnd-track" },
          el("figcaption", { text: t.name }),
          spectrum.spec,
          el("div", { class: "hnd-player" },
            audio,
            t.audible_url ? el("a", { href: t.audio_url, download: "", class: "hnd-dl", text: `native WAV (${fmtHz(d.sr)})` }) : null,
            caption),
          spectrum.panel);
      }));
    result.replaceChildren(...[
      el("p", { class: "hnd-rec" }, recInfo),
      el("p", { class: "hnd-excerpt" }, rich(roleInfo)),
      el("p", { class: "hnd-excerpt" }, rich(excerptInfo)),
      el("p", { class: "hnd-excerpt" }, analysis),
      ...metaBits,
      tracks,
      cond,
      el("div", { class: "hnd-excerpt-controls" },
        roles.length > 1 ? el("label", {}, "Audio role ", roleSel) : null,
        // Only a backend that reports the role's clock (t0_s) takes recording time.
        el("label", {}, d.t0_s !== undefined ? "Start (s, recording time) " : "Excerpt start (s) ", startIn),
        el("label", {}, `Length (s, at most ${MAX_DUR_S}) `, durIn),
        chSel
          ? el("label", {}, "Channel ", chSel)
          : el("label", {}, `Channel index (0–${d.channels - 1}) `, chIn),
        st ? el("label", {}, "STFT frame (ms, empty = auto) ", frameIn) : null,
        reloadBtn),
      seriesList,
      metaJson,
    ].filter(Boolean));
  }

  loadBtn.addEventListener("click", () => load(true));
  reloadBtn.addEventListener("click", () => load(false));
  const controller = {
    node,
    load: (viaAll) => load(true, viaAll),
    reload: () => load(false),
    relisten,
  };
  return controller;
}

// ---------------------------------------------------------------- recording conditions
// The annotation release `drone-recording-annotations` (one SQLite index per annotated
// dataset version) is searched on the server; this module shows the filters, one page of
// matches at a time, a match's evidence and acoustic shaft-rate track, and plays the exact
// annotated version and key through the ordinary ranged sample reader.

const PAGE_SIZES = [25, 50, 100];

const FILTER_LABELS = {
  rig_mount: "Rig mount",
  speed_regime: "Rotor speed regime",
  propulsion: "Propulsion",
  rotor_activity: "Rotors running",
  relative_motion: "Rotor hubs relative to the microphone",
  speed_supplied: "Rotor speed supplied by the source",
  sound_content: "Sound content",
  environment: "Acoustic environment",
  blade_count: "Blades per running rotor shaft",
  wind: "Wind on the microphone",
  dataset: "Dataset",
  supplied_kind: "Kind of supplied speed",
  tach_status: "Acoustic shaft-rate estimate",
  provenance_kind: "Provenance",
  role_motion: "Motion by audio role",
  role_wind: "Wind by audio role",
};

const VALUE_LABELS = {
  unknown: "unknown (no evidence either way)",
  not_applicable: "not applicable",
  fixed_stand: "fixed stand",
  free_flight: "free flight",
  constant: "constant (steady plateau; slow drift allowed)",
  variable: "variable",
  mixed: "mixed",
  off: "off",
  motor_only: "motor only (no propeller)",
  drone_only: "drone only",
  co_recorded: "co-recorded with other sources",
  digital_mix: "digitally mixed",
  both: "co-recorded and digitally mixed",
  no_drone: "no drone",
  semi_anechoic: "semi-anechoic",
  not_significant: "not significant",
  run_average: "run average",
  bpf: "blade-passing frequency",
  too_short: "too short",
  none: "none",
  log_only: "log only",
  non_drone: "non-drone",
};

function valueLabel(name, v) {
  if (name === "blade_count" && v === "0") return "0 (motor running without a propeller)";
  if (name === "blade_count" && /^\d+$/.test(v)) return `${v} blade${v === "1" ? "" : "s"} per shaft`;
  if (name === "wind" && v === "not_significant") return "not significant (assessed)";
  if (name === "wind" && v === "unknown") return "unknown (not assessed, or too little evidence)";
  if (name === "dataset") return v;
  if (name === "tach_status" && v === "none") return "no estimate stored";
  if (name === "role_motion" || name === "role_wind") {
    const i = v.lastIndexOf("=");
    return `${v.slice(0, i)}: ${valueLabel(name === "role_wind" ? "wind" : "relative_motion", v.slice(i + 1))}`;
  }
  if (name === "supplied_kind" && v === "null") return "not stated";
  return VALUE_LABELS[v] ?? String(v).replaceAll("_", " ");
}

function fmtRps(v, digits) {
  if (!Number.isFinite(v)) return "–";
  return `${digits === undefined ? v : v.toFixed(digits)} rev/s`;
}

function buildConditions() {
  const box = el("section", { class: "hnd-cond", id: "hnd-conditions" },
    el("h3", { class: "hnd-family", text: "Find recordings by condition" }));
  const status = el("p", { class: "hnd-status", role: "status", "aria-live": "polite", text: "Reading the annotation release…" });
  box.append(status);
  const start = async () => {
    status.replaceChildren("Reading the annotation release…");
    let st;
    try {
      st = await api("/api/conditions/status");
    } catch (err) {
      const old = /HTTP 404: no route/.test(err.message);
      status.replaceChildren(old
        ? el("span", { class: "hnd-warn", text: "The running server.py predates the condition search; restart it to search recordings by condition. Listening below works as before." })
        : el("span", { class: "hnd-error", text: err.message }), " ",
      el("button", { type: "button", class: "hnd-btn hnd-btn-small", onclick: start }, "Retry"));
      return;
    }
    renderConditions(st, box, status);
  };
  start();
  return box;
}

function releaseLine(st) {
  const r = st.release;
  if (!r) return null;
  return el("p", { class: "hnd-note" }, "Annotation release ", el("code", { text: `${r.name}@${r.version.slice(0, 12)}` }),
    ` (${r.version_source}).`, r.created ? ` Created ${r.created}.` : "");
}

function coverageBlock(st) {
  const parents = st.parents || [];
  const missing = st.not_covered || [];
  if (!parents.length && !missing.length) return null;
  const stateText = (p) => {
    if (p.state === "current") return "annotated for the version on this page";
    if (p.state === "other_version") {
      return `not annotated for the version on this page (${p.page_version ? p.page_version.slice(0, 12) : "not listed"}); ` +
        "matches play the annotated version exactly";
    }
    if (p.state === "not_on_page") return "annotated; the dataset is not listed on this page (matches still play)";
    return p.state;
  };
  const n = parents.length;
  return el("details", { class: "hnd-facts" },
    el("summary", {}, `Annotation coverage: ${n} dataset version${n === 1 ? "" : "s"} annotated` +
      (missing.length ? `; ${missing.length} recording dataset${missing.length === 1 ? "" : "s"} on this page not annotated` : "")),
    el("div", { class: "hnd-table-wrap" }, el("table", { class: "hnd-table" },
      el("thead", {}, el("tr", {}, ["Dataset", "Annotated version", "Annotated recordings", "Status"].map((h) => el("th", { text: h })))),
      el("tbody", {},
        parents.map((p) => el("tr", {},
          el("td", {}, el("code", { text: p.dataset })),
          el("td", {}, el("code", { text: p.annotated_version.slice(0, 12) })),
          el("td", { class: "num", text: fmtInt(p.rows) }),
          el("td", { class: p.state === "current" ? "" : "hnd-cond-warn", text: stateText(p) }))),
        missing.map((name) => el("tr", {},
          el("td", {}, el("code", { text: name })),
          el("td", { text: "–" }),
          el("td", { text: "–" }),
          el("td", { class: "hnd-cond-warn", text: "not annotated in this release" })))))));
}

function renderConditions(st, box, status) {
  box.replaceChildren(box.firstChild);
  if (st.state !== "ready") {
    box.append(el("p", { class: "hnd-warn" }, rich(st.message || `Condition search unavailable (${st.state}).`)),
      releaseLine(st) || "", coverageBlock(st) || "");
    return;
  }
  const filters = st.filters.filter((f) => f.name !== "dataset");
  const sel = Object.fromEntries(st.filters.map((f) => [f.name, new Set()]));
  const countSpans = new Map(); // "name\u0000value" -> count span
  const boxes = new Map(); // same key -> checkbox
  let every = false; // search every annotated dataset (explicit request only)
  let offset = 0;
  let limit = PAGE_SIZES[0];
  let seq = 0;
  let timer = null;

  const intro = el("p", { class: "hnd-note" },
    "Pick the datasets to search first: nothing is read until you do, and only the annotation indexes of the picked datasets are opened (never audio). " +
    "Then tick values: values of one characteristic are alternatives (OR), different characteristics must all hold (AND). " +
    "“unknown” means the annotation found no evidence either way; “not applicable” means the characteristic does not apply (for example blades when no rotor runs). " +
    "The count beside a value is the number of matches if that value were ticked too, given the other selections.");
  const fieldsets = new Map(); // filter name -> fieldset
  // One checkbox; values the vocabulary lacks (roles, ...) are added when a search counts them.
  const addValue = (name, v, text = null) => {
    const k = `${name}\u0000${v}`;
    if (boxes.has(k)) return;
    const cb = el("input", { type: "checkbox", value: v });
    cb.addEventListener("change", () => {
      if (cb.checked) sel[name].add(v);
      else sel[name].delete(v);
      schedule();
    });
    const count = el("span", { class: "hnd-cond-count" });
    countSpans.set(k, count);
    boxes.set(k, cb);
    const cls = v === "unknown" ? "hnd-cond-val hnd-cond-unknown" : v === "not_applicable" ? "hnd-cond-val hnd-cond-na" : "hnd-cond-val";
    const label = el("label", { class: cls }, cb, " ", text ?? valueLabel(name, v), " ", count);
    const fs = fieldsets.get(name);
    fs.querySelector(".hnd-cond-none")?.remove();
    // A blade numeral goes in numeric order before the non-numeric values.
    const numeral = (w) => name === "blade_count" && /^\d+$/.test(w);
    const before = numeral(v)
      ? [...fs.querySelectorAll("label > input")].find((c) => !numeral(c.value) || Number(c.value) > Number(v))
      : null;
    if (before) before.parentElement.before(label);
    else fs.append(label);
  };
  const fieldset = (f) => {
    const fs = el("fieldset", { class: "hnd-cond-facet" },
      el("legend", { text: f.label || FILTER_LABELS[f.name] || f.name }));
    if (f.help) fs.append(el("details", { class: "hnd-cond-help" }, el("summary", { text: "what this means" }), el("p", {}, rich(f.help))));
    fieldsets.set(f.name, fs);
    // Blade numerals appear once a search counts them (the vocabulary runs 0–12).
    f.values.filter((v) => !(f.name === "blade_count" && /^\d+$/.test(v))).forEach((v) => addValue(f.name, v));
    return fs;
  };

  // ---------- which datasets: picked one by one, or all on explicit request
  const rowsBy = {};
  const bytesBy = {}; // uncompressed index size (null: a staging directory, already local)
  (st.parents || []).forEach((p) => {
    rowsBy[p.dataset] = (rowsBy[p.dataset] || 0) + p.rows;
    bytesBy[p.dataset] = p.db_bytes === null || p.db_bytes === undefined ? null : (bytesBy[p.dataset] || 0) + p.db_bytes;
  });
  const cost = (b) => (b === null || b === undefined ? "" : `; index ${fmtBytes(b)}`);
  const allBytes = Object.values(bytesBy).every((b) => b !== null) ? Object.values(bytesBy).reduce((a, b) => a + b, 0) : null;
  const picker = el("fieldset", { class: "hnd-cond-facet hnd-cond-picker" },
    el("legend", { text: "Datasets to search" }));
  fieldsets.set("dataset", picker);
  const allBox = el("input", { type: "checkbox" });
  allBox.addEventListener("change", () => {
    every = allBox.checked;
    schedule();
  });
  picker.append(el("label", { class: "hnd-cond-val hnd-cond-all" }, allBox,
    ` all ${Object.keys(rowsBy).length} annotated datasets (${fmtInt(Object.values(rowsBy).reduce((a, b) => a + b, 0))} recordings; ` +
    `opens every index${allBytes === null ? "" : `, up to ${fmtBytes(allBytes)} fetched and unpacked on first use`}; no audio)`));
  Object.keys(rowsBy).sort().forEach((name) => addValue("dataset", name, `${name} (${fmtInt(rowsBy[name])} annotated${cost(bytesBy[name])})`));

  // ---------- characteristics, grouped; supplied speed and the acoustic estimate are apart
  const GROUPS = [
    ["Rig and rotors", ["rig_mount", "propulsion", "rotor_activity", "blade_count", "speed_regime"]],
    ["Microphone, room and sound", ["relative_motion", "role_motion", "environment", "sound_content", "wind", "role_wind"]],
    ["Rotor speed supplied by the source", ["speed_supplied", "supplied_kind"]],
    ["Acoustic shaft-rate estimate made for this release", ["tach_status"]],
    ["Provenance", ["provenance_kind"]],
  ];
  const placed = new Set();
  const form = el("div", { class: "hnd-cond-groups" }, el("div", { class: "hnd-cond-filters" }, picker));
  GROUPS.forEach(([title, names]) => {
    const members = names.map((n) => filters.find((f) => f.name === n)).filter(Boolean);
    members.forEach((f) => placed.add(f.name));
    if (members.length) form.append(el("h5", { class: "hnd-cond-h", text: title }), el("div", { class: "hnd-cond-filters" }, members.map(fieldset)));
  });
  const rest = filters.filter((f) => !placed.has(f.name));
  if (rest.length) form.append(el("h5", { class: "hnd-cond-h", text: "Other" }), el("div", { class: "hnd-cond-filters" }, rest.map(fieldset)));
  const summary = el("p", { class: "hnd-cond-summary", role: "status", "aria-live": "polite" });
  const clear = el("button", { type: "button", class: "hnd-btn" }, "Clear characteristic filters");
  clear.addEventListener("click", () => {
    Object.entries(sel).forEach(([name, s]) => {
      if (name !== "dataset") s.clear();
    });
    boxes.forEach((cb, k) => {
      if (!k.startsWith("dataset\u0000")) cb.checked = false;
    });
    schedule(true);
  });
  const sizeSel = el("select", { "aria-label": "Matches per page" }, PAGE_SIZES.map((n) => el("option", { value: String(n), text: String(n) })));
  sizeSel.addEventListener("change", () => {
    limit = Number(sizeSel.value);
    schedule(true);
  });
  const prev = el("button", { type: "button", class: "hnd-btn hnd-btn-small", "aria-label": "Previous page" }, "‹ previous");
  const next = el("button", { type: "button", class: "hnd-btn hnd-btn-small", "aria-label": "Next page" }, "next ›");
  const pageInfo = el("span", { class: "hnd-row-status" });
  prev.addEventListener("click", () => {
    offset = Math.max(0, offset - limit);
    run();
  });
  next.addEventListener("click", () => {
    offset += limit;
    run();
  });
  const tbody = el("tbody");
  const table = el("table", { class: "hnd-table hnd-cond-results" },
    el("thead", {}, el("tr", {}, ["Dataset", "Sample key", "Conditions", "Acoustic shaft-rate estimate", ""].map((h) => el("th", { text: h })))),
    tbody);
  box.append(
    releaseLine(st) || "",
    coverageBlock(st) || "",
    intro,
    form,
    el("div", { class: "hnd-btnrow" }, clear, el("label", {}, "Matches per page ", sizeSel), prev, next, pageInfo),
    summary,
    el("div", { class: "hnd-table-wrap" }, table));

  function schedule(reset = true) {
    if (reset) offset = 0;
    clearTimeout(timer);
    timer = setTimeout(run, 200);
  }

  function replaceMatches(rows = []) {
    discardSpectra(tbody);
    for (const row of state.loadedRows) {
      if (tbody.contains(row.node)) state.loadedRows.delete(row);
    }
    tbody.replaceChildren(...rows);
  }

  async function run() {
    const my = ++seq;
    if (!every && !sel.dataset.size) {
      summary.textContent = "Pick one or more datasets above (or all annotated datasets) to search; no index is read until then.";
      countSpans.forEach((span, k) => {
        if (!k.startsWith("dataset\u0000")) span.textContent = "";
      });
      replaceMatches();
      prev.disabled = next.disabled = true;
      pageInfo.textContent = "";
      return;
    }
    const p = new URLSearchParams({ limit: String(limit), offset: String(offset) });
    if (every) p.set("all", "1");
    Object.entries(sel).forEach(([name, s]) => {
      if (s.size && !(every && name === "dataset")) p.set(name, [...s].join(","));
    });
    summary.textContent = "Searching the annotation indexes…";
    prev.disabled = next.disabled = true;
    // The first use of an index fetches it: show the server's progress meanwhile.
    const poll = setInterval(async () => {
      try {
        const pr = (await api("/api/status")).indexing?.["drone-recording-annotations"];
        if (pr && my === seq) summary.textContent = `Searching the annotation indexes… ${pr.done} of ${pr.total} datasets done`;
      } catch {
        /* the search request reports errors */
      }
    }, 1000);
    let res;
    try {
      res = await api(`/api/conditions/search?${p}`);
    } catch (err) {
      if (my !== seq) return;
      summary.replaceChildren(el("span", { class: "hnd-error", text: err.message }));
      return;
    } finally {
      clearInterval(poll);
    }
    if (my !== seq) return;
    Object.entries(res.counts || {}).forEach(([name, vals]) => {
      if (fieldsets.has(name)) Object.keys(vals).sort().forEach((v) => addValue(name, v));
    });
    ["role_motion", "role_wind"].forEach((name) => {
      const fs = fieldsets.get(name);
      if (fs && !fs.querySelector("label") && !fs.querySelector(".hnd-cond-none")) {
        fs.append(el("p", { class: "hnd-cond-help hnd-cond-none", text: "No per-role values in the searched datasets." }));
      }
    });
    countSpans.forEach((span, k) => {
      const [name, v] = k.split("\u0000");
      const n = res.counts?.[name]?.[v];
      // A dataset not searched has no count; the others are counted under the filters.
      span.textContent = n === undefined && name === "dataset" ? "" : `(${fmtInt(n ?? 0)})`;
      span.parentElement.classList.toggle("hnd-cond-zero", n === 0 && !sel[name].has(v));
    });
    const shown = res.rows.length;
    const anyFilter = Object.entries(sel).some(([name, s]) => name !== "dataset" && s.size);
    summary.textContent = `${fmtInt(res.total)} recording${res.total === 1 ? "" : "s"} ${anyFilter ? "match" : "annotated"}` +
      ` in ${res.parents.length} searched dataset version${res.parents.length === 1 ? "" : "s"}` +
      (shown ? `; showing ${fmtInt(res.offset + 1)}–${fmtInt(res.offset + shown)}` : "") +
      ` (search ${res.elapsed_s} s${res.cached ? ", cached" : ""}).`;
    pageInfo.textContent = res.total ? `page ${Math.floor(res.offset / res.limit) + 1} of ${Math.max(1, Math.ceil(res.total / res.limit))}` : "";
    prev.disabled = res.offset === 0;
    next.disabled = res.offset + shown >= res.total;
    replaceMatches(res.rows.flatMap((row) => resultRow(row, st)));
  }

  run();
}

// Short labels of a row's ten characteristics; unknown and not applicable stay visible.
function conditionChips(f, extra = {}) {
  const order = ["rig_mount", "speed_regime", "propulsion", "rotor_activity", "relative_motion", "speed_supplied", "sound_content", "environment", "blade_count", "wind"];
  return el("span", { class: "hnd-chips" }, order.filter((name) => name in f).map((name) => {
    const v = f[name];
    const label = FILTER_LABELS[name];
    let text;
    if (v === "unknown") text = `${label}: unknown`;
    else if (v === "not_applicable") text = `${label}: n/a`;
    else if (name === "speed_regime") text = `speed ${v}`;
    else if (name === "rotor_activity") {
      const counts = extra.n_active !== undefined || extra.n_rotors !== undefined ? ` (${extra.n_active ?? "?"} of ${extra.n_rotors ?? "?"} rotors)` : "";
      text = `rotors: ${valueLabel(name, v)}${counts}`;
    } else if (name === "relative_motion") text = `hubs vs mic: ${v}`;
    else if (name === "speed_supplied") text = v === "yes" ? `speed supplied${extra.supplied_kind ? ` (${[].concat(extra.supplied_kind).join(", ")})` : ""}` : "no supplied speed";
    else if (name === "wind") text = `wind: ${valueLabel(name, v)}`;
    else if (name === "blade_count") text = v === "0" ? "no propeller (0 blades)" : v === "mixed" ? "mixed blade counts" : valueLabel(name, v);
    else text = valueLabel(name, v).replace(/ \(.*\)$/, "");
    const cls = v === "unknown" ? "hnd-chip hnd-chip-unknown" : v === "not_applicable" ? "hnd-chip hnd-chip-na" : "hnd-chip";
    return el("span", { class: cls, title: `${label}: ${valueLabel(name, v)}`, text });
  }));
}

function tachSummary(t) {
  if (!t || !t.status || t.status === "none") return "no estimate stored";
  const bits = [valueLabel("tach_status", t.status)];
  if (t.n_windows) bits.push(`${fmtInt(t.n_windows)} windows`);
  return bits.join(" · ");
}

function resultRow(row, st) {
  const open = el("button", { type: "button", class: "hnd-btn hnd-btn-small" }, "Evidence and listen");
  const detail = el("td", { colspan: "5" });
  const detailRow = el("tr", { class: "hnd-cond-detail", hidden: true }, detail);
  let loaded = false;
  open.addEventListener("click", async () => {
    detailRow.hidden = !detailRow.hidden;
    open.textContent = detailRow.hidden ? "Evidence and listen" : "Hide";
    if (loaded || detailRow.hidden) return;
    loaded = true;
    detail.replaceChildren(el("p", { class: "hnd-status", text: "Reading the annotation record…" }));
    try {
      const p = new URLSearchParams({ dataset: row.dataset, version: row.version, key: row.key });
      const rec = await api(`/api/conditions/record?${p}`);
      detail.replaceChildren(recordPanel(rec, st));
    } catch (err) {
      loaded = false;
      detail.replaceChildren(el("p", { class: "hnd-error", text: err.message }));
    }
  });
  const parent = (st.parents || []).find((x) => x.dataset === row.dataset && x.annotated_version === row.version);
  return [
    el("tr", {},
      el("td", {}, el("code", { text: row.dataset }), el("br"), el("code", { class: "hnd-cond-ver", text: `@${row.version.slice(0, 12)}` }),
        parent && parent.state !== "current" ? el("span", { class: "hnd-flag", title: "The page lists another version of this dataset; this match plays the annotated version.", text: "not the page's version" }) : null),
      el("td", {}, el("code", { class: "hnd-cond-key", text: row.key })),
      el("td", {}, conditionChips(row.facets, row)),
      el("td", { text: tachSummary(row.tach) }),
      el("td", {}, open)),
    detailRow,
  ];
}

// One annotation record: characteristics with evidence, the per-role details, the acoustic
// shaft-rate track, and a player of the exact annotated version and key.
function recordPanel(rec, st) {
  const r = rec.record;
  const parent = (st.parents || []).find((x) => x.dataset === rec.dataset && x.annotated_version === rec.version);
  const how = r.info?.has_audio === false
    ? { mode: "none", message: "This sample is not waveform audio. No audio is fetched." }
    : rec.listen;
  const versionNote = parent?.state === "other_version"
    ? el("p", { class: "hnd-warn" }, rich(`This page lists \`${rec.dataset}\` at version \`${parent.page_version.slice(0, 12)}\`, which is not annotated. ` +
      `The evidence below is for version \`${rec.version.slice(0, 12)}\`.`))
    : null;
  const TITLES = {
    direct: "Listen (ranged read of this exact sample)",
    native: "Listen (this file's own AAC track, frames read by range)",
    canonical: "Listen (canonical media linked by the annotation)",
    corresponding: "Corresponding take (a different signal, for comparison)",
    none: "Listen",
  };
  // One player per listening route: the record's own audio first, a linked take after.
  const player = (h) => [
    el("h5", { class: "hnd-cond-h", text: TITLES[h.mode] || "Listen" }),
    h.message ? el("p", { class: h.mode === "direct" || h.mode === "native" ? "hnd-note" : "hnd-warn" }, rich(h.message)) : null,
    h.mode === "none" ? null : rowController({ id: null }, { id: null, label: h.key, flags: [], n: 1, samples: [h.key] },
      { dataset: h.dataset, version: h.version, key: h.key, role: h.role, ch: h.ch }).node,
  ];
  return el("div", { class: "hnd-cond-record" },
    el("p", { class: "hnd-rec" }, el("code", { text: rec.key }), " · ", el("code", { text: `${rec.dataset}@${rec.version.slice(0, 12)}` })),
    versionNote,
    recordDetails(r, null),
    player(how),
    how.alt ? player(how.alt) : null);
}

function kv(obj) {
  if (obj === null || obj === undefined) return null;
  if (typeof obj !== "object") return String(obj);
  if (Array.isArray(obj)) return obj.map((x) => (typeof x === "object" ? JSON.stringify(x) : String(x))).join(", ");
  return Object.entries(obj).map(([k, v]) => `${k}: ${typeof v === "object" ? JSON.stringify(v) : v}`).join("; ");
}

// Facet table with evidence, then the extras and the shaft-rate track (span: the loaded
// excerpt [start, end) on the recording clock, or null).
function recordDetails(r, span) {
  const facetRows = Object.entries(r.facets).map(([name, v]) => el("tr", {},
    el("th", { scope: "row", text: FILTER_LABELS[name] || name }),
    el("td", { class: v === "unknown" ? "hnd-cond-unknown" : v === "not_applicable" ? "hnd-cond-na" : "", text: valueLabel(name, v) }),
    el("td", {}, rich(r.evidence?.[name] ?? "no evidence recorded"))));
  const extras = [
    ["Rotors (hubs) / running", r.n_rotors !== undefined || r.n_active !== undefined ? `${r.n_rotors ?? "unknown"} / ${r.n_active ?? "unknown"}` : null],
    ["Supplied speed kind", kv(r.supplied_kind)],
    ["Nominal rotor speed", r.nominal_rps === undefined || r.nominal_rps === null ? null : [].concat(r.nominal_rps).map((v) => fmtRps(v)).join(", ")],
    ["Known shaft orders", kv(r.shaft_orders)],
    ["Motion by audio role", kv(r.role_motion)],
    ["Wind by audio role", kv(r.role_wind)],
    ["Audio roles", kv(r.roles)],
    ["Provenance", r.provenance_kind ? valueLabel("provenance_kind", r.provenance_kind) : null],
    ["Parent", kv(r.parent)],
    ["Quality notes", kv(r.quality)],
    ["Wind assessment", kv(r.wind_detail)],
    ["Selected for acoustic estimation", r.tach_candidate === undefined || r.tach_candidate === null ? null : r.tach_candidate ? "yes" : "no"],
    ["Signal measurements of the annotation pass", r.measure && Object.keys(r.measure).length ? kv(r.measure) : null],
    ["Sample as annotated", r.info ? kv(r.info) : null],
    ["Other annotation fields", r.extra && Object.keys(r.extra).length ? kv(r.extra) : null],
  ].filter(([, v]) => v !== null && v !== undefined && v !== "");
  return el("div", { class: "hnd-cond-details" },
    el("div", { class: "hnd-table-wrap" }, el("table", { class: "hnd-table hnd-cond-evidence" },
      el("thead", {}, el("tr", {}, ["Characteristic", "Value", "Evidence"].map((h) => el("th", { text: h })))),
      el("tbody", {}, facetRows))),
    extras.length ? el("dl", { class: "hnd-cond-extras" }, extras.map(([k, v]) => [el("dt", { text: k }), el("dd", {}, rich(v))])) : null,
    tachView(r.tach, span));
}

function tachView(t, span) {
  const head = el("h5", { class: "hnd-cond-h", text: "Acoustic shaft-rate estimate (rev/s)" });
  if (!t || !t.status) {
    return el("div", { class: "hnd-cond-tach" }, head, el("p", { class: "hnd-note", text: "No acoustic estimate is stored for this recording." }));
  }
  // A window the estimator did not accept counts as unresolved: its rates are not shown.
  const all = t.windows || [];
  const rejected = all.filter((w) => w.accepted === false).length;
  const windows = all.map((w) => (w.accepted === false ? { ...w, rates_rev_s: (w.rates_rev_s || []).map(() => null) } : w));
  const nRanks = windows.reduce((m, w) => Math.max(m, (w.rates_rev_s || []).length), 0);
  const physical = t.identity === "physical";
  // A physical track carries the source's rotor name (summary.rotor_ids) when given.
  const ids = Array.isArray(t.summary?.rotor_ids) ? t.summary.rotor_ids : [];
  const name = (k) => (physical ? (ids[k] !== undefined && ids[k] !== null ? String(ids[k]) : `rotor index ${k}`) : `rank ${k + 1}`);
  const lines = [
    `Status: ${valueLabel("tach_status", t.status)}${t.reason ? ` — ${t.reason}` : ""}.`,
    t.n_expected !== undefined && t.n_expected !== null ? `Expected shaft rates: ${t.n_expected}.` : null,
    t.tach_role ? `Measured on audio role \`${t.tach_role}\`; times are on the recording clock.` : null,
    physical
      ? `Each track is one physical rotor${ids.length ? ", named as the source names it" : " (rotor index as in the source)"}, so points of a track are joined across windows.`
      : "Rates are ranked in ascending order within each window (rank 1 = lowest resolved rate). A rank is not a rotor and ranks are not tracked from window to window, so the points are not joined.",
    rejected ? `${rejected} of ${all.length} windows were not accepted by the estimator and count as unresolved.` : null,
    t.summary && Object.keys(t.summary).length ? `Summary stored with the estimate: ${kv(t.summary)}.` : null,
  ].filter(Boolean);
  const out = el("div", { class: "hnd-cond-tach" }, head, lines.map((s) => el("p", { class: "hnd-note" }, rich(s))));
  if (!windows.length) return out;
  const whole = rankStats(windows, nRanks, -Infinity, Infinity);
  out.append(tachChart(windows, nRanks, name, span, physical));
  const rows = [];
  if (span) {
    const near = rankStats(windows, nRanks, span[0], span[1]);
    const nearest = near.n ? null : nearestWindow(windows, (span[0] + span[1]) / 2);
    const local = near.n ? near : nearest ? rankStats([nearest], nRanks, -Infinity, Infinity) : null;
    out.append(el("p", { class: "hnd-cond-near" }, near.n
      ? `Near this excerpt (${fmtS(span[0])} – ${fmtS(span[1])}): ${near.n} window${near.n === 1 ? "" : "s"} centred inside it.`
      : nearest
        ? `No window is centred inside this excerpt (${fmtS(span[0])} – ${fmtS(span[1])}); nearest window centred at ${fmtS(nearest.center_s)}.`
        : "No windows."));
    if (local) rows.push([near.n ? "Excerpt" : `Nearest window (centre ${fmtS(nearest.center_s)})`, local]);
  }
  rows.push(["Whole recording", whole]);
  out.append(el("div", { class: "hnd-table-wrap" }, el("table", { class: "hnd-table hnd-cond-ranks" },
    el("thead", {}, el("tr", {}, ["Span", ...Array.from({ length: nRanks }, (_x, k) => name(k))].map((h) => el("th", { text: h })))),
    el("tbody", {}, rows.map(([label, s]) => el("tr", {},
      el("th", { scope: "row", text: label }),
      s.ranks.map((q) => el("td", { text: q.resolved
        ? `${q.min === q.max ? fmtRps(q.min, 2) : `${fmtRps(q.min, 2)} – ${fmtRps(q.max, 2)}`} (${q.unc === null ? "no stated tolerance" : `±${q.unc.toFixed(2)}`}; ${q.resolved} of ${s.n} windows resolved)`
        : `unresolved in ${s.n} window${s.n === 1 ? "" : "s"}` }))))))));
  const uKind = t.summary?.uncertainty_kind ? ` (${String(t.summary.uncertainty_kind).replaceAll("_", " ")})` : "";
  out.append(el("p", { class: "hnd-note", text: `Ranges are the smallest and largest resolved rate of each ${physical ? "rotor" : "rank"} over the windows centred in the span. ± (and the chart's band or bars) is the largest tolerance the estimator reported among them${uKind}, not a calibrated standard deviation. Windows the estimator rejected and unresolved slots are left out, never filled.` }));
  return out;
}

function rankStats(windows, nRanks, a, b) {
  const ranks = Array.from({ length: nRanks }, () => ({ min: Infinity, max: -Infinity, unc: null, resolved: 0 }));
  let n = 0;
  windows.forEach((w) => {
    if (!(w.center_s >= a && w.center_s < b)) return;
    n += 1;
    (w.rates_rev_s || []).forEach((v, k) => {
      if (v === null || !Number.isFinite(v)) return;
      const q = ranks[k];
      q.min = Math.min(q.min, v);
      q.max = Math.max(q.max, v);
      const u = w.uncertainty_rev_s?.[k];
      if (Number.isFinite(u)) q.unc = Math.max(q.unc ?? 0, u);
      q.resolved += 1;
    });
  });
  return { n, ranks };
}

function nearestWindow(windows, t) {
  let best = null;
  windows.forEach((w) => {
    if (!best || Math.abs(w.center_s - t) < Math.abs(best.center_s - t)) best = w;
  });
  return best;
}

const SVG_NS = "http://www.w3.org/2000/svg";
function svg(tag, attrs = {}, ...children) {
  const node = document.createElementNS(SVG_NS, tag);
  Object.entries(attrs).forEach(([k, v]) => {
    if (v !== undefined && v !== null) node.setAttribute(k, String(v));
  });
  children.flat(Infinity).forEach((c) => {
    if (c !== null && c !== undefined && c !== false) node.append(c instanceof Node ? c : document.createTextNode(String(c)));
  });
  return node;
}

function niceTicks(lo, hi, n = 5) {
  const span = hi - lo;
  if (!(span > 0)) return [lo];
  const raw = span / n;
  const p = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 5, 10].map((m) => m * p).find((s) => s >= raw);
  const out = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + step * 1e-9; v += step) out.push(Number(v.toPrecision(12)));
  return out;
}

const RANK_COLOURS = ["#1971c2", "#e8590c", "#2f9e44", "#ae3ec9", "#c92a2a", "#0c8599", "#5c940d", "#862e9c"];

// Rate against recording time: a physical rotor's windows joined (broken at unresolved slots
// and gaps) with the stated uncertainty as a band; ranks as unjoined points with error bars;
// the loaded excerpt shaded.
function tachChart(windows, nRanks, name, span, physical) {
  const W = 760, H = 240, L = 58, R = 12, T = 10, B = 34;
  const ws = windows.filter((w) => Number.isFinite(w.center_s));
  let x0 = Math.min(...ws.map((w) => (Number.isFinite(w.start_s) ? w.start_s : w.center_s)));
  let x1 = Math.max(...ws.map((w) => (Number.isFinite(w.end_s) ? w.end_s : w.center_s)));
  if (span) {
    x0 = Math.min(x0, span[0]);
    x1 = Math.max(x1, span[1]);
  }
  if (!(x1 > x0)) {
    x0 -= 0.5;
    x1 += 0.5;
  }
  let y0 = Infinity, y1 = -Infinity;
  ws.forEach((w) => (w.rates_rev_s || []).forEach((v, k) => {
    if (!Number.isFinite(v)) return;
    const u = Number.isFinite(w.uncertainty_rev_s?.[k]) ? w.uncertainty_rev_s[k] : 0;
    y0 = Math.min(y0, v - u);
    y1 = Math.max(y1, v + u);
  }));
  if (!Number.isFinite(y0)) return el("p", { class: "hnd-note", text: "No window resolved any shaft rate." });
  const pad = Math.max((y1 - y0) * 0.08, 0.5);
  y0 -= pad;
  y1 += pad;
  const sx = (t) => L + ((t - x0) / (x1 - x0)) * (W - L - R);
  const sy = (v) => T + (1 - (v - y0) / (y1 - y0)) * (H - T - B);
  const steps = ws.slice(1).map((w, i) => w.center_s - ws[i].center_s).sort((a, b) => a - b);
  const gap = steps.length ? 3 * steps[Math.floor(steps.length / 2)] : Infinity;
  const parts = [];
  if (span) {
    const a = Math.max(x0, span[0]), b = Math.min(x1, span[1]);
    if (b > a) parts.push(svg("rect", { x: sx(a), y: T, width: Math.max(1, sx(b) - sx(a)), height: H - T - B, class: "hnd-chart-span" }));
  }
  niceTicks(y0, y1).forEach((v) => parts.push(
    svg("line", { x1: L, x2: W - R, y1: sy(v), y2: sy(v), class: "hnd-chart-grid" }),
    svg("text", { x: L - 6, y: sy(v) + 4, "text-anchor": "end", class: "hnd-chart-tick" }, String(v))));
  niceTicks(x0, x1, 6).forEach((t) => parts.push(
    svg("line", { x1: sx(t), x2: sx(t), y1: H - B, y2: H - B + 4, class: "hnd-chart-axis" }),
    svg("text", { x: sx(t), y: H - B + 16, "text-anchor": "middle", class: "hnd-chart-tick" }, String(t))));
  parts.push(
    svg("line", { x1: L, x2: W - R, y1: H - B, y2: H - B, class: "hnd-chart-axis" }),
    svg("line", { x1: L, x2: L, y1: T, y2: H - B, class: "hnd-chart-axis" }),
    svg("text", { x: (L + W - R) / 2, y: H - 4, "text-anchor": "middle", class: "hnd-chart-label" }, "recording time (s)"),
    svg("text", { x: 12, y: (T + H - B) / 2, "text-anchor": "middle", transform: `rotate(-90 12 ${(T + H - B) / 2})`, class: "hnd-chart-label" }, "rev/s"));
  for (let k = 0; k < nRanks; k += 1) {
    const colour = RANK_COLOURS[k % RANK_COLOURS.length];
    const segs = [];
    let cur = [];
    let prevT = null;
    ws.forEach((w) => {
      const v = w.rates_rev_s?.[k];
      if (!Number.isFinite(v) || (prevT !== null && w.center_s - prevT > gap)) {
        if (cur.length) segs.push(cur);
        cur = [];
      }
      if (Number.isFinite(v)) {
        const u = Number.isFinite(w.uncertainty_rev_s?.[k]) ? w.uncertainty_rev_s[k] : 0;
        cur.push([w.center_s, v, u]);
      }
      prevT = w.center_s;
    });
    if (cur.length) segs.push(cur);
    segs.forEach((s) => {
      if (physical && s.length > 1) {
        const band = [...s.map(([t, v, u]) => `${sx(t)},${sy(v + u)}`), ...s.slice().reverse().map(([t, v, u]) => `${sx(t)},${sy(v - u)}`)];
        parts.push(svg("polygon", { points: band.join(" "), fill: colour, "fill-opacity": 0.18, stroke: "none" }));
        parts.push(svg("polyline", { points: s.map(([t, v]) => `${sx(t)},${sy(v)}`).join(" "), fill: "none", stroke: colour, "stroke-width": 1.5 }));
      } else {
        // Ranks (or a lone window): each window's rate with its uncertainty, unjoined.
        s.forEach(([t, v, u]) => parts.push(svg("line", { x1: sx(t), x2: sx(t), y1: sy(v + u), y2: sy(v - u), stroke: colour, "stroke-width": 1.2, "stroke-opacity": 0.7 })));
      }
      if (!physical || ws.length <= 200) s.forEach(([t, v]) => parts.push(svg("circle", { cx: sx(t), cy: sy(v), r: physical ? 2.2 : 1.8, fill: colour })));
    });
  }
  const legend = el("p", { class: "hnd-chart-legend" }, Array.from({ length: nRanks }, (_x, k) =>
    el("span", {}, el("span", { class: "hnd-chart-swatch", style: `background:${RANK_COLOURS[k % RANK_COLOURS.length]}` }), name(k))),
  span ? el("span", {}, el("span", { class: "hnd-chart-swatch hnd-chart-swatch-span" }), "loaded excerpt") : null);
  return el("figure", { class: "hnd-chart" },
    svg("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Acoustic shaft-rate estimate against recording time" }, parts),
    legend);
}

// The annotation state of a loaded sample: its characteristics and the shaft-rate estimate
// near the excerpt, or why there is none ("not annotated for this version", ...).
function conditionsBlock(d, full) {
  const c = d.conditions;
  if (!c) return null;
  const head = el("h5", { class: "hnd-cond-h", text: "Recording conditions (annotation release)" });
  if (c.state !== "annotated") {
    return el("div", { class: "hnd-cond-sample" }, head, el("p", { class: "hnd-warn" }, rich(c.message)));
  }
  const r = c.record;
  const span = d.excerpt ? [d.excerpt.start_s, d.excerpt.start_s + d.excerpt.dur_s] : null;
  const roleNote = r.tach && r.tach.tach_role && d.role && r.tach.tach_role !== d.role
    ? el("p", { class: "hnd-warn" }, rich(`The shaft-rate estimate was measured on audio role \`${r.tach.tach_role}\`; this excerpt plays \`${d.role}\`. Both use the recording clock, but the roles are only as synchronous as the source states.`))
    : null;
  const details = recordDetails(r, span);
  return el("div", { class: "hnd-cond-sample" }, head,
    el("p", { class: "hnd-note" }, rich(c.message)),
    conditionChips(r.facets, r),
    roleNote,
    full
      ? el("details", { class: "hnd-meta" }, el("summary", { text: "Evidence and acoustic shaft-rate track" }), details)
      : tachView(r.tach, span));
}
