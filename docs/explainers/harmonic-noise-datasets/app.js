// Harmonic-noise dataset browser: browser side.
// Served by docs/explainers/harmonic-noise-datasets/server.py at /app.js; the Quarto page's
// OJS boot cell imports this module and mounts the node returned by mountBrowser().
// Every decode, resample, spectrogram and WAV is made by the backend on request; this module
// only lists what the backend reports and asks for one sample at a time.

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

function fmtS(v) {
  return `${Number(v.toFixed(3))} s`;
}

function fmtHz(v) {
  return v >= 1000 ? `${Number((v / 1000).toPrecision(5))} kHz` : `${Number(v.toPrecision(5))} Hz`;
}

class ApiError extends Error {}

async function api(path) {
  let resp;
  try {
    resp = await fetch(path, { cache: "no-store", headers: { Accept: "application/json" } });
  } catch (err) {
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
  });
  const rateSel = el("select", { id: "hnd-rate" },
    el("option", { value: "native", text: "Native" }),
    el("option", { value: "16k", text: "16 kHz (as fed to the models)" }));
  rateSel.addEventListener("change", () => {
    state.rate = rateSel.value;
    // Loaded rows follow the new rate, keeping their excerpt and channel.
    [...state.loadedRows].forEach((row) => row.reload());
  });
  const progress = el("span", { class: "hnd-progress", role: "status", "aria-live": "polite" });
  app.append(
    el("div", { class: "hnd-controls" },
      el("label", {}, "Spectrogram frequency axis ", freqSel),
      el("label", {}, "Sample rate ", rateSel),
      progress)
  );
  if (!styleOk) app.append(el("p", { class: "hnd-error", role: "alert", text: "Warning: /style.css failed to load; layout is unstyled." }));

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
  return ds + (extra.length ? `. ${extra.join("; ")}.` : ".");
}

function factsBlock(d) {
  if (d.error) return el("p", { class: "hnd-error", text: `${d.name}: manifest not readable (${d.error})` });
  const rows = [
    ["dload version", el("code", { text: d.version.slice(0, 12) })],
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

function rowController(e, r) {
  let pick = 0;
  let last = null; // last successful response
  let busy = false;

  const status = el("span", { class: "hnd-row-status", role: "status", "aria-live": "polite" });
  const loadBtn = el("button", { type: "button", class: "hnd-btn hnd-btn-primary" }, "Load");
  const result = el("div", { class: "hnd-result" });

  let selector;
  if (Array.isArray(r.samples)) {
    const sel = el("select", { "aria-label": `Sample of ${r.label}` },
      r.samples.map((label, k) => el("option", { value: String(k), text: label })));
    sel.addEventListener("change", () => {
      pick = Number(sel.value);
      if (last) load(false);
    });
    selector = r.n > 1 ? sel : el("span", { class: "hnd-one", text: r.samples[0] });
  } else {
    const num = el("input", { type: "number", min: "1", max: String(r.n), step: "1", value: "1", class: "hnd-num", "aria-label": "Sample number" });
    const set = (k) => {
      pick = ((k % r.n) + r.n) % r.n;
      num.value = String(pick + 1);
      if (last) load(false);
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

  const node = el("div", { class: "hnd-row" },
    el("div", { class: "hnd-row-head" },
      el("span", { class: "hnd-row-label", text: r.label }),
      r.flags.map((f) => el("span", { class: "hnd-flag", text: f })),
      el("span", { class: "hnd-row-n", text: `${fmtInt(r.n)} sample${r.n === 1 ? "" : "s"}` })),
    r.note ? el("p", { class: "hnd-row-note" }, rich(r.note)) : null,
    el("div", { class: "hnd-row-controls" }, selector, loadBtn, status),
    result);

  // Excerpt controls, created on first load.
  const startIn = el("input", { type: "number", min: "0", step: "0.1", class: "hnd-num" });
  const durIn = el("input", { type: "number", min: "0.01", max: String(MAX_DUR_S), step: "0.5", class: "hnd-num" });
  const chIn = el("input", { type: "number", min: "0", step: "1", value: "0", class: "hnd-num hnd-num-small" });
  const reloadBtn = el("button", { type: "button", class: "hnd-btn" }, "Reload");

  async function load(fresh, viaAll = false) {
    if (busy) return;
    busy = true;
    loadBtn.disabled = true;
    reloadBtn.disabled = true;
    status.textContent = viaAll ? "queued…" : "loading…";
    const params = new URLSearchParams({ entry: e.id, row: r.id, pick: String(pick), rate: state.rate });
    if (!fresh && last) {
      if (startIn.value !== "") params.set("start", startIn.value);
      if (durIn.value !== "") params.set("dur", durIn.value);
      if (chIn.value !== "") params.set("ch", chIn.value);
      // A different sample starts from the default excerpt and channel.
      if (last.key_pick !== pick) {
        params.delete("start");
        params.delete("dur");
        params.delete("ch");
      }
    }
    try {
      const data = await limited(() => {
        status.textContent = "loading…";
        return api(`/api/sample?${params}`);
      });
      data.key_pick = pick;
      last = data;
      showResult(data);
      state.loadedRows.add(controller);
      status.textContent = data.cached ? "from cache" : `${data.elapsed_s.toFixed(1)} s`;
    } catch (err) {
      status.textContent = "";
      status.append(el("span", { class: "hnd-error", text: err.message }));
    } finally {
      busy = false;
      loadBtn.disabled = false;
      reloadBtn.disabled = false;
    }
  }

  function showResult(d) {
    startIn.value = String(Number(d.excerpt.start_s.toFixed(3)));
    durIn.value = String(Number(d.excerpt.dur_s.toFixed(3)));
    chIn.max = String(d.channels - 1);
    chIn.value = String(d.channel);
    const recInfo = [
      el("code", { text: d.key }),
      ` · `, el("code", { text: `${d.dataset}@${d.version.slice(0, 12)}` }),
      ` · native ${fmtHz(d.native_sr)}`,
      ` · ${d.channels} channel${d.channels === 1 ? "" : "s"}`,
      ` · recording ${fmtS(d.duration_s)}`,
    ];
    const excerptInfo = `Excerpt ${fmtS(d.excerpt.start_s)} – ${fmtS(d.excerpt.start_s + d.excerpt.dur_s)} of the recording, channel ${d.channel}, played and shown at ${fmtHz(d.sr)}` +
      ` · colour scale ${fmtDb(d.colour_range_db[0])} to ${fmtDb(d.colour_range_db[1])} dB re full scale²`;
    const tracks = el("div", { class: d.tracks.length > 1 ? "hnd-tracks hnd-tracks-multi" : "hnd-tracks" },
      d.tracks.map((t) => el("figure", { class: "hnd-track" },
        el("figcaption", { text: t.name }),
        el("div", { class: "hnd-spec" },
          el("img", { src: t.spec_log_url, alt: `${t.name} spectrogram, logarithmic frequency axis`, "data-freq-view": "log", loading: "lazy" }),
          el("img", { src: t.spec_linear_url, alt: `${t.name} spectrogram, linear frequency axis`, "data-freq-view": "linear", loading: "lazy" })),
        el("div", { class: "hnd-player" },
          el("audio", { controls: true, preload: "none", src: t.audio_url }),
          el("span", { class: "hnd-levels", text: `peak ${fmtDb(t.peak_dbfs)} dBFS · RMS ${fmtDb(t.rms_dbfs)} dBFS (before gain) · gain ${fmtSigned(t.gain_db)} dB` })))));
    const metaBits = [];
    if (d.meta_line) metaBits.push(el("p", { class: "hnd-meta-line", text: d.meta_line }));
    if (d.description) metaBits.push(el("p", { class: "hnd-desc" }, el("strong", { text: "Description: " }), d.description));
    d.notes.forEach((n) => metaBits.push(el("p", { class: "hnd-warn", text: n })));
    const metaJson = d.meta ? el("details", { class: "hnd-meta" },
      el("summary", { text: "All metadata of this sample" }),
      el("pre", {}, el("code", { text: JSON.stringify(d.meta, null, 2) }))) : null;
    result.replaceChildren(
      el("p", { class: "hnd-rec" }, recInfo),
      el("p", { class: "hnd-excerpt" }, excerptInfo),
      ...metaBits,
      tracks,
      el("div", { class: "hnd-excerpt-controls" },
        el("label", {}, "Start (s) ", startIn),
        el("label", {}, `Length (s, at most ${MAX_DUR_S}) `, durIn),
        el("label", {}, `Channel (0–${d.channels - 1}) `, chIn),
        reloadBtn),
      metaJson);
  }

  loadBtn.addEventListener("click", () => load(true));
  reloadBtn.addEventListener("click", () => load(false));
  const controller = {
    node,
    load: (viaAll) => load(true, viaAll),
    reload: () => load(false),
  };
  return controller;
}
