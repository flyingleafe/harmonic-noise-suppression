// The data are one Hann FFT, not the mean spectrum inset of the spectrogram.
const FFT_AXIS_EVENT = "hnd-fft-axis";
const FFT_DISCARD_EVENT = "hnd-fft-discard";
const decimal = (x) => Number(x.toFixed(9)).toString();
const clock = (x) => `${decimal(x)} s`;
const dbfs = (amplitude, fullScale) => amplitude > 0 ? 20 * Math.log10(amplitude / fullScale) : -Infinity;
const decibels = (x) => x === -Infinity ? "−∞" : x.toFixed(2);
const clamp = (x, lo, hi) => Math.min(hi, Math.max(lo, x));
const axis = () => document.documentElement.dataset.hndFreq === "linear" ? "linear" : "log";

export function updateSpectrumAxes(root) {
  root.querySelectorAll(".hnd-fft").forEach((panel) => panel.dispatchEvent(new Event(FFT_AXIS_EVENT)));
}

export function discardSpectra(root) {
  root.querySelectorAll(".hnd-fft").forEach((panel) => panel.dispatchEvent(new Event(FFT_DISCARD_EVENT)));
}

export function buildSpectrumInspector(d, track, index, { el, svg, niceTicks, fetchSpectrum, fmtInt }) {
  const start = d.t0_s ?? 0;
  const end = start + d.duration_s;
  const excerptEnd = d.excerpt.start_s + d.excerpt.dur_s;
  const nyquist = d.sr / 2;
  const identity = {
    dataset: d.dataset, version: d.version, key: d.key, role: d.role,
    ch: String(d.channel), track: String(index), rate: d.excerpt.rate,
  };
  const number = (cls, opts = {}) => el("input", { type: "number", step: "any", class: `hnd-num ${cls}`, ...opts });
  const button = (text, opts = {}) => el("button", { type: "button", class: "hnd-btn hnd-btn-small", ...opts }, text);
  const mode = el("select", { class: "hnd-fft-mode" },
    el("option", { value: "frame", text: "Time window" }),
    el("option", { value: "overall", text: "Whole recording" }));
  const center = number("hnd-fft-center", { min: decimal(start), max: decimal(end), required: true,
    value: decimal(clamp((d.excerpt.start_s + excerptEnd) / 2, start, end)) });
  const windowS = number("hnd-fft-window", { required: true, value: decimal(Math.min(d.duration_s, d.stft?.frame_s ?? 0.1)) });
  const fmin = number("hnd-fft-fmin", { min: "0", max: String(nyquist) });
  const fmax = number("hnd-fft-fmax", { min: "0", max: String(nyquist), placeholder: String(nyquist) });
  const prev = button("‹", { "aria-label": "Previous FFT window", title: "Step back by one window duration" });
  const next = button("›", { "aria-label": "Next FFT window", title: "Step forward by one window duration" });
  const zoomIn = button("Zoom in", { class: "hnd-btn hnd-btn-small hnd-fft-zoom-in", disabled: true,
    title: "Halve the band about the pinned peak or band midpoint" });
  const zoomOut = button("Zoom out", { class: "hnd-btn hnd-btn-small hnd-fft-zoom-out", disabled: true,
    title: "Double the band width" });
  const reset = button("Reset band", { class: "hnd-btn hnd-btn-small hnd-fft-reset" });
  const submit = button("Analyze window", { type: "submit", class: "hnd-btn hnd-btn-primary hnd-fft-submit" });
  const axisNote = el("span", { class: "hnd-fft-axis" });
  const wholeWarning = el("p", { class: "hnd-warn", hidden: true,
    text: `Reads the entire selected channel (${clock(start)} – ${clock(end)}), not just the excerpt. Long recordings can take time or exceed the analysis limit.` });
  const status = el("p", { class: "hnd-fft-status", role: "status" });
  const range = el("p", { class: "hnd-fft-range" });
  const view = el("div", { class: "hnd-fft-chart" });
  const peakReadout = el("p", { class: "hnd-fft-readout" });
  const peakAnnouncement = el("span", { class: "visually-hidden", role: "status" });
  const peakList = el("div", { class: "hnd-fft-peaks" });
  const chartNote = el("p", { class: "hnd-note", hidden: true,
    text: "Hover to read a displayed FFT bin; click a marked peak to pin it. Drag horizontally to zoom into weaker peaks, or enter a frequency band above. Arrow keys and Enter inspect and pin listed peaks." });
  const frameControls = el("div", { class: "hnd-fft-frame hnd-fft-controls" },
    prev, el("label", {}, "Center (s, recording time) ", center), next,
    el("label", {}, "Window (s) ", windowS),
    el("span", { class: "hnd-note", text: `Source clock: ${clock(start)} – ${clock(end)}.` }));
  const form = el("form", {}, el("fieldset", { class: "hnd-fft-fields" },
    el("legend", { text: `FFT settings for ${track.name}` }),
    el("div", { class: "hnd-fft-controls" }, el("label", {}, "Analysis ", mode), axisNote),
    frameControls, wholeWarning,
    el("div", { class: "hnd-fft-controls" },
      el("label", {}, "Low (Hz) ", fmin), el("label", {}, "High (Hz) ", fmax),
      reset, zoomIn, zoomOut, submit)));
  const panel = el("details", { class: "hnd-fft" }, el("summary", { text: "FFT spectrum" }),
    form, status, range, view, peakReadout, peakAnnouncement, chartNote, peakList);
  const markers = [];
  let running = null;
  let data = null;
  let pinnedHz = null;
  let renderChart = null;
  let chartWidth = 0;
  let suspended = false;
  const resize = new ResizeObserver(() => {
    if (!renderChart || !view.clientWidth) return;
    const width = Math.max(280, view.clientWidth);
    if (width !== chartWidth) {
      chartWidth = width;
      renderChart(width);
    }
  });

  const spec = el("div", { class: "hnd-spec" }, ["log", "linear"].map((scale) => {
    const image = el("img", { src: track[`spec_${scale}_url`], alt: `${track.name} spectrogram, ${scale === "log" ? "logarithmic" : "linear"} frequency axis`, loading: "lazy" });
    const container = el("div", { class: "hnd-spec-view", "data-freq-view": scale }, image);
    const extent = track.spec_axes_fraction?.[scale];
    if (!extent?.length) return container;
    // The server measured the actual plot box; neither the colorbar nor mean inset is interactive.
    const [x, y, w, h] = extent;
    const target = el("div", { class: "hnd-fft-spectrogram-target", "aria-hidden": "true",
      title: "Click to analyze a window centered at this recording time" });
    target.style.cssText = `left:${100 * x}%;top:${100 * y}%;width:${100 * w}%;height:${100 * h}%`;
    const marker = el("span", { class: "hnd-fft-time-marker", hidden: true });
    markers.push(marker);
    target.append(marker);
    target.addEventListener("click", (event) => {
      if (suspended) return;
      const bounds = target.getBoundingClientRect();
      const fraction = clamp((event.clientX - bounds.left) / bounds.width, 0, 1);
      panel.open = true;
      mode.value = "frame";
      center.value = decimal(clamp(d.excerpt.start_s + fraction * d.excerpt.dur_s, start, end));
      edited();
      form.requestSubmit();
    });
    container.append(target);
    return container;
  }));
  if (markers.length) spec.append(el("p", { class: "hnd-note", text: "Click the spectrogram’s time plot to analyze a window at that time." }));

  function syncControls() {
    const overall = mode.value === "overall";
    form.querySelector("fieldset").disabled = suspended;
    frameControls.hidden = overall;
    center.disabled = windowS.disabled = overall;
    prev.disabled = overall || !(center.valueAsNumber > Number(center.min));
    next.disabled = overall || !(center.valueAsNumber < Number(center.max));
    wholeWarning.hidden = !overall;
    submit.textContent = overall ? "Analyze whole channel" : "Analyze window";
    axisNote.textContent = `Frequency axis: ${axis() === "log" ? "logarithmic (no DC)" : "linear"} · page setting`;
    fmin.placeholder = axis() === "log" ? "First bin" : "0";
    reset.disabled = fmin.value === "" && fmax.value === "";
    zoomIn.disabled = !data || data.fmax - data.fmin <= 2 * data.df_hz;
    zoomOut.disabled = !data || (data.fmin <= (data.axis === "log" ? data.df_hz : 0) && data.fmax >= nyquist);
    const time = center.valueAsNumber;
    const fraction = (time - d.excerpt.start_s) / d.excerpt.dur_s;
    markers.forEach((marker) => {
      marker.hidden = suspended || overall || !(fraction >= 0 && fraction <= 1) || !panel.open;
      if (!marker.hidden) marker.style.left = `${100 * fraction}%`;
    });
  }

  function clear() {
    running?.abort();
    running = data = renderChart = null;
    resize.disconnect();
    range.textContent = peakReadout.textContent = peakAnnouncement.textContent = "";
    view.replaceChildren();
    peakList.replaceChildren();
    chartNote.hidden = true;
  }

  function setStatus(message, error = false) {
    status.textContent = message;
    status.classList.toggle("hnd-error", error);
  }

  function edited({ keepPin = false } = {}) {
    const changed = running || data;
    clear();
    if (!keepPin) pinnedHz = null;
    setStatus(changed ? "Settings changed. Analyze to update the spectrum." : "");
    syncControls();
  }

  async function request() {
    if (suspended || !panel.isConnected) return;
    const lo = fmin.value === "" ? 0 : fmin.valueAsNumber;
    const hi = fmax.value === "" ? nyquist : fmax.valueAsNumber;
    if (!(hi > lo)) {
      setStatus("High frequency must be greater than low frequency.", true);
      return;
    }
    if (mode.value === "frame" && !(windowS.valueAsNumber > 0)) {
      setStatus("Window duration must be greater than zero.", true);
      return;
    }
    clear();
    const query = new URLSearchParams({ ...identity, mode: mode.value, axis: axis(),
      points: String(clamp(Math.round(view.clientWidth || 720), 64, 1600)) });
    if (fmin.value !== "") query.set("fmin", fmin.value);
    if (fmax.value !== "") query.set("fmax", fmax.value);
    if (mode.value === "frame") {
      // Displayed clocks are rounded to nanoseconds; preserve exact source endpoints on submit.
      query.set("center", String(center.value === center.min ? start : center.value === center.max ? end : center.valueAsNumber));
      query.set("window_s", windowS.value);
    }
    const ctl = new AbortController();
    running = ctl;
    syncControls();
    setStatus(mode.value === "overall" ? "Analyzing the entire selected channel…" : "Analyzing the selected window…");
    try {
      const response = await fetchSpectrum(query, ctl.signal);
      if (running !== ctl || !panel.isConnected) return;
      data = response;
      show();
      setStatus("Spectrum ready.");
    } catch (error) {
      if (running !== ctl || !panel.isConnected) return;
      clear();
      setStatus(error.message.replace(/^GET .*? failed with HTTP /, "HTTP "), true);
    } finally {
      if (running === ctl) running = null;
      syncControls();
    }
  }

  function step(direction) {
    if (!center.reportValidity() || !windowS.reportValidity()) return;
    const duration = windowS.valueAsNumber;
    if (!(duration > 0)) {
      setStatus("Window duration must be greater than zero.", true);
      return;
    }
    center.value = decimal(clamp(center.valueAsNumber + direction * duration, start, end));
    edited();
    form.requestSubmit();
  }

  function zoom(factor) {
    if (!data) return;
    const log = data.axis === "log";
    const scale = log ? Math.log : (x) => x;
    const unscale = log ? Math.exp : (x) => x;
    const minHz = log ? data.df_hz : 0;
    const min = scale(minHz), max = scale(nyquist);
    const left = scale(data.fmin), right = scale(data.fmax);
    const pivot = pinnedHz === null ? (left + right) / 2 : scale(clamp(pinnedHz, data.fmin, data.fmax));
    const span = Math.min(max - min, (right - left) * factor);
    const low = clamp(pivot - span / 2, min, max - span);
    let lo = clamp(unscale(low), minHz, nyquist), hi = clamp(unscale(low + span), minHz, nyquist);
    // Avoid a band between bins when zoomed to the FFT resolution.
    if (hi - lo < 2 * data.df_hz) {
      lo = clamp(unscale(pivot) - data.df_hz, minHz, Math.max(minHz, nyquist - 2 * data.df_hz));
      hi = Math.min(nyquist, lo + 2 * data.df_hz);
    }
    fmin.value = lo <= minHz ? "" : String(lo);
    fmax.value = hi >= nyquist ? "" : String(hi);
    form.requestSubmit();
  }

  function show() {
    const result = data;
    const peaks = [...result.peaks].sort((a, b) => a.hz - b.hz);
    const levels = result.amplitude.map((a) => dbfs(a, result.full_scale));
    const peakLevels = peaks.map((p) => dbfs(p.amplitude, result.full_scale));
    let floor = Infinity, top = -Infinity;
    for (const values of [levels, peakLevels]) {
      for (const db of values) {
        if (Number.isFinite(db)) { floor = Math.min(floor, db); top = Math.max(top, db); }
      }
    }
    top = Number.isFinite(top) ? 10 * Math.ceil((top + 2) / 10) : 0;
    floor = Number.isFinite(floor) ? Math.min(top - 20, 10 * Math.floor(floor / 10)) : -120;
    const describe = (p) => `${decimal(p.hz)} Hz, ${decibels(dbfs(p.amplitude, result.full_scale))} dBFS`;
    range.textContent = `${result.mode === "overall" ? "Whole recording" : "Time window"} · recording clock [${clock(result.start_s)}, ${clock(result.end_s)}) · ` +
      `${fmtInt(result.samples)} analyzed samples at ${fmtInt(result.sr)} Hz · Hann FFT, N = ${fmtInt(result.n_fft)} · ` +
      `bin spacing ${decimal(result.df_hz)} Hz · displayed band ${decimal(result.fmin)}–${decimal(result.fmax)} Hz (${result.axis === "log" ? "logarithmic" : "linear"}) · ` +
      "amplitude before playback gain (dBFS).";
    chartNote.hidden = false;

    let pinned = peaks.findIndex((p) => p.hz === pinnedHz);
    let hovered = -1;
    let selection = null;
    function mark() {
      const selected = hovered !== -1 ? hovered : pinned;
      const chosen = peaks[selected];
      peakReadout.textContent = chosen ? `${selected === pinned ? "Pinned peak" : "Nearest listed peak"}: ${describe(chosen)}`
        : peaks.length ? "No peak pinned. The strongest local peaks in this band are listed below." : "No local peaks in the displayed band.";
      peakButtons.forEach((b, i) => b.setAttribute("aria-pressed", String(pinned === i)));
      selection?.(selected);
    }
    function pin(i) {
      pinned = pinned === i ? -1 : i;
      pinnedHz = peaks[pinned]?.hz ?? null;
      hovered = -1;
      mark();
      peakAnnouncement.textContent = peakReadout.textContent;
    }
    pinnedHz = peaks[pinned]?.hz ?? null;
    const peakButtons = peaks.map((p, i) => button(decimal(p.hz), {
      "aria-label": `Pin peak at ${describe(p)}`, onclick: () => pin(i),
    }));
    const ranked = peaks.map((p, index) => ({ ...p, index })).sort((a, b) => b.amplitude - a.amplitude);
    if (ranked.length) peakList.replaceChildren(el("table", { class: "hnd-table" },
      el("caption", { text: "Strongest local peaks in this band" }),
      el("thead", {}, el("tr", {}, el("th", { scope: "col", text: "Frequency (Hz)" }), el("th", { scope: "col", text: "Amplitude (dBFS)" }))),
      el("tbody", {}, ranked.map((p) => el("tr", {}, el("td", {}, peakButtons[p.index]),
        el("td", { class: "num", text: decibels(peakLevels[p.index]) }))))));

    renderChart = (width) => {
      const height = 245, left = 58, right = width - 22, topPad = 12, bottom = height - 43;
      const log = result.axis === "log";
      const scale = log ? Math.log10 : (x) => x;
      const lo = scale(result.fmin), hi = scale(result.fmax);
      const x = (f) => hi > lo ? left + (right - left) * (scale(f) - lo) / (hi - lo) : (left + right) / 2;
      const y = (db) => bottom - (bottom - topPad) * (Math.max(db, floor) - floor) / (top - floor);
      let ticks = niceTicks(result.fmin, result.fmax, width < 450 ? 3 : 6);
      if (log && hi - lo >= 1) {
        ticks = [];
        for (let k = Math.floor(lo); k <= hi; k++) {
          for (const m of hi - lo > 3 ? [1] : [1, 2, 5]) {
            const f = m * 10 ** k;
            if (f >= result.fmin && f <= result.fmax && (!ticks.length || x(f) - x(ticks.at(-1)) >= 37)) ticks.push(f);
          }
        }
      }
      const label = (f) => f >= 1000 ? `${Number((f / 1000).toPrecision(4))}k` : String(Number(f.toPrecision(4)));
      const coords = result.freq_hz.map((f, i) => [x(f), y(levels[i])]);
      const guide = svg("line", { class: "hnd-fft-guide", visibility: "hidden" });
      const dot = svg("circle", { r: 5, class: "hnd-fft-picked", visibility: "hidden" });
      const brush = svg("rect", { class: "hnd-fft-brush", y: topPad, height: bottom - topPad, visibility: "hidden" });
      const chart = svg("svg", { viewBox: `0 0 ${width} ${height}`, role: "group", tabindex: peaks.length ? 0 : null,
        "aria-label": `FFT amplitude vs ${log ? "logarithmic" : "linear"} frequency. Arrow keys inspect peaks; Enter pins a peak. Exact peak values are in the table.` },
        svg("rect", { x: left, y: topPad, width: right - left, height: bottom - topPad, class: "hnd-fft-plot-bg" }),
        niceTicks(floor, top, 5).map((db) => [
          svg("line", { x1: left, x2: right, y1: y(db), y2: y(db), class: "hnd-chart-grid" }),
          svg("text", { x: left - 6, y: y(db), "text-anchor": "end", "dominant-baseline": "middle", class: "hnd-chart-tick" }, db),
        ]),
        ticks.map((f) => [
          svg("line", { x1: x(f), x2: x(f), y1: topPad, y2: bottom + 4, class: "hnd-chart-grid" }),
          svg("text", { x: x(f), y: bottom + 16, "text-anchor": "middle", class: "hnd-chart-tick" }, label(f)),
        ]),
        svg("line", { x1: left, x2: right, y1: bottom, y2: bottom, class: "hnd-chart-axis" }),
        svg("line", { x1: left, x2: left, y1: topPad, y2: bottom, class: "hnd-chart-axis" }),
        svg("text", { x: (left + right) / 2, y: height - 7, "text-anchor": "middle", class: "hnd-chart-label" }, `Frequency (Hz, ${log ? "log" : "linear"})`),
        svg("text", { transform: `translate(13 ${(topPad + bottom) / 2}) rotate(-90)`, "text-anchor": "middle", class: "hnd-chart-label" }, "Amplitude (dBFS)"),
        coords.length === 1 ? svg("circle", { cx: coords[0][0], cy: coords[0][1], r: 2, class: "hnd-fft-peak" })
          : svg("polyline", { points: coords.map((p) => p.join(",")).join(" "), class: "hnd-fft-line" }),
        peaks.map((p, i) => svg("circle", { cx: x(p.hz), cy: y(peakLevels[i]), r: 2.6, class: "hnd-fft-peak" })),
        guide, dot, brush);
      selection = (index) => {
        guide.setAttribute("visibility", index < 0 ? "hidden" : "visible");
        dot.setAttribute("visibility", index < 0 ? "hidden" : "visible");
        if (index < 0) return;
        const px = x(peaks[index].hz);
        guide.setAttribute("x1", px);
        guide.setAttribute("x2", px);
        guide.setAttribute("y1", topPad);
        guide.setAttribute("y2", bottom);
        dot.setAttribute("cx", px);
        dot.setAttribute("cy", y(peakLevels[index]));
      };
      function position(event) {
        const matrix = chart.getScreenCTM();
        return matrix ? new DOMPoint(event.clientX, event.clientY).matrixTransform(matrix.inverse()) : null;
      }
      const inside = (p) => p && p.x >= left && p.x <= right && p.y >= topPad && p.y <= bottom;
      const frequency = (px) => {
        const v = lo + (clamp(px, left, right) - left) / (right - left) * (hi - lo);
        return log ? 10 ** v : v;
      };
      function nearest(p) {
        if (!inside(p)) return -1;
        let closest = -1, distance = Infinity;
        peaks.forEach((peak, i) => {
          const dx = Math.abs(x(peak.hz) - p.x);
          if (dx < distance) { closest = i; distance = dx; }
        });
        return distance <= 9 ? closest : -1;
      }
      let drag = null;
      chart.addEventListener("pointerdown", (event) => {
        const p = position(event);
        if (event.button !== 0 || !inside(p)) return;
        drag = { x: p.x, id: event.pointerId };
        chart.setPointerCapture(event.pointerId);
      });
      chart.addEventListener("pointermove", (event) => {
        const p = position(event);
        if (drag?.id === event.pointerId && p) {
          const edge = clamp(p.x, left, right);
          brush.setAttribute("x", Math.min(drag.x, edge));
          brush.setAttribute("width", Math.abs(edge - drag.x));
          brush.setAttribute("visibility", "visible");
          return;
        }
        hovered = nearest(p);
        mark();
        if (hovered < 0 && inside(p) && coords.length) {
          let a = 0, b = coords.length - 1;
          while (a < b) {
            const m = (a + b) >>> 1;
            if (coords[m][0] < p.x) a = m + 1; else b = m;
          }
          const i = a && p.x - coords[a - 1][0] < coords[a][0] - p.x ? a - 1 : a;
          peakReadout.textContent = `Displayed bin: ${decimal(result.freq_hz[i])} Hz, ${decibels(levels[i])} dBFS`;
        }
      });
      chart.addEventListener("pointerleave", () => { hovered = -1; mark(); });
      chart.addEventListener("pointercancel", () => { drag = null; brush.setAttribute("visibility", "hidden"); });
      chart.addEventListener("pointerup", (event) => {
        if (drag?.id !== event.pointerId) return;
        const p = position(event), from = drag.x;
        drag = null;
        brush.setAttribute("visibility", "hidden");
        if (!p) return;
        const to = clamp(p.x, left, right);
        if (Math.abs(to - from) >= 7) {
          const a = frequency(Math.min(from, to)), b = frequency(Math.max(from, to));
          if (b - a < result.df_hz) return;
          fmin.value = String(Math.max(result.fmin, a));
          fmax.value = String(Math.min(result.fmax, b));
          form.requestSubmit();
        } else {
          const i = nearest(p);
          if (i >= 0) pin(i);
        }
      });
      chart.addEventListener("keydown", (event) => {
        if (!peaks.length) return;
        const index = hovered !== -1 ? hovered : pinned;
        if (event.key === "ArrowLeft" || event.key === "ArrowRight") {
          hovered = index < 0 ? (event.key === "ArrowLeft" ? peaks.length - 1 : 0)
            : clamp(index + (event.key === "ArrowLeft" ? -1 : 1), 0, peaks.length - 1);
          mark();
          peakAnnouncement.textContent = peakReadout.textContent;
        } else if (event.key === "Enter" || event.key === " ") {
          pin(index < 0 ? 0 : index);
        } else return;
        event.preventDefault();
      });
      const retainFocus = view.contains(document.activeElement);
      view.replaceChildren(chart);
      if (retainFocus) chart.focus({ preventScroll: true });
      mark();
    };
    chartWidth = Math.max(280, view.clientWidth);
    renderChart(chartWidth);
    resize.observe(view);
  }

  form.addEventListener("submit", (event) => { event.preventDefault(); request(); });
  mode.addEventListener("change", () => edited());
  for (const input of [center, windowS]) input.addEventListener("input", () => edited());
  for (const input of [fmin, fmax]) input.addEventListener("input", () => edited({ keepPin: true }));
  prev.addEventListener("click", () => step(-1));
  next.addEventListener("click", () => step(1));
  zoomIn.addEventListener("click", () => zoom(0.5));
  zoomOut.addEventListener("click", () => zoom(2));
  reset.addEventListener("click", () => {
    const active = running || data;
    fmin.value = fmax.value = "";
    edited({ keepPin: true });
    if (active) form.requestSubmit();
  });
  panel.addEventListener("toggle", syncControls);
  panel.addEventListener(FFT_AXIS_EVENT, () => {
    if (suspended) { syncControls(); return; }
    const active = running || data;
    edited({ keepPin: true });
    if (active) form.requestSubmit();
  });
  const suspend = (value) => {
    if (suspended === value) return;
    suspended = value;
    clear();
    pinnedHz = null;
    setStatus(value ? "Waiting for the sample to load…" : "");
    syncControls();
  };
  panel.addEventListener(FFT_DISCARD_EVENT, () => suspend(true));
  syncControls();
  return { panel, spec, suspend };
}
