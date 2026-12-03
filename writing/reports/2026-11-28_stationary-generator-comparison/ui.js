/* Browser widgets: all numbers and curves are read from reviewed artifacts. */
(() => {
  const SVG = "http://www.w3.org/2000/svg";
  const names = {
    ours_matched: "v4 · matched", ours_coherent: "v4 · coherent",
    ours_deployed: "v4 · deployed DREGON", yang2025: "Yang · integer periods",
    yang2025_phase: "Yang · phase carry", lee2026_gp: "Lee GP · white residual",
    lee2026_gp_colored: "Lee GP · coloured residual", doerfler2026_eone: "EONE · RPS adapter",
    doerfler2026_ptr: "PTR", doerfler2026_hpn: "HPN", renault2023_piano: "DDSP-Piano"
  };
  const short = {
    ours_matched: "v4", ours_coherent: "v4 coh.", ours_deployed: "v4 dep.",
    yang2025: "Yang int.", yang2025_phase: "Yang carry", lee2026_gp: "Lee white", lee2026_gp_colored: "Lee col.",
    doerfler2026_eone: "EONE", doerfler2026_ptr: "PTR", doerfler2026_hpn: "HPN",
    renault2023_piano: "Piano"
  };
  const colors = {recorded: "#222c3b", matched: "#006aa0", a: "#ba4200", b: "#7853a4"};
  const dashed = {recorded: "", matched: "9 4", a: "", b: "2 4"};
  const local = "http://127.0.0.1:8778";
  const num = (v, digits = 2) => v == null ? "—" : Number(v).toFixed(digits);
  const signed = v => v == null ? "—" : `${v > 0 ? "+" : ""}${num(v)}`;
  const percent = v => v == null ? "—" : v > 0 && v < .001 ? "<0.1%" : `${num(100 * v, 1)}%`;
  const stress = v => v == null ? "—" : v < 0.001 ? "<0.001" : num(v, 3);
  const fmtBand = v => `${v[0]}–${v[1].toLocaleString("en-US")} Hz`;
  const n = (tag, text, className) => {
    const e = document.createElement(tag);
    if (text != null) e.textContent = text;
    if (className) e.className = className;
    return e;
  };
  const s = (tag, attrs = {}, text) => {
    const e = document.createElementNS(SVG, tag);
    for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
    if (text != null) e.textContent = text;
    return e;
  };
  const plotWindow = svg => {
    const wrap = n("div", null, "stationary-chart-window");
    wrap.append(svg);
    return wrap;
  };
  const box = (...children) => {const e = n("div", null, "stationary-box"); e.append(...children.filter(Boolean)); return e;};
  const paragraph = (text, cls) => n("p", text, cls);
  const code = text => n("code", text);
  const join = (...children) => {const e = n("span"); e.append(...children); return e;};
  const details = (label, ...children) => {
    const e = n("details", null, "stationary-details");
    e.append(n("summary", label), ...children.filter(Boolean));
    return e;
  };
  const table = (heads, rows, caption, cls = "") => {
    const wrap = n("div", null, "stationary-table");
    const t = n("table", null, cls);
    const head = t.createTHead().insertRow();
    if (caption) t.createCaption().textContent = caption;
    for (const value of heads) {
      const h = n("th", value); h.scope = "col"; head.append(h);
    }
    const body = t.createTBody();
    for (const row of rows) {
      const tr = body.insertRow();
      row.forEach((value, i) => {
        const cell = n(i ? "td" : "th");
        if (!i) cell.scope = "row";
        cell.append(value == null ? "—" : value);
        tr.append(cell);
      });
    }
    wrap.append(t);
    return wrap;
  };
  const labels = data => Object.fromEntries(data.atlas.airframes.map(a => [a.id, a]));
  const label = (data, rig) => labels(data)[rig]?.label ?? rig;
  const methods = data => [...data.primary, ...data.secondary];
  const coverage = (data, rig, id) => data.coverage.find(r => r.rig === rig && r.method === id);
  const unavailable = (data, rig, method, clip) => data.exclusions.filter(r => r.rig === rig && r.method === method && (clip == null || r.id === clip));
  const coverageLabel = c => c ? `${c.n_scored}/${c.n_expected} · ${c.status}` : "Not in scope";
  const holdoutDisplay = (data, rig, clip) => {
    const dates = `${num(clip.start_s, 2)}–${num(clip.end_s, 2)} s`;
    const row = data.rig[rig];
    const d = clip.n_samples / clip.sr;
    return box(n("h3", `${label(data, rig)} · ${dates}`, "stationary-card-title"),
      paragraph(`${clip.dataset} · setting ${clip.setting} · ${num(d)} s · ${clip.n_mics} mic${clip.n_mics === 1 ? "" : "s"} · ${clip.n_sources} supplied ${clip.n_sources === 1 ? "track" : "tracks"} · native metric ${fmtBand(clip.band_hz)}`),
      join("Original: ", code(clip.key)),
      row.model_qualification && paragraph(row.model_qualification, "stationary-muted"));
  };

  function spectrograms(data, rig, clip, a, b) {
    const display = data.spectrograms;
    const grid = display?.clips[rig]?.[clip.id];
    if (!grid) return paragraph("No spectrogram is available for this excerpt. The PSD and ⅓-octave views remain available.", "stationary-notice");

    const {f_min, f_max, db_min, db_max, times_s, freqs_hz, linear_rows, images} = grid;
    const knee = display.frequency_linear_to_hz;
    const scoreFloor = clip.band_hz[0];
    const linearFraction = linear_rows / freqs_hz.length;
    const heightFraction = hz => hz <= knee
      ? linearFraction * (hz - f_min) / (knee - f_min)
      : linearFraction + (1 - linearFraction) * Math.log(hz / knee) / Math.log(f_max / knee);
    const duration = clip.n_samples / clip.sr;
    const hop = display.hop / display.sr;
    const left = (times_s[0] - hop / 2) / duration;
    const right = (times_s.at(-1) + hop / 2) / duration;
    const minStep = duration / 4;
    const scale = 10 ** Math.floor(Math.log10(minStep));
    const step = [1, 2, 2.5, 5, 10].map(v => v * scale).find(v => v >= minStep);
    const timeTicks = [0];
    for (let t = step; t < duration * .88; t += step) timeTicks.push(t);
    timeTicks.push(duration);
    const freqTicks = [f_min, ...new Set([scoreFloor, 250, knee,
      ...[1000, 2000, 4000].filter(v => v < f_max / 1.16)]), f_max].sort((a, b) => a - b);
    const timeLabel = v => Number(num(v, 3)).toString();
    const frequencyLabel = v => v.toLocaleString("en-US");
    const band = `${frequencyLabel(f_min)}–${frequencyLabel(f_max)} Hz`;
    const bounds = `${num(db_min, 1)} to ${num(db_max, 1)} dBFS/Hz`;

    const legend = n("div", null, "spectrogram-legend");
    const gradient = n("div", null, "spectrogram-gradient");
    gradient.setAttribute("aria-hidden", "true");
    gradient.style.backgroundImage = `linear-gradient(to right, ${display.palette.join(", ")})`;
    legend.append(n("strong", "Shared power density scale (dBFS/Hz)"), gradient,
      join(n("span", `≤ ${num(db_min, 1)}`), n("span", `≥ ${num(db_max, 1)}`)));

    const panels = n("div", null, "spectrogram-panels");
    for (const method of new Set(["real", "ours_matched", a, b].filter(Boolean))) {
      const title = method === "real" ? "Recorded" : names[method];
      const panel = n("figure", null, "spectrogram-panel");
      panel.append(n("figcaption", title));
      if (!images[method]) {
        const scored = method === "real" || clip.methods[method];
        const reason = scored ? "No spectrogram image was published for this excerpt."
          : unavailable(data, rig, method, clip.id)[0]?.reason ?? "Outside method scope for this excerpt.";
        panel.append(paragraph(reason, "stationary-notice"));
      } else {
        const axes = n("div", null, "spectrogram-axes");
        const frame = n("div", null, "spectrogram-frame");
        const image = n("img");
        image.alt = `${title} spectrogram. Time 0 to ${timeLabel(duration)} seconds after clip start; frequency ${band}, linear to ${knee} Hz and logarithmic above; shared scale ${bounds}.`;
        image.style.left = `${100 * left}%`;
        image.style.width = `${100 * (right - left)}%`;
        image.decoding = "async";
        image.src = images[method];
        const divider = n("span", null, "spectrogram-band-divider");
        divider.style.bottom = `${100 * heightFraction(scoreFloor)}%`;
        divider.setAttribute("aria-hidden", "true");
        frame.append(image, divider);
        axes.append(frame);
        const tick = (text, cls, side, fraction) => {
          const mark = n("span", text, cls);
          mark.style[side] = `${100 * fraction}%`;
          mark.setAttribute("aria-hidden", "true");
          if (side === "left" && (fraction === 0 || fraction === 1)) mark.dataset.edge = fraction === 0 ? "start" : "end";
          axes.append(mark);
        };
        for (const t of timeTicks) tick(timeLabel(t), "spectrogram-time-tick", "left", t / duration);
        for (const f of freqTicks) tick(frequencyLabel(f), "spectrogram-freq-tick", "bottom", heightFraction(f));
        const x = n("span", "Time from clip start (s)", "spectrogram-time-label");
        const y = n("span", "Frequency (Hz)", "spectrogram-freq-label");
        for (const axis of [x, y]) axis.setAttribute("aria-hidden", "true");
        axes.append(x, y);
        panel.append(axes);
      }
      panels.append(panel);
    }
    const ms = samples => num(1000 * samples / display.sr, 0);
    return box(legend,
      paragraph(`Displayed ${band}, linear to ${knee} Hz and logarithmic above. The dashed line marks ${scoreFloor} Hz, the lower LSD boundary. The same ${num(db_max - db_min, 0)} dB colour scale applies to every panel: its upper limit is ${display.processing.color_headroom_db} dB above the recording’s ${display.processing.color_reference_percentile}th percentile. Values outside the scale saturate.`, "stationary-muted"),
      panels,
      paragraph(`${ms(display.n_fft)} ms Hann windows · ${ms(display.hop)} ms between frame centres · ${clip.n_mics === 1 ? "single-microphone power density" : `equal mean of ${clip.n_mics} microphones in linear power before conversion to dB`}. Hatched margins mark times with no plotted frame, not silence. Colour bounds can change between excerpts. The raster previews contain no phase or waveform data.`, "stationary-muted"));
  }

  function spectra(clip, a, b, band, view) {
    const use = [...new Set([a, b])].filter(key => key != null && key !== "ours_matched" && clip.methods[key]);
    const [f, recorded] = clip.recorded;
    const ySeries = view === "psd" ? [
      ["Recorded", "recorded", f, recorded], [names.ours_matched, "matched", f, clip.methods.ours_matched.psd],
      ...use.map(key => [names[key], key === a ? "a" : "b", f, clip.methods[key].psd])
    ] : [[names.ours_matched, "matched", clip.methods.ours_matched.third_centres, clip.methods.ours_matched.third_delta],
      ...use.map(key => [names[key], key === a ? "a" : "b", clip.methods[key].third_centres, clip.methods[key].third_delta])];
    let [xlo, xhi] = clip.band_hz;
    if (band === "common" && view === "psd") xhi = 3600;
    const all = view === "psd" ? [recorded, ...Object.values(clip.methods).map(r => r.psd)].flat()
      : [0, ...Object.values(clip.methods).flatMap(r => r.third_delta)];
    const ystep = Math.max(5, 5 * Math.ceil((Math.max(...all) - Math.min(...all)) / 40));
    const ylo = Math.floor(Math.min(...all) / ystep) * ystep, yhi = Math.ceil(Math.max(...all) / ystep) * ystep;
    const W = 820, H = 350, L = 70, R = 798, T = 22, B = 292;
    const x = v => L + (R - L) * Math.log(v / xlo) / Math.log(xhi / xlo);
    const y = v => B - (B - T) * (v - ylo) / (yhi - ylo || 1);
    const svg = s("svg", {viewBox: `0 0 ${W} ${H}`, class: "stationary-chart", role: "img", tabindex: 0,
      "aria-label": `${view === "psd" ? "Power spectra" : "Third-octave error"} for ${clip.id}. Arrow keys read the next frequency.`});
    const ticks = [125, 250, 500, 1000, 2000, ...(xhi > 4000 ? [4000] : []), xhi];
    for (const hz of ticks) {
      const u = x(hz);
      svg.append(s("line", {x1: u, x2: u, y1: T, y2: B, class: "chart-grid"}),
        s("text", {x: u, y: B + 20, "text-anchor": "middle"}, hz.toLocaleString("en-US")));
    }
    for (let tick = ylo; tick <= yhi; tick += ystep) {
      const p = y(tick);
      svg.append(s("line", {x1: L, x2: R, y1: p, y2: p, class: tick === 0 && view !== "psd" ? "chart-zero" : "chart-grid"}),
        s("text", {x: L - 9, y: p + 4, "text-anchor": "end"}, tick));
    }
    if (view === "psd" && xhi > 3600) {
      svg.append(s("line", {x1: x(3600), x2: x(3600), y1: T, y2: B, stroke: "#65758a", "stroke-dasharray": "3 4"}),
        s("text", {x: x(3600) - 5, y: T - 6, "text-anchor": "end", class: "chart-note"}, "3,600 Hz common limit"));
    }
    svg.append(s("rect", {x: L, y: T, width: R - L, height: B - T, class: "chart-frame"}),
      s("text", {x: (L + R) / 2, y: H - 10, "text-anchor": "middle"}, "Frequency (Hz, log scale)"),
      s("text", {transform: `translate(22 ${(T + B) / 2}) rotate(-90)`, "text-anchor": "middle"},
        view === "psd" ? "Mic-mean PSD (dBFS/Hz)" : "Native band error (dB)"));
    const entries = ySeries.map(([title, style, freq, db]) => [title, style,
      freq.flatMap((hz, i) => hz <= xhi ? [[hz, db[i]]] : [])]);
    for (const [, style, points] of entries) {
      svg.append(s("path", {d: points.map(([hz, val], i) => `${i ? "L" : "M"}${x(hz).toFixed(2)},${y(val).toFixed(2)}`).join(" "),
        fill: "none", stroke: colors[style], "stroke-width": style === "recorded" ? 2.7 : 2.2,
        "stroke-dasharray": dashed[style], "stroke-linejoin": "round", "stroke-linecap": "round"}));
      if (view !== "psd") for (const [hz, val] of points) svg.append(s("circle", {cx: x(hz), cy: y(val), r: 3, fill: colors[style]}));
    }
    const guide = s("line", {y1: T, y2: B, stroke: "#536475", "stroke-width": 1.1, visibility: "hidden"});
    svg.append(guide);
    const freq = entries[0][2].map(p => p[0]);
    const read = n("output", "Hover over the plot, or focus it and use ← / →.", "chart-readout");
    let selected = 0;
    const show = i => {
      selected = i;
      guide.setAttribute("visibility", "visible");
      guide.setAttribute("x1", x(freq[i])); guide.setAttribute("x2", x(freq[i]));
      read.textContent = `${num(freq[i], 0)} Hz  ·  ${entries.map(([title, , series]) => `${title}: ${num(series[i]?.[1], 1)}`).join("  /  ")} ${view === "psd" ? "dBFS/Hz" : "dB"}`;
    };
    svg.addEventListener("pointermove", e => {
      const p = new DOMPoint(e.clientX, e.clientY).matrixTransform(svg.getScreenCTM().inverse());
      const i = freq.findIndex((value, j) => j === freq.length - 1 || (x(value) + x(freq[j + 1])) / 2 >= p.x);
      show(i);
    });
    svg.addEventListener("keydown", e => {
      if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
        e.preventDefault(); show(Math.max(0, Math.min(freq.length - 1, selected + (e.key === "ArrowRight" ? 1 : -1))));
      }
    });
    const legend = n("ul", null, "stationary-legend");
    for (const [name, style] of entries) {
      const item = n("li");
      const line = s("svg", {viewBox: "0 0 31 12", width: 31, height: 12, "aria-hidden": "true"});
      line.append(s("line", {x1: 1, x2: 30, y1: 6, y2: 6, stroke: colors[style], "stroke-width": 2.65, "stroke-dasharray": dashed[style]}));
      item.append(line, name); legend.append(item);
    }
    return box(legend, plotWindow(svg), read, paragraph(view === "psd"
      ? `Plotted ${fmtBand([xlo, xhi])}. Curves use the scored audio’s linear power averaged across microphones and logarithmic display bins, then converted to dB. Changing models does not rescale the y-axis for this clip.`
      : "Complete native one-third-octave bands only. Displayed values are signed generated-minus-recorded level differences averaged over microphones. The metric table averages absolute errors before microphone averaging.", "stationary-muted"));
  }

  function clipScores(data, rig, clip, a, b) {
    const values = [...new Set(["ours_matched", a, b])].filter(Boolean);
    const ref = clip.methods.ours_matched;
    const rows = values.map(method => {
      const v = clip.methods[method];
      const status = v ? "Paired draw" : (unavailable(data, rig, method, clip.id)[0]?.reason ?? "Outside method scope");
      return [names[method], num(v?.lsd_db), v && signed(v.lsd_db - ref.lsd_db), num(v?.common3600_lsd_db),
        num(v?.third_octave_mae_db), signed(v?.signed_level_db), status];
    });
    const p = details("Selected excerpt and score receipts",
      table(["Reference field", "Value"], [["Clip", code(clip.id)], ["dload parent", code(clip.parent_version)],
        ["Role", clip.role], ["Samples at 16 kHz", clip.n_samples.toLocaleString("en-US")],
        ["Staged split SHA-256", code(clip.manifest_sha256)], ["Reference PCM SHA-256", code(clip.pcm_sha256)],
        ["Rate-knots SHA-256", code(clip.rates_sha256)]]),
      ...values.map(method => {
        const v = clip.methods[method];
        const rows = v ? [["Score receipt", code(v.receipt)], ["Fit SHA-256", code(v.fit_sha256)],
          ["Prediction SHA-256", code(v.pred_sha256)], ["Native prediction receipt SHA-256", v.pred_receipt_sha256 && code(v.pred_receipt_sha256)],
          ["Geometry eligibility", v.geometry]] : unavailable(data, rig, method, clip.id).map(r => [r.reason, code(r.evidence)]);
        return details(names[method], table(["Binding / reason", "Value / evidence"], rows));
      }));
    return box(table(["Generator", "Native LSD · dB", "Δ vs v4 · dB", "Common LSD · dB", "⅓-octave MAE · dB", "Signed level · dB", "Outcome"], rows), p);
  }

  function training(data, rig, method) {
    const row = data.rig[rig], train = row.train, test = row.test;
    const info = row.method_fit[method];
    const sizes = table(["Support", "Excerpts", "Originals", "Settings", "Audio seconds"],
      [["Offered fit supports", train.windows, train.originals, train.settings, num(train.seconds)],
      ["Expected validation supports", test.windows, test.originals, test.settings, num(test.seconds)]]);
    const train_note = paragraph(train.shared_originals.length
      ? `${train.shared_originals.length} original acquisition${train.shared_originals.length === 1 ? "" : "s"} supply both fit and validation intervals; the scored PCM windows do not overlap.`
      : "Fit and validation original keys differ in the staged protocol.", "stationary-muted");
    const f = info ? [
      ["Native fit receipt or payload", code(info.path)], ["Native fit status", info.status], ["Original staged windows", info.staged_windows],
      ["Staged windows with fitted frame coverage", info.used_windows], ["Unique covered audio seconds", info.used_s == null ? null : num(info.used_s)],
      ["Window exposure seconds before repeats", info.exposure_s == null ? null : num(info.exposure_s)], ["Native windows", info.windows],
      ["Candidate native windows", info.candidate_windows], ["Native minimum seconds", info.shortest_s == null ? null : num(info.shortest_s, 4)],
      ["Actual framing seconds", info.piece_s == null ? null : num(info.piece_s, 4)], ["Geometry eligibility", info.geometry],
      ["Optimizer updates", info.updates == null ? null : `${Array.isArray(info.updates) ? info.updates.join(" / ") : info.updates} (${info.update_unit})`],
      ["Reason", info.reason]
    ].filter(r => r[1] != null) : [];
    const laws = Object.entries(row.speed_laws).map(([key, v]) => [code(key), v.estimated ? num(v.value, 3) : "Held, not estimated", v.status]);
    const model = table(["v4 speed term", "Fitted value", "Evidence status"], laws);
    return box(n("h3", `${label(data, rig)} · support and fit exposure`, "stationary-card-title"), sizes, train_note,
      paragraph(`${row.active_physical_rotors} active physical rotor${row.active_physical_rotors === 1 ? "" : "s"}, ${row.modeled_sources} modelled ${row.modeled_sources === 1 ? "source" : "sources"}, ${row.microphones} microphone${row.microphones === 1 ? "" : "s"}. Durations are not multiplied by channels.`),
      ...row.limitations.map(t => paragraph(t, "stationary-muted")),
      n("h4", names[method], "stationary-card-title"),
      info && paragraph(info.description, "stationary-muted"),
      f.length ? table(["Native fit field", "Value"], f) : paragraph("No native fit exposure is published for this cell; see the coverage ledger."),
      details("v4 bank parameters and staged fit provenance", model, paragraph(row.rotor_correspondence),
        join("Staged fit supports: ", code(train.path)), n("br"), join("Bank rig: ", code(`results/stationary_all/bank/${row.payload}`)), n("br"),
        join("Bank validation receipt: ", code(`results/${row.validation_receipt}`)),
        rig === "dregon" && paragraph("This bank parameter block is historical; it is not the matched DREGON refit.", "stationary-muted")));
  }

  function supportOverview(data) {
    const fields = row => [row.windows, row.originals, row.settings, num(row.seconds)].join(" / ");
    return details("Support counts for every arrangement",
      table(["Arrangement", "Fit: excerpts / originals / settings / seconds", "Validation: excerpts / originals / settings / seconds", "Microphones"],
        data.configurations.map(id => [label(data, id), fields(data.rig[id].train), fields(data.rig[id].test), data.rig[id].microphones])));
  }

  function rigScores(data, rig, a, b) {
    return table(["Generator", "Scored / expected", "Originals / settings", "Native LSD · dB", "Paired v4 · dB", "Δ vs v4 · dB", "Common LSD · dB", "⅓-octave MAE · dB", "Signed level · dB"],
      methods(data).map(id => {
        const v = data.by_drone.find(r => r.rig === rig && r.method === id);
        const name = n(id === a || id === b ? "strong" : "span", names[id]);
        const flag = v?.sensitivity_only ? n("span", " · sensitivity", "stationary-muted") : "";
        return [join(name, flag), coverageLabel(coverage(data, rig, id)), v && `${v.n_recordings} / ${v.n_settings}`,
          num(v?.lsd_db), num(v?.paired_ours_lsd_db), signed(v?.excess_lsd_db), num(v?.common3600_lsd_db),
          num(v?.third_octave_mae_db), signed(v?.signed_level_db)];
      }), `${label(data, rig)} · method-specific held-out coverage and exact paired v4 reference`, "stationary-numeric");
  }

  function coverageTable(data) {
    const ids = methods(data);
    const rows = data.configurations.map(rig => [label(data, rig), ...ids.map(method => {
      const c = coverage(data, rig, method);
      const v = n("span", c ? `${c.n_scored}/${c.n_expected}${c.sensitivity_only ? "*" : ""}` : "N/A", `coverage-${c?.status ?? "scope"}`);
      v.title = `${names[method]}: ${coverageLabel(c)}${c?.geometry_tier ? ` · ${c.geometry_tier}` : ""}${c?.reasons ? ` — ${c.reasons}` : ""}`;
      v.setAttribute("aria-label", v.title);
      return v;
    })]);
    return table(["Configuration", ...ids.map(m => short[m])], rows, "Scored / expected clips · green = complete, amber = partial, grey = absent · * geometry-sensitive", "stationary-matrix");
  }

  function exclusionTable(data, rig) {
    const rows = data.exclusions.filter(e => e.rig === rig);
    return rows.length ? table(["Generator", "Excerpt", "Reason", "Canonical evidence"],
      rows.map(e => [names[e.method], code(e.id), e.reason, code(e.evidence)]), `${label(data, rig)} · unscored cells; no imputation`) :
      paragraph(`${label(data, rig)} · no unexpected missing method/clip cells. Out-of-scope arms are not failures.`);
  }

  function paired(data) {
    const keyed = Object.fromEntries(data.paired_full_rig_macro.map(x => [x.method, x]));
    return table(["Generator", "Full airframes", "Native LSD · dB", "Same-airframe v4 · dB", "Δ vs v4 · dB", "Common LSD · dB", "Exact airframes"],
      methods(data).map(id => {
        const r = keyed[id];
        return [names[id], r?.n_full_rigs ?? 0, num(r?.mean_lsd_db), num(r?.paired_ours_db), signed(r?.mean_excess_lsd_db),
          num(r?.mean_common3600_lsd_db), r?.full_rigs.split(",").map(g => label(data, g)).join(", ")];
      }), "Each row uses its own denominator; do not compare method rows as a leaderboard.", "stationary-numeric");
  }

  function strictCohort(data) {
    const rows = data.common_complete_primary_macro;
    if (!rows.length) return paragraph("No airframe has complete, geometry-eligible coverage for every primary method. Do not construct an all-method ranking from unmatched rows.", "stationary-notice");
    const ids = rows[0].rigs.split(",");
    const nClips = ids.reduce((total, rig) => total + data.clips[rig].length, 0);
    const chosen = [...rows].sort((a, b) => a.lsd_db - b.lsd_db);
    const bestCommon = [...rows].sort((a, b) => a.common3600_lsd_db - b.common3600_lsd_db)[0];
    return box(paragraph(`${ids.length} airframes · ${nClips} paired excerpts per method: ${ids.map(id => label(data, id)).join(", ")}.`, "stationary-stats"),
      paragraph(`On this cohort alone, ${names[chosen[0].method]} had the lowest native-band LSD (${num(chosen[0].lsd_db)} dB); ${names[bestCommon.method]} had the lowest common-band LSD (${num(bestCommon.common3600_lsd_db)} dB).`),
      table(["Primary generator", "Native LSD · dB", "125–3,600 Hz LSD · dB", "Native ⅓-octave MAE · dB"],
        chosen.map(r => [names[r.method], num(r.lsd_db), num(r.common3600_lsd_db), num(r.third_octave_mae_db)]),
        "Sorted by native LSD, only on the fixed common-complete airframes", "stationary-numeric"));
  }

  function identicalCohort(data, a, b) {
    if (!a || !b || a === b) return paragraph("Choose two distinct primary generators.");
    const full = (id, m) => data.by_drone.find(r => r.rig === id && r.method === m && r.status === "complete");
    const pairedRows = data.rigs.flatMap(id => {
      const u = full(id, a), v = full(id, b);
      return u && v ? [{id, u, v}] : [];
    });
    if (!pairedRows.length) return paragraph("No shared fully scored airframe. Partial coverage is not substituted.");
    const avg = f => pairedRows.reduce((s, r) => s + f(r), 0) / pairedRows.length;
    return box(paragraph(`${pairedRows.length} shared complete airframe${pairedRows.length === 1 ? "" : "s"}. This is a descriptive coverage intersection, not the stricter geometry-screened panel.`),
      table(["Airframe", `${short[a]} native · dB`, `${short[b]} native · dB`, "A − B · dB", `${short[a]} common · dB`, `${short[b]} common · dB`],
        [...pairedRows.map(({id, u, v}) => [label(data, id), num(u.lsd_db), num(v.lsd_db), signed(u.lsd_db - v.lsd_db), num(u.common3600_lsd_db), num(v.common3600_lsd_db)]),
          ["Equal-airframe mean", num(avg(r => r.u.lsd_db)), num(avg(r => r.v.lsd_db)), signed(avg(r => r.u.lsd_db - r.v.lsd_db)), num(avg(r => r.u.common3600_lsd_db)), num(avg(r => r.v.common3600_lsd_db))]]));
  }

  function distance(block, a, b) {
    const ia = block.included.indexOf(a), ib = block.included.indexOf(b);
    if (a === b) return 0;
    if (ia < 0 || ib < 0) return block.mds.supplemental.distances_to_fit[Math.max(ia, ib)];
    return block.mds.distances[ia][ib];
  }
  const flatDist = (p, q) => Math.hypot(p.x - q.x, p.y - q.y);
  function map(data, block, anchor) {
    const m = block.mds, g = block.gaussian, ids = Object.keys(m.points), labs = labels(data);
    const W = 742, H = 380, L = 48, R = 714, T = 31, B = 326;
    const xs = ids.map(id => m.points[id].x), ys = ids.map(id => m.points[id].y);
    const step = Math.min((R - L) / (Math.max(...xs) - Math.min(...xs) + 1.4), (B - T) / (Math.max(...ys) - Math.min(...ys) + 1.4));
    const xm = (Math.max(...xs) + Math.min(...xs)) / 2, ym = (Math.max(...ys) + Math.min(...ys)) / 2;
    const x = v => (L + R) / 2 + step * (v - xm), y = v => (T + B) / 2 - step * (v - ym);
    const svg = s("svg", {viewBox: `0 0 ${W} ${H}`, class: "stationary-chart atlas-chart", role: "group",
      "aria-label": `${block.title}. Focus a labelled point to read its distance from ${labs[anchor].label}.`});
    const tick = step > 42 ? 1 : step > 24 ? 2 : 4;
    for (let v = Math.ceil((xm - (R-L)/2/step) / tick) * tick; x(v) <= R; v += tick) {
      svg.append(s("line", {x1: x(v), x2: x(v), y1: T, y2: B, class: "chart-grid"}),
        s("text", {x: x(v), y: B + 18, "text-anchor": "middle"}, v));
    }
    for (let v = Math.ceil((ym - (B-T)/2/step) / tick) * tick; y(v) >= T; v += tick) {
      svg.append(s("line", {x1: L, x2: R, y1: y(v), y2: y(v), class: "chart-grid"}),
        s("text", {x: L - 6, y: y(v) + 4, "text-anchor": "end"}, v));
    }
    svg.append(s("rect", {x: L, y: T, width: R-L, height: B-T, class: "chart-frame"}),
      s("text", {x: (L+R)/2, y: H-10, "text-anchor": "middle"}, "MDS 1 · within-block coordinates"),
      s("text", {transform: `translate(17 ${(T+B)/2}) rotate(-90)`, "text-anchor": "middle"}, "MDS 2"));
    const source = m.points[anchor];
    const connector = s("line", {x1: x(source.x), x2: x(source.x), y1: y(source.y), y2: y(source.y),
      stroke: "#4c6177", "stroke-dasharray": "4 3"});
    svg.append(connector);
    const markReadout = n("output", null, "chart-readout");
    const markerCoords = ids.map(id => [x(m.points[id].x), y(m.points[id].y)]);
    const rects = markerCoords.map(([cx, cy]) => [cx - 8, cy - 8, cx + 8, cy + 8]);
    const textFor = id => {
      const p = m.points[id];
      return `${labs[id].label}${p.in_fit ? "" : " (supplement)"} · from ${labs[anchor].label}: ` +
        `${num(distance(block, anchor, id), 3)} in feature space / ${num(flatDist(source, p), 3)} in the plane · relative RMS distance error ${stress(m.relative_rms_distance_error)} · Kruskal Stress-1 ${stress(m.kruskal_stress_1)}`;
    };
    const show = id => {
      const p = m.points[id];
      connector.setAttribute("x2", x(p.x)); connector.setAttribute("y2", y(p.y));
      markReadout.textContent = textFor(id);
    };
    for (const [i, id] of ids.entries()) {
      const p = m.points[id], row = labs[id];
      const [cx, cy] = markerCoords[i];
      const el = s("g", {tabindex: 0, role: "img", "aria-label": textFor(id), class: "atlas-marker"});
      el.append(s("title", {}, textFor(id)));
      if (id === anchor) el.append(s("circle", {cx, cy, r: 12, fill: "none", stroke: "#142435", "stroke-width": 1.6}));
      if (p.in_fit) el.append(s("circle", {cx, cy, r: 6.3, fill: row.color, stroke: "#203447", "stroke-width": 1}));
      else el.append(s("path", {d: `M${cx},${cy-8} L${cx+8},${cy} L${cx},${cy+8} L${cx-8},${cy} Z`, stroke: "#974275", fill: "white", "stroke-width": 2}));
      const w = 6.9 * row.label.length + 5;
      const opts = [[cx+10, cy+4], [cx-w-10, cy+4], [cx-w/2, cy-10], [cx-w/2, cy+19], [cx+11, cy-8], [cx-w-11, cy-8], [cx+11, cy+16], [cx-w-11, cy+16]];
      const overlaps = ([a,b,c,d]) => rects.some(([e,f,g,h]) => a<g && c>e && b<h && d>f);
      const [tx, ty] = opts.find(([u,v]) => u >= L && u+w <= R && v >= T+11 && v <= B && !overlaps([u,v-11,u+w,v+2])) ?? opts[2];
      rects.push([tx,ty-11,tx+w,ty+2]);
      if (Math.abs(ty-cy) > 8) el.append(s("line", {x1: cx, y1: cy, x2: Math.max(tx, Math.min(tx+w, cx)), y2: ty - 4, stroke: "#708094", "stroke-width": .7}));
      el.append(s("text", {x: tx, y: ty, class: "atlas-label"}, row.label));
      el.addEventListener("pointerenter", () => show(id));
      el.addEventListener("focus", () => show(id));
      svg.append(el);
    }
    show(anchor);
    const rows = ids.filter(id => id !== anchor).map(id => [labs[id].label, distance(block, anchor, id), flatDist(source, m.points[id]), m.points[id].in_fit]);
    rows.sort((a,b) => a[1]-b[1]);
    const compressed = m.strongest_pair_contractions?.[0];
    return box(paragraph(`${g.n}/${data.rigs.length} fitted airframes · ${g.p} varying features · effective dimension ${m.dimension} · ${percent(m.cumulative_2d_variance)} retained in 2D · relative RMS distance error ${stress(m.relative_rms_distance_error)} · Kruskal Stress-1 ${stress(m.kruskal_stress_1)}`, "stationary-stats"),
      plotWindow(svg), markReadout, paragraph("○ fitted airframe · ◇ projected AGH motor-4 arrangement (when present) · ring marks the selected reference", "stationary-muted"),
      m.dimension <= 2 && paragraph(m.rank_caveat, "stationary-muted"),
      compressed && m.dimension > 2 && paragraph(`Largest proportional contraction: ${compressed.rigs.map(id => labs[id].label).join(" / ")} · ${num(compressed.full_distance, 3)} in feature space → ${num(compressed.mds_distance, 3)} in the plane (${percent(compressed.mds_to_full_ratio)} retained).`, "stationary-muted"),
      details(`Distances from ${labs[anchor].label}`, table(["Airframe / arrangement", "Feature distance", "2D distance", "Participation"],
        rows.map(([id, d, xy, fit]) => [id, num(d, 3), num(xy, 3), fit ? "In fit" : "Projected only"])),
        m.supplemental && paragraph(`AGH motor-4 out-of-plane residual norm: ${num(m.supplemental.outside_plane_residual_norm, 3)} in standardized coordinates.`)));
  }

  function features(data, family, b, covKind) {
    if (!b) return box(paragraph(family.reason), join("Atlas receipt: ", code(family.path)));
    const used = b.included.map(id => label(data, id)).join(", ") || "none";
    const desc = paragraph(b.description);
    const omitted = Object.entries(b.omitted).map(([id, reason]) => [label(data, id), reason]);
    const nativeCols = b.native_columns ?? b.columns;
    const nativeValues = table(["Airframe / arrangement", ...nativeCols],
      Object.entries(b.native_rows).map(([id, values]) => [label(data, id), ...values.map(v => num(v, 4))]), "Native feature rows before standardization");
    const inspect = [desc, paragraph(`Included in the airframe fit: ${used}.`),
      family.reason && paragraph(family.reason, "stationary-muted"),
      omitted.length ? details(`${omitted.length} exclusions · airframes and reasons`, table(["Airframe or supplement", "Evidence gate"], omitted)) : paragraph("No exclusions in this block."),
      Object.keys(b.native_rows).length ? details("Native feature rows", nativeValues) : null];
    if (b.status !== "fit") return box(...inspect, paragraph(b.status, "stationary-notice"), join("Atlas receipt: ", code(family.path)));
    const g = b.gaussian;
    const means = table(["Fitted feature", "Native mean", "Native SD (divisor n)"], b.columns.map((c, i) => [code(c), num(g.mean[i], 4), num(g.mle_sd[i], 4)]));
    const fields = {regularized: "standardized_cov", empirical: "empirical_standardized_cov", native: "native_cov"};
    const titles = {regularized: "Shrinkage covariance (standardized)", empirical: "Empirical covariance (standardized)", native: "Shrinkage covariance (native units)"};
    const covariance = table(["Feature #", ...b.columns.map((_, i) => `${i+1}`)], g[fields[covKind]].map((row, i) => [`${i+1}`, ...row.map(v => num(v, 3))]), titles[covKind]);
    const loo = b.sensitivity.leave_one_airframe_out.map(r => [label(data, r.left_out), num(r.standardized_distance_shape_relative_error, 4), r.dimensions_dropped.join(", ") || "—"]);
    const eigen = table(["Fixed λ", "Standardized covariance eigenvalues (descending)"], g.covariance_sensitivity.map(v => [v.shrinkage, v.standardized_eigenvalues.map(x => num(x, 3)).join(" · ")]));
    return box(...inspect, paragraph(`Oracle-approximating shrinkage λ = ${num(g.oas_shrinkage, 3)}; target variance τ = ${num(g.target_standardized_variance, 3)}.${b.constant_columns.length ? ` Dropped constant terms: ${b.constant_columns.join(", ")}.` : ""}`),
      means, covariance,
      details("Sensitivity to feature scaling and small cohort",
        paragraph(`Unscaled-versus-standardized relative distance-shape change after one rescale: ${num(b.sensitivity.unscaled_distance_shape_relative_error, 4)}. Raw columns may have different units; this is diagnostic only.`),
        eigen, table(["Omitted once", "Relative change of retained distances", "Dropped features"], loo)),
      join("Atlas receipt: ", code(family.path)));
  }

  function v4Sensitivities(data) {
    const {definitions, sensitivities, families} = data.atlas;
    const title = Object.fromEntries(families.v4.blocks.map(b => [b.key, b.title]));
    const rows = Object.entries(sensitivities).flatMap(([change, fields]) => Object.entries(fields).map(([key, v]) => [
      change, title[key], v.shared_airframes.map(a => label(data, a)).join(", "), v.pair_count,
      num(v.distance_shape_relative_error, 3), num(v.distance_pearson_r, 3)
    ]));
    return details("v4 feature support and sensitivity to the fitted representation",
      paragraph(`Native floor knots: ${definitions.native_floor_knots_hz.join(", ")} Hz. Moving-floor band edges: ${definitions.floor_edges_hz.join(", ")} Hz. Supported BPF multiples: ${definitions.bpf_multiples.join(", ")}.`),
      paragraph("Change the common frequency support, put the confounded receive-level coordinate back, or replace historical DREGON by the matched fit. These comparisons use complete shared-airframe distances after one scale adjustment, not a rotation of the MDS axes."),
      table(["Sensitivity", "Block", "Shared cohort", "Pairs", "Relative distance change", "Distance Pearson r"], rows));
  }

  function bpfPairs(data) {
    const atlas = data.atlas;
    if (!atlas.pairs.length) return paragraph("No homologous BPF panel pair has three common complete airframes.");
    const title = Object.fromEntries(Object.values(atlas.families).flatMap(f => f.blocks.map(b => [b.key, b.title])));
    return table(["Parameter block A", "Parameter block B", "Exact shared airframes", "Pairs", "Distance Pearson r"],
      atlas.pairs.map(p => [title[p.block_a], title[p.block_b], p.shared_airframes.map(a => label(data, a)).join(", "), p.pair_count, num(p.distance_pearson_r, 3)]));
  }

  async function privateManifest() {
    if (location.origin !== local) return null;
    try {
      const response = await fetch("/audition-manifest.json", {cache: "no-store", mode: "same-origin"});
      return response.ok ? await response.json() : null;
    } catch {
      return null;
    }
  }
  function audition(manifest, rig, clip, a, b) {
    if (!manifest) return paragraph("Private playback is not available from this copy. Audio is not embedded; the original served page on the study workstation provides allowed previews.", "stationary-notice");
    const row = manifest[rig];
    if (row?.id !== clip.id) return paragraph(row ? `No authorized preview for this interval. Choose the illustrated first excerpt (${row.id}) for this rig.`
      : "No authorized preview for this rig.", "stationary-notice");
    const players = n("div", null, "audition-grid");
    for (const key of new Set(["real", "ours_matched", a, b])) {
      if (!key) continue;
      const item = row.methods[key], title = key === "real" ? "Recorded" : names[key];
      const card = n("div", null, "audition-card");
      card.append(n("strong", title));
      if (!item) card.append(paragraph(rig === "kuleuven" && key === "real" ? "Speech-sensitive recording withheld."
        : "No authorized preview for this clip/method.", "stationary-muted"));
      else {
        const player = n("audio");
        player.controls = true;
        player.preload = "none";
        player.src = item.url;
        player.setAttribute("aria-label", `${title} first microphone preview`);
        player.addEventListener("play", () => {
          for (const other of players.querySelectorAll("audio")) if (other !== player) other.pause();
        });
        card.append(paragraph(`${num(item.duration_s)} s · first microphone`, "stationary-muted"), player);
      }
      players.append(card);
    }
    return players;
  }

  const replace = (id, content) => document.getElementById(id).replaceChildren(content);
  const options = (select, choices, selected = "") => {
    select.replaceChildren(...choices.map(([value, title]) => new Option(title, value)));
    if (choices.some(([value]) => value === selected)) select.value = selected;
  };
  function picker(parent, field, title, choices, selected) {
    const label = n("label");
    label.htmlFor = field;
    const select = n("select");
    select.id = field;
    options(select, choices, selected);
    label.append(n("span", title), select);
    document.getElementById(parent).append(label);
    return select;
  }

  function initialize(data) {
    const firstMethod = "yang2025_phase";
    const all = methods(data).map(id => [id, names[id]]);
    replace("campaign-counts", box(paragraph(`${data.rigs.length} distinct airframes · ${data.n_reference} exact excerpts across ${data.configurations.length} arrangements · ${data.n_scored} scored generator–excerpt cells`, "stationary-stats"),
      paragraph(`${data.verified_native_outcomes} audited baseline method–arrangement outcomes: ${data.trained_method_configurations} trained configurations backed by ${data.verified_native_fits} distinct fitted checkpoints. Shared variants do not count twice as fitted checkpoints.`, "stationary-muted")));
    replace("training-overview", supportOverview(data));
    replace("coverage-grid", coverageTable(data));
    replace("strict-cohort", strictCohort(data));
    replace("paired-results", paired(data));
    replace("bpf-pairs", bpfPairs(data));
    replace("v4-sensitivities", v4Sensitivities(data));

    const controls = "spectral-controls";
    const linkedRig = new URLSearchParams(location.search).get("rig");
    const initialRig = data.configurations.includes(linkedRig) ? linkedRig : "avq";
    const rig = picker(controls, "rig-choice", "Arrangement", data.configurations.map(id => [id, label(data, id)]), initialRig);
    const clip = picker(controls, "clip-choice", "Validation excerpt", []);
    const genA = picker(controls, "generator-a", "Generator A", all, "lee2026_gp_colored");
    const genB = picker(controls, "generator-b", "Generator B", [["", "None"], ...all], "doerfler2026_eone");
    const view = picker(controls, "spectral-view", "View", [["spectrogram", "Spectrograms (time × frequency)"], ["psd", "Power spectral density"], ["third", "Signed ⅓-octave difference"]]);
    const band = picker(controls, "spectral-band", "Display band (PSD only)", [["native", "Rig's native metric band"], ["common", "Common band (125–3,600 Hz)"]]);
    const target = () => data.clips[rig.value].find(row => row.id === clip.value);
    const showPlot = () => {
      band.disabled = view.value !== "psd";
      const current = target();
      replace("spectral-plot", view.value === "spectrogram"
        ? spectrograms(data, rig.value, current, genA.value, genB.value)
        : spectra(current, genA.value, genB.value, band.value, view.value));
    };
    let previews = null;
    const listen = () => replace("audition-players", audition(previews, rig.value, target(), genA.value, genB.value));
    const showScores = () => {
      showPlot();
      replace("clip-scores", clipScores(data, rig.value, target(), genA.value, genB.value));
      listen();
    };
    const showFit = () => {
      replace("training-exposure", training(data, rig.value, genA.value));
      replace("rig-scores", rigScores(data, rig.value, genA.value, genB.value));
    };
    const showRig = () => {
      options(clip, data.clips[rig.value].map(c => [c.id, `${c.setting} · ${num(c.start_s)}–${num(c.end_s)} s · ${c.id}`]));
      replace("clip-intro", holdoutDisplay(data, rig.value, target()));
      replace("coverage-exclusions", exclusionTable(data, rig.value));
      showScores();
      showFit();
    };
    rig.addEventListener("change", showRig);
    clip.addEventListener("change", () => {
      replace("clip-intro", holdoutDisplay(data, rig.value, target()));
      showScores();
    });
    for (const method of [genA, genB]) method.addEventListener("change", () => {showScores(); showFit();});
    for (const mode of [view, band]) mode.addEventListener("change", showPlot);
    showRig();
    privateManifest().then(rows => { if (rows) {previews = rows; listen();} });

    const pairChoices = data.primary.map(id => [id, names[id]]);
    const a = picker("pair-controls", "pair-method-a", "Method A", pairChoices, "ours_matched");
    const b = picker("pair-controls", "pair-method-b", "Method B", pairChoices, firstMethod);
    const showPair = () => replace("pair-comparison", identicalCohort(data, a.value, b.value));
    for (const method of [a, b]) method.addEventListener("change", showPair);
    showPair();

    const atlas = "atlas-controls";
    const families = data.atlas.families;
    const family = picker(atlas, "atlas-family", "Parameter family", Object.entries(families).map(([id, f]) => [id, f.title]));
    const block = picker(atlas, "atlas-block", "Feature block", []);
    const anchor = picker(atlas, "atlas-anchor", "Distance from", []);
    const kind = picker("covariance-controls", "covariance-kind", "Covariance", [
      ["regularized", "Shrinkage, standardized"], ["empirical", "Empirical, standardized"], ["native", "Shrinkage, native units"]]);
    const chosen = () => families[family.value].blocks.find(row => row.key === block.value);
    const showMap = () => {
      const f = chosen();
      replace("parameter-map", f?.mds ? map(data, f, anchor.value) : paragraph(f?.status ?? "This family has no comparable fitted coordinate block.", "stationary-notice"));
    };
    const showFeatures = () => replace("atlas-features", features(data, families[family.value], chosen(), kind.value));
    const showBlock = () => {
      const f = chosen(), keep = anchor.value;
      anchor.disabled = kind.disabled = !f?.mds;
      options(anchor, f?.mds ? Object.keys(f.mds.points).map(id => [id, label(data, id)]) : [["", "No fitted map"]], keep);
      showMap();
      showFeatures();
    };
    const showFamily = () => {
      const blocks = families[family.value].blocks;
      block.disabled = !blocks.length;
      options(block, blocks.length ? blocks.map(f => [f.key, f.title]) : [["", "No comparable block"]]);
      showBlock();
    };
    family.addEventListener("change", showFamily);
    block.addEventListener("change", showBlock);
    anchor.addEventListener("change", showMap);
    kind.addEventListener("change", showFeatures);
    showFamily();
  }

  const start = () => initialize(JSON.parse(document.getElementById("stationary-data").textContent));
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", start, {once: true});
  else start();
})();
