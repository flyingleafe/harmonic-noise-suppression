/* Two-panel gallery. Supply JSON either by a same-origin data-gallery-src, or
 * in the script named by data-gallery (a key if data-gallery-source names a
 * shared script). Clips list the recording, default comparison and alternatives,
 * optional common axes/scale, and relative audio paths or approved preview keys. */
(() => {
  const node = (tag, text, className) => {
    const element = document.createElement(tag);
    if (text) element.textContent = text;
    if (className) element.className = className;
    return element;
  };
  const picker = (title, choices, value) => {
    const label = node("label", title);
    const select = node("select");
    choices.forEach(({label}, i) => select.add(new Option(label, i)));
    select.value = value;
    label.append(select);
    return [label, select];
  };

  // Private report service, provided on the same origin by the deck server.
  let manifest;
  function approvedPreviews() {
    return manifest ??= fetch("/audition-manifest.json", {mode: "same-origin", cache: "no-store"})
      .then(response => response.ok ? response.json() : null)
      .catch(() => null);
  }

  let loud = true;
  function useLevel(player, original) {
    player.parentElement?.querySelector(".cg-playback-error")?.remove();
    player.dataset.comparisonSrc = original;
    const url = new URL(original, document.baseURI);
    if (loud) url.searchParams.set("level", "loud");
    player.src = url.href;
  }
  function levelControl() {
    const [label, select] = picker("Playback", [{label:"Louder (per clip)"}, {label:"Comparison levels"}], loud ? 0 : 1);
    label.classList.add("cg-level");
    select.dataset.playbackLevel = "";
    return label;
  }
  document.addEventListener("change", event => {
    if (!event.target.matches("select[data-playback-level]")) return;
    loud = event.target.value === "0";
    document.querySelectorAll("select[data-playback-level]").forEach(s => { s.value = loud ? "0" : "1"; });
    document.querySelectorAll("audio[data-comparison-src]").forEach(player => {
      player.pause();
      useLevel(player, player.dataset.comparisonSrc);
    });
    document.querySelectorAll("[data-comparison-note]").forEach(note => { note.hidden = loud; });
  });

  function paintAudio(host, method) {
    const player = node("audio");
    player.controls = true;
    player.preload = "none";
    player.setAttribute("controlslist", "nodownload");
    player.setAttribute("aria-label", `${method.label} playback`);
    player.addEventListener("error", () => {
      if (!host.contains(player) || host.querySelector(".cg-playback-error")) return;
      host.append(node("span", loud ? "Louder copy unavailable. Select Comparison levels." : "Comparison audio unavailable.", "cg-playback-error"));
    });
    if (method.audio) {
      useLevel(player, method.audio);
      host.append(player);
      if (method.playbackNote) {
        const note = node("span", method.playbackNote);
        note.dataset.comparisonNote = ""; note.hidden = loud;
        host.append(note);
      }
    } else if (method.preview) {
      const {rig, id, method: key} = method.preview;
      const status = node("span", "Checking private playback…");
      host.append(status);
      approvedPreviews().then(allowed => {
        const row = allowed?.[rig];
        const file = row?.id === id ? row.methods?.[key] : null;
        if (!file || file.url !== `/private-preview/${rig}/${key}.wav` || !(file.duration_s > 0 && file.duration_s <= 1)) {
          status.textContent = "Play from the private deck server.";
          return;
        }
        useLevel(player, file.url);
        status.replaceWith(player, node("span", `First ${file.duration_s.toFixed(2)} s · mic 1`));
      });
    } else {
      host.append(node("span", method.audioNote || "No matching audio available."));
    }
  }

  function panel(method, clip) {
    const figure = node("figure", null, "cg-panel");
    figure.append(node("figcaption", method.label));
    const area = node("div", null, clip.axes ? "cg-axes" : "cg-image");
    const image = node("img");
    image.alt = method.alt || [`${method.label} spectrogram`, clip.detail || clip.label, clip.axes?.description].filter(Boolean).join(". ");
    image.decoding = "async";
    image.src = method.image;
    if (clip.axes) {
      const {left, right, x, y} = clip.axes;
      const frame = node("div", null, "cg-frame");
      image.style.left = `${100 * left}%`;
      image.style.width = `${100 * (right - left)}%`;
      frame.append(image);
      area.append(frame);
      for (const [ticks, axis, side] of [[x, "x", "left"], [y, "y", "bottom"]]) {
        for (const [fraction, text] of ticks) {
          const tick = node("span", text, `cg-tick-${axis}`);
          tick.style[side] = `${100 * fraction}%`;
          tick.setAttribute("aria-hidden", "true");
          area.append(tick);
        }
      }
      area.append(node("span", "Frequency (Hz)", "cg-y-label"), node("span", "Time from clip start (s)", "cg-x-label"));
    } else {
      area.append(image);
    }
    figure.append(area);
    const audio = node("div", null, "cg-audio");
    figure.append(audio);
    paintAudio(audio, method);
    return figure;
  }

  function mount(root, data) {
    const controls = node("div", null, "cg-controls");
    const detail = node("div", null, "cg-details");
    const panels = node("div", null, "cg-panels");
    const note = node("div", null, "cg-note");
    const {clips} = data;
    const clipControl = data.clipControl || "Excerpt";
    const [clipLabel, clipSelect] = picker(clipControl, clips, 0);
    root.append(controls, detail, panels, note);

    function loadClip() {
      root.querySelectorAll("audio").forEach(audio => audio.pause());
      const clip = clips[Number(clipSelect.value)];
      const choices = clip.methods.slice(1);
      const [methodLabel, methodSelect] = picker("Compare with recording", choices, 0);
      methodSelect.add(new Option("All generators", "all"));
      panels.classList.remove("cg-overview");
      controls.replaceChildren();
      if (clips.length > 1) {
        controls.append(clipLabel, node("span", `${clipControl}: ${clip.label}`, "cg-print-clip"));
      }
      if (choices.length > 1) controls.append(methodLabel);
      controls.append(levelControl());
      detail.replaceChildren(node("span", clip.detail));
      if (clip.scale) {
        const {min, max, colors} = clip.scale;
        const scale = node("div", null, "cg-scale");
        const swatch = node("span", null, "cg-swatch");
        swatch.style.backgroundImage = `linear-gradient(to right, ${colors.join(", ")})`;
        swatch.setAttribute("aria-hidden", "true");
        scale.append(node("span", `${min.toFixed(1)}`), swatch, node("span", `${max.toFixed(1)} dBFS/Hz`));
        scale.setAttribute("aria-label", "Shared power density scale");
        detail.append(scale);
      }
      note.textContent = [clip.note, data.note].filter(Boolean).join(" ");
      panels.replaceChildren(panel(clip.methods[0], clip), panel(choices[0], clip));
      methodSelect.addEventListener("change", () => {
        panels.querySelectorAll("audio").forEach(audio => audio.pause());
        const all = methodSelect.value === "all";
        panels.classList.toggle("cg-overview", all);
        if (all) {
          panels.replaceChildren(...clip.methods.map(method => panel(method, clip)));
        } else {
          panels.replaceChildren(panel(clip.methods[0], clip), panel(choices[Number(methodSelect.value)], clip));
        }
        panels.scrollTop = 0;
      });
    }
    clipSelect.addEventListener("change", loadClip);
    loadClip();
  }

  const dataSources = new Map();
  for (const root of document.querySelectorAll(".comparison-gallery[data-gallery], .comparison-gallery[data-gallery-src]")) {
    const {gallery, gallerySource, gallerySrc} = root.dataset;
    if (gallerySrc) {
      fetch(gallerySrc, {mode: "same-origin"})
        .then(response => {
          if (!response.ok) throw new Error(`Could not read ${gallerySrc}: ${response.status}`);
          return response.json();
        })
        .then(data => mount(root, data))
        .catch(() => { root.textContent = "Could not load the comparison from the local deck server."; });
    } else {
      const source = gallerySource || gallery;
      if (!dataSources.has(source)) dataSources.set(source, JSON.parse(document.getElementById(source).textContent));
      const data = dataSources.get(source);
      mount(root, gallerySource ? data[gallery] : data);
    }
  }

  document.addEventListener("play", event => {
    if (event.target.closest(".comparison-gallery")) {
      document.querySelectorAll(".comparison-gallery audio").forEach(audio => {
        if (audio !== event.target) audio.pause();
      });
    }
  }, true);
  document.querySelector(".reveal")?.addEventListener("slidechanged", event => {
    event.previousSlide?.querySelectorAll(".comparison-gallery audio").forEach(audio => audio.pause());
  });
})();
