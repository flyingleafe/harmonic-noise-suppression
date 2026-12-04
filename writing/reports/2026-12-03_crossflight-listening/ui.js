(() => {
  "use strict";

  const byId = (name) => document.getElementById(`listening-${name}`);
  const loadStatus = byId("load");
  const clockFormat = new Intl.NumberFormat("en", { maximumFractionDigits: 3 });

  function seek(audio, time) {
    // Before metadata, currentTime sets the media element's initial position.
    audio.currentTime = Number.isFinite(audio.duration) ? Math.min(time, audio.duration) : time;
  }

  function setAudio(audio, path) {
    if (audio.getAttribute("src") === path) return;
    if (path) {
      const rate = audio.playbackRate;
      audio.src = path;
      audio.playbackRate = rate;
    } else {
      audio.removeAttribute("src");
      audio.load();
    }
  }

  function setImage(image, path, alt) {
    image.hidden = !path;
    image.alt = path ? alt : "";
    if (path) image.src = path;
    else image.removeAttribute("src");
  }

  function copyAudioSettings(from, to) {
    to.volume = from.volume;
    to.muted = from.muted;
    to.playbackRate = from.playbackRate;
  }

  function mount({ rigs, methods }) {
    const rigSelect = byId("rig");
    const clipSelect = byId("clip");
    const micSelect = byId("mic");
    const modelSelect = byId("model");
    const frequency = byId("frequency");
    const selection = byId("selection");
    const description = byId("description");
    const score = byId("score");
    const titleB = byId("title-b");
    const unavailable = byId("unavailable");
    const gainNote = byId("playback-gain");
    const audioStatus = byId("audio-error");
    const scale = byId("scale");
    const [a, b] = ["a", "b"].map((side) => ({
      audio: byId(`audio-${side}`),
      image: byId(`image-${side}`),
      button: byId(`pick-${side}`),
    }));
    const tracks = [a, b];
    const methodById = new Map(methods.map((method) => [method.id, method]));
    let rig, clip, channel;
    let active = a;
    let playRequest = 0;

    function showTrack(track) {
      active = track;
      for (const t of tracks) {
        t.button.setAttribute("aria-pressed", String(t === active));
        t.audio.hidden = t !== active;
      }
      audioStatus.textContent = active.audio.error ? "This audio could not be loaded." : "";
    }

    function resume(audio) {
      const request = ++playRequest;
      audio.play().catch((error) => {
        if (request !== playRequest || error.name === "AbortError") return;
        audioStatus.textContent = "Playback did not resume. Use Play in the audio player.";
      });
    }

    function switchTrack(to) {
      if (to === active || to.button.disabled) return;
      const from = active.audio;
      const at = from.currentTime;
      const playing = !from.paused && !from.ended;
      ++playRequest;
      from.pause();
      copyAudioSettings(from, to.audio);
      seek(to.audio, at);
      showTrack(to);
      if (playing) resume(to.audio);
    }

    for (const track of tracks) {
      track.button.addEventListener("click", () => switchTrack(track));
      track.audio.addEventListener("play", () => {
        if (active !== track) track.audio.pause();
        else audioStatus.textContent = "";
      });
      track.audio.addEventListener("error", () => {
        if (active === track && track.audio.error) {
          audioStatus.textContent = "This audio could not be loaded.";
        }
      });
    }

    function updateImages() {
      const mode = frequency.value;
      const axis = mode === "log" ? "logarithmic" : "linear";
      const method = methodById.get(modelSelect.value);
      const generated = channel.generated[modelSelect.value];
      setImage(a.image, channel.reference.spectrogram[mode],
        `Recorded spectrogram for ${channel.label}, ${axis} frequency axis.`);
      setImage(b.image, generated?.spectrogram[mode],
        `Generated spectrogram for ${method?.label}, ${channel.label}, ${axis} frequency axis.`);
    }

    function updateModel() {
      const method = methodById.get(modelSelect.value);
      const entry = method && channel.generated[method.id];
      const title = method?.label ?? "Generated";
      const path = entry?.wav ?? null;
      b.button.disabled = !entry;
      if (b.audio.getAttribute("src") !== path) {
        const playing = active === b && !b.audio.paused && !b.audio.ended;
        const at = b.audio.currentTime;
        if (active === b) {
          ++playRequest;
          audioStatus.textContent = "";
        }
        b.audio.pause();
        setAudio(b.audio, path);
        if (path) {
          seek(b.audio, at);
          if (playing) resume(b.audio);
        } else if (active === b) {
          showTrack(a);
        }
      }
      titleB.textContent = `B · ${title}`;
      b.audio.setAttribute("aria-label", `B · ${title} audio`);
      unavailable.hidden = Boolean(entry);
      updateImages();
      description.textContent = method?.description ?? "";
      score.textContent = Number.isFinite(entry?.lsd_db)
        ? `Validation clip LSD: ${entry.lsd_db.toFixed(2)} dB · this microphone and draw`
        : "No validation clip LSD for this selection.";
    }

    function updateScale() {
      const bounds = channel.psd_db_range;
      const hasScale = Array.isArray(bounds) && bounds.length === 2 &&
        bounds.every(Number.isFinite) && bounds[0] < bounds[1];
      scale.hidden = !hasScale;
      if (hasScale) {
        const [low, high] = bounds;
        byId("scale-low").textContent = low.toFixed(1);
        byId("scale-mid").textContent = ((low + high) / 2).toFixed(1);
        byId("scale-high").textContent = high.toFixed(1);
      }
      const gain = channel.playback_gain;
      const attenuated = Number.isFinite(gain) && gain > 0 && gain < 1;
      gainNote.hidden = !attenuated;
      if (attenuated) {
        const db = (20 * Math.log10(gain)).toFixed(2).replace("-", "−");
        gainNote.textContent = `Playback gain: ${db} dB on both A and B to avoid clipping.`;
      }
    }

    function updateMic() {
      channel = clip.channels[micSelect.selectedIndex];
      const previousMethod = modelSelect.value;
      const options = methods.map(({ id, label }) => {
        const present = Object.hasOwn(channel.generated, id);
        const option = new Option(present ? label : `${label} (unavailable)`, id);
        option.disabled = !present;
        return option;
      });
      modelSelect.replaceChildren(...options);
      const preferred = options.find((opt) => opt.value === previousMethod && !opt.disabled);
      const first = options.find((opt) => !opt.disabled);
      modelSelect.value = (preferred ?? first)?.value ?? "";
      modelSelect.disabled = !first;

      ++playRequest;
      for (const { audio } of tracks) audio.pause();
      if (active === b) copyAudioSettings(b.audio, a.audio);
      setAudio(a.audio, channel.reference.wav);
      seek(a.audio, 0);
      if (b.audio.hasAttribute("src")) seek(b.audio, 0);
      showTrack(a);
      a.audio.setAttribute("aria-label", `A · Recorded audio, ${channel.label}`);
      updateModel();
      updateScale();
    }

    function updateClip(keepMic) {
      clip = rig.clips[clipSelect.selectedIndex];
      const previousMic = keepMic ? micSelect.selectedIndex : 0;
      micSelect.replaceChildren(...clip.channels.map(({ label }) => new Option(label)));
      micSelect.selectedIndex = previousMic >= 0 && previousMic < clip.channels.length ? previousMic : 0;
      selection.textContent = `${rig.label} · ${rig.recording} · starts at ${clockFormat.format(clip.start_s)} s on the recording clock`;
      updateMic();
    }

    function updateRig() {
      rig = rigs[rigSelect.selectedIndex];
      clipSelect.replaceChildren(...rig.clips.map(({ start_s }, index) =>
        new Option(`Clip ${index + 1} · ${clockFormat.format(start_s)} s`)));
      updateClip(false);
    }

    rigSelect.replaceChildren(...rigs.map(({ id, label }) => new Option(label, id)));
    rigSelect.addEventListener("change", updateRig);
    clipSelect.addEventListener("change", () => updateClip(true));
    micSelect.addEventListener("change", updateMic);
    modelSelect.addEventListener("change", updateModel);
    frequency.addEventListener("change", updateImages);
    updateRig();
    byId("gallery").hidden = false;
  }

  loadStatus.textContent = "Loading the validation gallery…";
  fetch("assets/gallery.json", { mode: "same-origin", cache: "no-cache" })
    .then((response) => {
      if (!response.ok) throw new Error(`Gallery manifest: HTTP ${response.status}`);
      return response.json();
    })
    .then((gallery) => {
      mount(gallery);
      loadStatus.hidden = true;
    })
    .catch((error) => {
      loadStatus.textContent = "Could not load the validation gallery. Open the report from the private local server with the assets directory beside it.";
      console.error(error);
    });
})();
