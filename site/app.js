/* FoveaMap replay dashboard. */
(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)");
  const MAP_BG = "#0a0f1a";
  const FADE_MS = 150;

  const state = {
    data: null,
    images: new Map(),
    frame: 0,
    source: "pred",
    layer: "semantic",
    playing: false,
    playingRaf: 0,
    playLast: 0,
    playAcc: 0,
    zoom: 1,
    panX: 0,
    panY: 0,
    ready: false,
    renderQueued: false,
    fadeCv: null,
    fadeAlpha: 0,
    fadeStart: 0,
    fadeRaf: 0,
    legendKey: "",
  };

  const cv = $("map");
  const ctx = cv.getContext("2d");
  const stage = $("mapStage");

  function variantId() {
    return `${state.source}_${state.layer}`;
  }

  function imageSrc(frame, variant) {
    return `data/${frame.stem}_${variant}.png`;
  }

  function fmtPct(v) {
    return Number.isFinite(v) ? `${(v * 100).toFixed(1)}%` : "--";
  }

  function frameData() {
    return state.data.frames[state.frame];
  }

  // ------------------------------------------------------------ image loading
  function loadImage(src) {
    return new Promise((resolve, reject) => {
      const im = new Image();
      im.decoding = "async";
      im.onload = () => resolve(im);
      im.onerror = () => reject(new Error(`Failed to load ${src}`));
      im.src = src;
    });
  }

  async function preloadFrames(data) {
    const jobs = [];
    const variants = data.variants.map((v) => v.id);
    let done = 0;
    const total = data.frames.length * variants.length;
    const update = () => {
      $("loadingText").textContent = `Loading replay ${done} / ${total}`;
    };
    for (const frame of data.frames) {
      for (const variant of variants) {
        const src = imageSrc(frame, variant);
        jobs.push(
          loadImage(src).then((img) => {
            state.images.set(src, img);
            done++;
            if (done % 8 === 0 || done === total) update();
          })
        );
      }
    }
    await Promise.all(jobs);
    update();
  }

  // ------------------------------------------------------------ rendering
  function resizeCanvas() {
    const rect = stage.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    const w = Math.max(1, Math.round(rect.width * dpr));
    const h = Math.max(1, Math.round(rect.height * dpr));
    if (cv.width !== w || cv.height !== h) {
      cv.width = w;
      cv.height = h;
      clearFade();
    }
    requestRender();
  }

  function currentImage() {
    const f = frameData();
    return state.images.get(imageSrc(f, variantId()));
  }

  function drawScene(targetCtx, img) {
    const w = cv.width;
    const h = cv.height;
    targetCtx.save();
    targetCtx.fillStyle = MAP_BG;
    targetCtx.fillRect(0, 0, w, h);
    if (img) {
      const base = Math.min(w / img.width, h / img.height);
      const scale = base * state.zoom;
      const dw = img.width * scale;
      const dh = img.height * scale;
      const dx = (w - dw) / 2 + state.panX * (window.devicePixelRatio || 1);
      const dy = (h - dh) / 2 + state.panY * (window.devicePixelRatio || 1);
      targetCtx.imageSmoothingEnabled = true;
      targetCtx.imageSmoothingQuality = "high";
      targetCtx.drawImage(img, dx, dy, dw, dh);
    }
    targetCtx.restore();
  }

  function clearFade() {
    if (state.fadeRaf) cancelAnimationFrame(state.fadeRaf);
    state.fadeRaf = 0;
    state.fadeCv = null;
    state.fadeAlpha = 0;
  }

  function captureFade() {
    if (reduceMotion.matches || !state.ready || !cv.width || !cv.height) return;
    if (!state.fadeCv) state.fadeCv = document.createElement("canvas");
    if (state.fadeCv.width !== cv.width || state.fadeCv.height !== cv.height) {
      state.fadeCv.width = cv.width;
      state.fadeCv.height = cv.height;
    }
    const fx = state.fadeCv.getContext("2d");
    fx.setTransform(1, 0, 0, 1, 0, 0);
    fx.clearRect(0, 0, state.fadeCv.width, state.fadeCv.height);
    fx.drawImage(cv, 0, 0);
    state.fadeAlpha = 1;
  }

  function startFade() {
    if (!state.fadeCv || !state.fadeAlpha || reduceMotion.matches) return;
    if (state.fadeRaf) cancelAnimationFrame(state.fadeRaf);
    state.fadeStart = performance.now();
    const tick = (now) => {
      const p = Math.min(1, Math.max(0, (now - state.fadeStart) / FADE_MS));
      state.fadeAlpha = p >= 1 ? 0 : Math.pow(1 - p, 2);
      if (state.fadeAlpha <= 0) {
        clearFade();
        renderNow();
        return;
      }
      renderNow();
      state.fadeRaf = requestAnimationFrame(tick);
    };
    state.fadeRaf = requestAnimationFrame(tick);
  }

  function renderNow() {
    if (!state.data) return;
    const img = currentImage();
    drawScene(ctx, img);
    if (state.fadeCv && state.fadeAlpha > 0) {
      ctx.save();
      ctx.setTransform(1, 0, 0, 1, 0, 0);
      ctx.globalAlpha = state.fadeAlpha;
      ctx.drawImage(state.fadeCv, 0, 0);
      ctx.restore();
    }
    if (!state.ready && img) {
      state.ready = true;
      cv.classList.add("ready");
      $("loading").classList.add("hidden");
    }
  }

  function requestRender() {
    if (state.renderQueued) return;
    state.renderQueued = true;
    requestAnimationFrame(() => {
      state.renderQueued = false;
      renderNow();
    });
  }

  // ------------------------------------------------------------ UI updates
  function updateLegend() {
    const key = state.layer;
    if (key === state.legendKey) return;
    state.legendKey = key;
    const legend = $("legend");
    if (key === "height") {
      legend.innerHTML = `
        <div class="height-legend">
          <div class="height-bar"></div>
          <div class="height-labels"><span>-1 m</span><span>ground</span><span>+5 m</span></div>
        </div>`;
      return;
    }
    const rows = state.data.classes.map((c) =>
      `<div class="legend-item"><span class="swatch" style="background:${c.color}"></span><span>${c.name}</span></div>`
    );
    legend.innerHTML = rows.join("");
  }

  function updateBandBars() {
    const wrap = $("bandBars");
    const labels = state.data.summary.band_labels || [];
    const vals = state.data.summary.point_miou_by_band || [];
    wrap.innerHTML = labels.map((label, i) => {
      const v = Math.max(0, Math.min(1, Number(vals[i]) || 0));
      return `<div class="bar-row">
        <span>${label}</span>
        <div class="bar-track"><div class="bar-fill" style="width:${(v * 100).toFixed(1)}%"></div></div>
        <span class="bar-val">${(v * 100).toFixed(1)}%</span>
      </div>`;
    }).join("");
  }

  function updateSummary() {
    const s = state.data.summary;
    $("scenePill").textContent = `${state.data.dataset} · ${state.data.scene}`;
    $("fpsPill").textContent = `${Number(s.timing.fps).toFixed(1)} FPS`;
    $("miouVal").textContent = fmtPct(s.point_miou);
    $("accVal").textContent = fmtPct(s.accuracy);
    $("moveVal").textContent = fmtPct(s.moving_iou);
    $("fpsVal").textContent = Number(s.timing.fps).toFixed(1);
    $("panelLeft").textContent = state.data.panels.left;
    $("panelRight").textContent = state.data.panels.right;
    const g = s.grid;
    $("gridNote").innerHTML =
      `<b>${g.inner_res_m * 100} cm</b> cells within ±${g.inner_extent_m} m and ` +
      `<b>${g.outer_res_m * 100} cm</b> cells out to ±${g.outer_extent_m} m. ` +
      `That is <b>${g.foveated_cells.toLocaleString("en-US")}</b> cells instead of ` +
      `<b>${g.uniform_cells.toLocaleString("en-US")}</b> for a uniform 5 cm map — ` +
      `<b>${g.cell_reduction_factor}×</b> fewer cells. ` +
      `Near-field drivable-cell IoU: <b>${fmtPct(g.inner_mean_drivable_iou)}</b>.`;
    updateBandBars();
  }

  function updateFrameUI() {
    const f = frameData();
    const n = state.data.frames.length;
    $("scrub").value = String(state.frame);
    $("frameCount").textContent = `${state.frame} / ${n - 1}`;
    $("frameBadge").textContent = `Frame ${state.frame} / ${n - 1}`;
    $("fPoints").textContent = Number(f.points).toLocaleString("en-US");
    $("fMoving").textContent = `${f.pred_moving} / ${f.true_moving}`;
    $("fLatency").textContent = `${Number(f.latency_ms).toFixed(1)} ms`;
    $("fDrivable").textContent = fmtPct(f.grid_drivable_iou);
    $("fMiou").textContent = fmtPct(f.miou);
  }

  function setFrame(index) {
    if (!state.data) return;
    const n = state.data.frames.length;
    const next = Math.max(0, Math.min(n - 1, index));
    if (next === state.frame) return;
    captureFade();
    state.frame = next;
    updateFrameUI();
    renderNow();
    startFade();
  }

  function setVariant(source, layer) {
    const nextSource = source || state.source;
    const nextLayer = layer || state.layer;
    if (nextSource === state.source && nextLayer === state.layer) return;
    captureFade();
    state.source = nextSource;
    state.layer = nextLayer;
    document.querySelectorAll("#sourceSeg button").forEach((b) => {
      const on = b.dataset.source === state.source;
      b.classList.toggle("active", on);
      b.setAttribute("aria-pressed", String(on));
    });
    document.querySelectorAll("#layerSeg button").forEach((b) => {
      const on = b.dataset.layer === state.layer;
      b.classList.toggle("active", on);
      b.setAttribute("aria-pressed", String(on));
    });
    updateLegend();
    renderNow();
    startFade();
  }

  // ------------------------------------------------------------ playback
  function pause() {
    state.playing = false;
    $("playBtn").textContent = "▶";
    $("playBtn").setAttribute("aria-label", "Play");
    if (state.playingRaf) cancelAnimationFrame(state.playingRaf);
    state.playingRaf = 0;
  }

  function play() {
    if (!state.data || state.playing) return;
    state.playing = true;
    $("playBtn").textContent = "⏸";
    $("playBtn").setAttribute("aria-label", "Pause");
    state.playLast = performance.now();
    state.playAcc = 0;
    const hz = state.data.hz || 2;
    const interval = 1000 / hz;
    const tick = (now) => {
      if (!state.playing) return;
      state.playAcc += Math.min(now - state.playLast, interval * 2);
      state.playLast = now;
      if (state.playAcc >= interval) {
        state.playAcc %= interval;
        const n = state.data.frames.length;
        setFrame((state.frame + 1) % n);
      }
      state.playingRaf = requestAnimationFrame(tick);
    };
    state.playingRaf = requestAnimationFrame(tick);
  }

  // ------------------------------------------------------------ input
  let drag = null;
  stage.addEventListener("pointerdown", (e) => {
    drag = { x: e.clientX, y: e.clientY, px: state.panX, py: state.panY };
    stage.setPointerCapture(e.pointerId);
    stage.classList.add("dragging");
  });
  stage.addEventListener("pointermove", (e) => {
    if (!drag) return;
    state.panX = drag.px + (e.clientX - drag.x);
    state.panY = drag.py + (e.clientY - drag.y);
    requestRender();
  });
  const stopDrag = (e) => {
    if (!drag) return;
    drag = null;
    stage.classList.remove("dragging");
    if (e && e.pointerId !== undefined) {
      try { stage.releasePointerCapture(e.pointerId); } catch (_) {}
    }
  };
  stage.addEventListener("pointerup", stopDrag);
  stage.addEventListener("pointercancel", stopDrag);

  stage.addEventListener("wheel", (e) => {
    e.preventDefault();
    const factor = e.deltaY < 0 ? 1.12 : 1 / 1.12;
    state.zoom = Math.max(0.7, Math.min(5, state.zoom * factor));
    requestRender();
  }, { passive: false });

  $("sourceSeg").addEventListener("click", (e) => {
    const b = e.target.closest("button[data-source]");
    if (b) setVariant(b.dataset.source, null);
  });
  $("layerSeg").addEventListener("click", (e) => {
    const b = e.target.closest("button[data-layer]");
    if (b) setVariant(null, b.dataset.layer);
  });
  $("prevBtn").addEventListener("click", () => {
    pause();
    const n = state.data ? state.data.frames.length : 1;
    setFrame((state.frame - 1 + n) % n);
  });
  $("nextBtn").addEventListener("click", () => {
    pause();
    const n = state.data ? state.data.frames.length : 1;
    setFrame((state.frame + 1) % n);
  });
  $("playBtn").addEventListener("click", () => {
    if (state.playing) pause();
    else play();
  });
  $("scrub").addEventListener("input", (e) => {
    pause();
    setFrame(Number(e.target.value));
  });

  document.addEventListener("keydown", (e) => {
    if (e.target && e.target.tagName === "INPUT" && e.key !== " ") return;
    if (e.key === " ") {
      e.preventDefault();
      if (state.playing) pause();
      else play();
    } else if (e.key === "ArrowLeft") {
      pause();
      const n = state.data ? state.data.frames.length : 1;
      setFrame((state.frame - 1 + n) % n);
    } else if (e.key === "ArrowRight") {
      pause();
      const n = state.data ? state.data.frames.length : 1;
      setFrame((state.frame + 1) % n);
    } else if (e.key === "0") {
      state.zoom = 1;
      state.panX = 0;
      state.panY = 0;
      clearFade();
      requestRender();
    } else if (e.key.toLowerCase() === "v") {
      setVariant(state.source === "pred" ? "gt" : "pred", null);
    } else if (e.key.toLowerCase() === "h") {
      setVariant(null, state.layer === "semantic" ? "height" : "semantic");
    }
  });

  window.addEventListener("resize", resizeCanvas);
  if (window.ResizeObserver) new ResizeObserver(resizeCanvas).observe(stage);

  // ------------------------------------------------------------ boot
  async function boot() {
    try {
      const res = await fetch("data/dashboard.json", { cache: "no-store" });
      if (!res.ok) throw new Error(`dashboard.json: HTTP ${res.status}`);
      const data = await res.json();
      state.data = data;
      $("scrub").max = String(data.frames.length - 1);
      updateSummary();
      updateLegend();
      updateFrameUI();
      resizeCanvas();
      await preloadFrames(data);
      $("loading").classList.add("hidden");
      state.ready = true;
      cv.classList.add("ready");
      requestRender();
    } catch (err) {
      $("loadingText").textContent = `Could not load replay: ${err.message}`;
      console.error(err);
    }
  }

  boot();
})();
