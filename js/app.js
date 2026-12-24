/* DeepMyo-3D Console — controller.
   Case switcher, 3D scar volume with depth peel, depth series,
   raw / calibrated / ground-truth comparison, live threshold,
   and metrics recomputed in-browser.

   Every value on screen is derived from the exported voxel tables. */
(function () {
  "use strict";

  const R = window.DMRender;
  const S3D = window.DMScene3D;
  const $ = (id) => document.getElementById(id);

  /* ------------------------------------------------------------------ data */
  function b64u8(s) {
    const bin = atob(s);
    const u = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) u[i] = bin.charCodeAt(i);
    return u;
  }

  function toF32(f) {
    const u = b64u8(f.data);
    const a = new Float32Array(u.length);
    const lo = f.min, hi = f.max, span = (hi - lo) || 1;
    for (let i = 0; i < u.length; i++) a[i] = lo + (u[i] / 255) * span;
    return a;
  }

  function decodeCase(raw) {
    const g = raw.grid;
    const n = g.nx * g.ny * g.nz;
    const C = Object.assign({}, raw, { gridN: n });
    const f = raw.fields;
    C.Dcal = toF32(f.Dcal);
    C.Draw = toF32(f.Draw);
    C.err = toF32(f.err);
    C.maskCal = b64u8(f.maskCal.data);
    C.maskRaw = b64u8(f.maskRaw.data);
    C.truth = b64u8(f.truth.data);
    C.valid = b64u8(f.valid.data);
    C.contours = R.buildContours(C);
    C.zAt = (k) => g.z0 + k * g.dz;
    return C;
  }

  const CASES = (window.DEEPMYO_CASES || []).map(decodeCase);
  const RAW_COL = { matlab: "core_pred", opencarp: "scar_pred" };
  const CHART_LABEL = { dice: "Dice", recall: "Recall", precision: "Precision" };

  /* ----------------------------------------------------------------- state */
  const state = {
    caseIndex: 0,
    field: "cal",
    gt: true,
    heat: false,
    cut: 0,
    sliceZ: 0,
    thrMode: false,
    thr: 0,
    thrMask: null,
    thrMetrics: null,
    yaw: -0.62,
    pitch: 0.46,
    exag: 1,
    theme: "dark",
    view: "pred",
    chartMetric: null
  };
  let printMode = false;
  let printSavedTheme = null;

  const dpr = () => Math.min(window.devicePixelRatio || 1, 2);
  const fmtInt = (v) => Math.round(v).toLocaleString("en-US");
  const clamp = (v, a, b) => (v < a ? a : v > b ? b : v);

  function computeExag(C) {
    const g = C.grid;
    const ex = g.nx * g.dx, ey = g.ny * g.dy, ez = g.nz * g.dz;
    return clamp((0.26 * Math.min(ex, ey)) / ez, 1, 5);
  }

  function currentMask(C) {
    if (state.thrMode && state.thrMask) return state.thrMask;
    return state.field === "cal" ? C.maskCal : C.maskRaw;
  }

  function truthMetrics(C) {
    /* Ground-truth specimen read against itself: Dice 1, precision/recall 100 %,
       zero volume / centroid error. Derived with the same voxel formula. */
    if (!C._truthMetrics) {
      const m = maskMetrics(C, C.truth);
      C._truthMetrics = {
        dice: m.dice, precision: m.precision, recall: m.recall, volume: m.volume,
        volumeError: m.volumeError, centroid: m.centroid, mae: null, truth: true
      };
    }
    return C._truthMetrics;
  }

  function currentMetrics(C) {
    if (state.view === "truth") return truthMetrics(C);
    const m = state.thrMode && state.thrMetrics ? state.thrMetrics : C.metrics[state.field];
    return {
      dice: m.dice,
      precision: m.precision,
      recall: m.recall,
      volume: m.volume,
      volumeError: m.volume_error != null ? m.volume_error : m.volumeError,
      centroid: m.centroid,
      mae: state.thrMode ? C.metrics[state.field].mae : m.mae
    };
  }

  function effectiveChart(C) {
    if (state.chartMetric) return state.chartMetric;
    return C.id === "matlab" ? "recall" : "precision";
  }

  /* --------------------------------------------------------------- metrics */
  function maskMetrics(C, mask) {
    const g = C.grid, nx = g.nx, ny = g.ny, nz = g.nz, layer = nx * ny;
    let tp = 0, fp = 0, fn = 0, predN = 0, validN = 0;
    let px = 0, py = 0, pz = 0, tx = 0, ty = 0, tz = 0;

    for (let k = 0; k < nz; k++) {
      const zc = g.z0 + k * g.dz;
      for (let j = 0; j < ny; j++) {
        const yc = g.y0 + j * g.dy;
        for (let i = 0; i < nx; i++) {
          const id = i + j * nx + k * layer;
          if (!C.valid[id]) continue;
          validN++;
          const t = C.truth[id], p = mask[id];
          if (t) { tx += g.x0 + i * g.dx; ty += yc; tz += zc; }
          if (p) { predN++; px += g.x0 + i * g.dx; py += yc; pz += zc; }
          if (t && p) tp++;
          else if (!t && p) fp++;
          else if (t && !p) fn++;
        }
      }
    }

    const gtN = tp + fn;
    const dice = 2 * tp / (2 * tp + fp + fn || 1);
    const volume = validN ? (predN / validN) * 100 : 0;
    const gtVolume = validN ? (gtN / validN) * 100 : 0;
    let centroid = null;
    if (predN && gtN) {
      const dx = px / predN - tx / gtN;
      const dy = py / predN - ty / gtN;
      const dz = pz / predN - tz / gtN;
      centroid = Math.sqrt(dx * dx + dy * dy + dz * dz);
    }

    return {
      dice: dice,
      precision: predN ? (tp / predN) * 100 : 0,
      recall: gtN ? (tp / gtN) * 100 : 0,
      volume: volume,
      volumeError: gtVolume ? Math.abs(volume - gtVolume) / gtVolume * 100 : 0,
      centroid: centroid,
      tp: tp, fp: fp, fn: fn, predN: predN, gtN: gtN
    };
  }

  function buildThrMask(C, thr) {
    const field = state.field === "cal" ? C.Dcal : C.Draw;
    const m = new Uint8Array(C.gridN);
    /* the uint8 payload is decoded with floating point, so the field maximum
       can land a few ulps above the slider maximum; keep the endpoint inclusive */
    const eps = (C.scales.dmax - C.scales.dmin) * 1e-6;
    for (let i = 0; i < C.gridN; i++) {
      m[i] = C.valid[i] && field[i] <= thr + eps ? 1 : 0;
    }
    return m;
  }

  /* ------------------------------------------------------------------- dom */
  const el = {
    tabs: $("tabs"),
    caseName: $("caseName"),
    caseSub: $("caseSub"),
    mDomain: $("mDomain"),
    mGrid: $("mGrid"),
    mVoxels: $("mVoxels"),
    mGt: $("mGt"),
    mUnits: $("mUnits"),
    prov: $("provText"),
    surface: $("surfaceCanvas"),
    gtToggle: $("gtToggle"),
    heatToggle: $("heatToggle"),
    depthSlider: $("depthSlider"),
    depthVal: $("depthVal"),
    depthNote: $("depthNote"),
    thrSlider: $("thrSlider"),
    thrVal: $("thrVal"),
    thrTag: $("thrTag"),
    resetThr: $("resetThr"),
    themeSeg: $("themeSeg"),
    specimenSeg: $("specimenSeg"),
    compareSeg: $("compareSeg"),
    diceCompare: $("diceCompare"),
    chartSeg: $("chartSeg"),
    viewer: $("viewer"),
    hudKicker: $("hudKicker"),
    specimenTitle: $("specimenTitle"),
    viewerMode: $("viewerMode"),
    viewerScale: $("viewerScale"),
    printStage: $("printStage"),
    stageLegendText: $("stageLegendText"),
    stageLegend: $("stageLegend"),
    legendPred: $("legendPred"),
    sliceLegendText: $("sliceLegendText"),
    resetView: $("resetView"),
    emptyMsg: $("emptyMsg"),
    strip: $("strip"),
    stripNote: $("stripNote"),
    stripCount: $("stripCount"),
    sliceCanvas: $("sliceCanvas"),
    sliceSub: $("sliceSub"),
    sliceNote: $("sliceNote"),
    compareRow: $("compareRow"),
    compareSub: $("compareSub"),
    cmpRaw: $("cmpRaw"),
    cmpCal: $("cmpCal"),
    cmpTruth: $("cmpTruth"),
    mDice: $("mDice"),
    mChip: $("mChip"),
    mDelta: $("mDelta"),
    metricContext: $("metricContext"),
    dbRaw: $("dbRaw"),
    dbCal: $("dbCal"),
    dbTruth: $("dbTruth"),
    dbValRaw: $("dbValRaw"),
    dbValCal: $("dbValCal"),
    dbValTruth: $("dbValTruth"),
    mPrec: $("mPrec"),
    mRec: $("mRec"),
    mVol: $("mVol"),
    mVolErr: $("mVolErr"),
    mCent: $("mCent"),
    mMae: $("mMae"),
    rPrec: $("rPrec"),
    rRec: $("rRec"),
    rVol: $("rVol"),
    rVolErr: $("rVolErr"),
    rCent: $("rCent"),
    rMae: $("rMae"),
    modeTag: $("modeTag"),
    chartTitle: $("chartTitle"),
    layerChart: $("layerChart"),
    glow: $("glow3d"),
    renderMode: $("renderMode"),
    figNo: $("figNo"),
    figField: $("figField")
  };

  /* ---------------------------------------------------------------- theme */
  function initTheme() {
    let theme = null;
    try {
      const p = new URLSearchParams(location.search);
      const q = p.get("theme");
      if (q === "light" || q === "dark") theme = q;
    } catch (e) { /* no-op */ }
    if (!theme) {
      try { theme = localStorage.getItem("dm3d-theme"); } catch (e) { /* no-op */ }
    }
    if (theme !== "light" && theme !== "dark") theme = "dark";
    applyTheme(theme, false);
  }

  function applyTheme(theme, doRender) {
    state.theme = theme === "light" ? "light" : "dark";
    document.documentElement.setAttribute("data-theme", state.theme);
    const meta = document.querySelector('meta[name="color-scheme"]');
    if (meta) meta.setAttribute("content", state.theme === "dark" ? "dark light" : "light dark");
    if (el.themeSeg) {
      el.themeSeg.querySelectorAll("button").forEach((b) => {
        const on = b.dataset.theme === state.theme;
        b.classList.toggle("on", on);
        b.setAttribute("aria-pressed", on ? "true" : "false");
      });
    }
    try { localStorage.setItem("dm3d-theme", state.theme); } catch (e) { /* no-op */ }
    if (doRender) {
      if (el.surface) R.drawSurface(el.surface, state);
      renderAll();
    }
  }

  /* ------------------------------------------------------------------- init */
  function init() {
    if (!CASES.length) {
      document.body.innerHTML = "<p style='padding:40px;font:14px Segoe UI'>No case payloads found.</p>";
      return;
    }
    initTheme();
    buildTabs();
    wire();
    initScene();
    const preferred = CASES.findIndex((c) => c.id === "opencarp");
    selectCase(preferred < 0 ? 0 : preferred);
    applyParams();
    window.addEventListener("resize", onResize);
    requestAnimationFrame(() => {
      R.drawSurface(el.surface, state);
      renderAll();
    });
  }

  /* Deep link used for figure exports:
     ?case=matlab&field=raw&cut=3&slice=3&thr=0.1&heat=1&gt=0&view=truth&theme=light */
  function applyParams() {
    const p = new URLSearchParams(location.search);
    if (!p.toString()) return;

    if (p.has("theme")) {
      const t = p.get("theme");
      if (t === "light" || t === "dark") applyTheme(t, false);
    }
    if (p.has("case")) {
      const i = CASES.findIndex((c) => c.id === p.get("case"));
      if (i >= 0) selectCase(i);
    }
    const C = CASES[state.caseIndex];

    if (p.get("field") === "raw" || p.get("field") === "cal") {
      state.field = p.get("field");
      state.thrMode = false;
      state.thrMask = null;
      state.thrMetrics = null;
    }
    if (p.has("view")) {
      const v = p.get("view");
      if (v === "pred" || v === "truth" || v === "both" || v === "split") state.view = v;
    }
    if (p.has("chart")) {
      const m = p.get("chart");
      if (m === "dice" || m === "recall" || m === "precision") state.chartMetric = m;
    }
    if (p.has("cut")) {
      state.cut = clamp(parseInt(p.get("cut"), 10) || 0, 0, C.grid.nz - 1);
      el.depthSlider.value = state.cut;
    }
    if (p.has("slice")) {
      state.sliceZ = clamp(parseInt(p.get("slice"), 10) || 0, 0, C.grid.nz - 1);
    }
    if (p.has("heat")) {
      state.heat = p.get("heat") === "1";
      el.heatToggle.checked = state.heat;
    }
    if (p.has("gt")) {
      state.gt = p.get("gt") === "1";
      el.gtToggle.checked = state.gt;
    }
    if (p.has("thr")) {
      const thr = parseFloat(p.get("thr"));
      if (Number.isFinite(thr)) {
        state.thr = clamp(thr, C.scales.dmin, C.scales.dmax);
        state.thrMode = true;
        state.thrMask = buildThrMask(C, state.thr);
        state.thrMetrics = maskMetrics(C, state.thrMask);
        el.thrSlider.value = state.thr;
      }
    }
    if (p.has("yaw")) state.yaw = parseFloat(p.get("yaw")) || state.yaw;
    if (p.has("pitch")) state.pitch = clamp(parseFloat(p.get("pitch")) || state.pitch, 0.14, 1.25);

    updateViewButtons();
    updateChartButtons();
    renderAll();
  }

  function buildTabs() {
    el.tabs.innerHTML = "";
    CASES.forEach((C, i) => {
      const b = document.createElement("button");
      b.type = "button";
      b.className = "tab";
      b.setAttribute("role", "tab");
      const no = document.createElement("span");
      no.className = "tab-no";
      no.textContent = String(i + 1).padStart(2, "0");
      const name = document.createElement("span");
      name.className = "tab-name";
      name.textContent = C.short;
      b.appendChild(no);
      b.appendChild(name);
      b.addEventListener("click", () => selectCase(i));
      el.tabs.appendChild(b);
    });
  }

  function selectCase(i) {
    state.caseIndex = i;
    const C = CASES[i];

    state.exag = computeExag(C);
    state.cut = C.grid.nz - 1;
    state.sliceZ = bestLayer(C);
    state.thrMode = false;
    state.thrMask = null;
    state.thrMetrics = null;
    state.thr = C.thresholdDefault;

    Array.from(el.tabs.children).forEach((b, k) => b.classList.toggle("on", k === i));

    el.depthSlider.min = 0;
    el.depthSlider.max = C.grid.nz - 1;
    el.depthSlider.value = state.cut;

    el.thrSlider.min = C.scales.dmin;
    el.thrSlider.max = C.scales.dmax;
    el.thrSlider.step = (C.scales.dmax - C.scales.dmin) / 500 || 0.001;
    el.thrSlider.value = state.thr;

    el.gtToggle.checked = state.gt;
    el.heatToggle.checked = state.heat;

    if (el.figNo) el.figNo.textContent = String(i + 1);
    if (el.stripCount) el.stripCount.textContent = C.grid.nz + " layers";

    updateViewButtons();
    updateChartButtons();
    updateMeta(C);
    buildStrip(C);
    R.drawSurface(el.surface, state);
    renderAll();
  }

  function bestLayer(C) {
    const zc = C.grid.z0 + (C.grid.nz - 1) * C.grid.dz - C.metrics.gtDepth;
    let best = 0, bestD = Infinity;
    for (let k = 0; k < C.grid.nz; k++) {
      const d = Math.abs(C.zAt(k) - zc);
      if (d < bestD) { bestD = d; best = k; }
    }
    return best;
  }

  function buildStrip(C) {
    el.strip.innerHTML = "";
    C.layers.forEach((L, i) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "thumb";
      btn.title = "z = " + L.z.toFixed(1) + " mm · inspect layer " + (i + 1);
      btn.setAttribute("aria-label", "Inspect layer " + (i + 1) + " at z " + L.z.toFixed(1) + " mm");
      const cv = document.createElement("canvas");
      btn.appendChild(cv);
      const sp = document.createElement("span");
      sp.textContent = "z " + L.z.toFixed(1);
      btn.appendChild(sp);
      btn.addEventListener("click", () => {
        state.sliceZ = i;
        state.cut = i;
        el.depthSlider.value = i;
        renderAll();
      });
      el.strip.appendChild(btn);
    });
  }

  /* ------------------------------------------------------------ specimen/view */
  function isCompare() {
    return state.view === "both" || state.view === "split";
  }

  function updateViewButtons() {
    const comparing = isCompare();
    if (el.specimenSeg) {
      el.specimenSeg.querySelectorAll("button").forEach((b) => {
        const kind = b.dataset.specimen;
        let on = false, source = false, included = false;
        if (comparing) {
          if (kind === "truth") included = true;
          else source = kind === state.field;
        } else if (state.view === "truth") {
          on = kind === "truth";
        } else {
          on = kind === state.field;
        }
        b.classList.toggle("on", on);
        b.classList.toggle("source", source);
        b.classList.toggle("included", included);
        b.setAttribute("aria-pressed", on ? "true" : "false");
      });
    }

    if (el.compareSeg) {
      el.compareSeg.querySelectorAll("button").forEach((b) => {
        const on = b.dataset.compare === state.view;
        b.classList.toggle("on", on);
        b.setAttribute("aria-pressed", on ? "true" : "false");
      });
    }

    if (el.diceCompare) {
      el.diceCompare.querySelectorAll(".dbar").forEach((b) => {
        const kind = b.dataset.specimen;
        let on = false, source = false, included = false;
        if (comparing) {
          if (kind === "truth") included = true;
          else source = kind === state.field;
        } else if (state.view === "truth") {
          on = kind === "truth";
        } else {
          on = kind === state.field && !state.thrMode;
        }
        b.classList.toggle("on", on);
        b.classList.toggle("source", source);
        b.classList.toggle("included", included);
        b.setAttribute("aria-pressed", on ? "true" : "false");
      });
    }
  }

  /* Selecting a specimen is a complete view change: Raw and Calibrated are
     estimated fields of the same reconstruction; Ground truth is a first-class
     reference specimen with its own 3D mesh, axial series and metrics. */
  function selectSpecimen(kind) {
    const C = CASES[state.caseIndex];
    if (kind === "truth") {
      if (state.view === "truth") return;
      state.view = "truth";
      renderAll();
      return;
    }
    if (kind !== "raw" && kind !== "cal") return;
    const noop = state.field === kind && state.view === "pred" && !state.thrMode;
    if (noop) return;
    state.field = kind;
    state.thrMode = false;
    state.thrMask = null;
    state.thrMetrics = null;
    state.thr = C.thresholdDefault;
    if (el.thrSlider) el.thrSlider.value = state.thr;
    state.view = "pred";
    renderAll();
  }

  function toggleCompare(mode) {
    if (mode !== "both" && mode !== "split") return;
    state.view = state.view === mode ? "pred" : mode;
    renderScene();
    renderSlice();
    renderStrip();
    renderMetrics();
    renderCompareRow();
  }

  function updateChartButtons() {
    if (!el.chartSeg) return;
    const C = CASES[state.caseIndex];
    if (!C) return;
    const active = effectiveChart(C);
    el.chartSeg.querySelectorAll("button").forEach((b) => {
      const on = b.dataset.metric === active;
      b.classList.toggle("on", on);
      b.setAttribute("aria-pressed", on ? "true" : "false");
    });
  }

  function wire() {
    if (el.specimenSeg) {
      el.specimenSeg.querySelectorAll("button").forEach((b) => {
        b.addEventListener("click", () => selectSpecimen(b.dataset.specimen));
      });
    }

    if (el.compareSeg) {
      el.compareSeg.querySelectorAll("button").forEach((b) => {
        b.addEventListener("click", () => toggleCompare(b.dataset.compare));
      });
    }

    if (el.diceCompare) {
      el.diceCompare.querySelectorAll(".dbar").forEach((b) => {
        b.addEventListener("click", () => selectSpecimen(b.dataset.specimen));
      });
    }

    if (el.themeSeg) {
      el.themeSeg.querySelectorAll("button").forEach((b) => {
        b.addEventListener("click", () => applyTheme(b.dataset.theme, true));
      });
    }

    if (el.chartSeg) {
      el.chartSeg.querySelectorAll("button").forEach((b) => {
        b.addEventListener("click", () => {
          state.chartMetric = b.dataset.metric;
          updateChartButtons();
          renderChart();
        });
      });
    }

    el.gtToggle.addEventListener("change", () => {
      state.gt = el.gtToggle.checked;
      renderSlice();
      renderStrip();
      renderCompareRow();
    });

    el.heatToggle.addEventListener("change", () => {
      state.heat = el.heatToggle.checked;
      renderSlice();
      renderStrip();
      renderCompareRow();
    });

    el.depthSlider.addEventListener("input", () => {
      state.cut = parseInt(el.depthSlider.value, 10);
      state.sliceZ = state.cut;
      renderScene();
      renderSlice();
      renderStrip();
      renderMetrics();
      renderCompareRow();
    });

    el.thrSlider.addEventListener("input", () => {
      const C = CASES[state.caseIndex];
      state.thr = parseFloat(el.thrSlider.value);
      state.thrMode = true;
      state.thrMask = buildThrMask(C, state.thr);
      state.thrMetrics = maskMetrics(C, state.thrMask);
      /* the threshold edits the estimated field, so leave the reference view */
      if (state.view === "truth") state.view = "pred";
      renderAll();
    });

    el.resetThr.addEventListener("click", () => {
      const C = CASES[state.caseIndex];
      state.thrMode = false;
      state.thrMask = null;
      state.thrMetrics = null;
      state.thr = C.thresholdDefault;
      el.thrSlider.value = state.thr;
      renderAll();
    });

    if (el.compareRow) {
      el.compareRow.querySelectorAll(".cmp").forEach((btn) => {
        btn.addEventListener("click", () => {
          const f = btn.dataset.field;
          selectSpecimen(f === "truth" ? "truth" : f);
        });
      });
    }

    if (el.layerChart) {
      el.layerChart.addEventListener("click", (e) => {
        const C = CASES[state.caseIndex];
        const i = R.chartLayerAt(el.layerChart, C, e.clientX);
        state.sliceZ = i;
        state.cut = i;
        el.depthSlider.value = i;
        renderScene();
        renderSlice();
        renderStrip();
        renderMetrics();
        renderCompareRow();
      });
    }

    $("printBtn").addEventListener("click", () => {
      captureStage();
      window.print();
    });

    window.addEventListener("beforeprint", () => {
      printMode = true;
      printSavedTheme = state.theme;
      state.theme = "light";
      document.documentElement.setAttribute("data-theme", "light");
      R.drawSurface(el.surface, state);
      renderAll();
      captureStage();
    });
    window.addEventListener("afterprint", () => {
      printMode = false;
      if (printSavedTheme === "light" || printSavedTheme === "dark") {
        state.theme = printSavedTheme;
        document.documentElement.setAttribute("data-theme", state.theme);
      }
      R.drawSurface(el.surface, state);
      renderAll();
    });

    const resetView = () => {
      state.yaw = -0.62;
      state.pitch = 0.46;
      renderScene();
    };
    if (el.resetView) el.resetView.addEventListener("click", resetView);

    /* rotate: drag moves the specimen, not the camera — the cut plane stays crisp */
    const canvas = $("c3d");
    let drag = null;
    canvas.addEventListener("pointerdown", (e) => {
      drag = { x: e.clientX, y: e.clientY, yaw: state.yaw, pitch: state.pitch };
      canvas.setPointerCapture(e.pointerId);
      canvas.style.cursor = "grabbing";
    });
    canvas.addEventListener("pointermove", (e) => {
      if (!drag) return;
      state.yaw = drag.yaw + (e.clientX - drag.x) * 0.009;
      state.pitch = clamp(drag.pitch + (e.clientY - drag.y) * 0.007, 0.14, 1.25);
      renderScene();
    });
    const end = () => { drag = null; canvas.style.cursor = ""; };
    canvas.addEventListener("pointerup", end);
    canvas.addEventListener("pointercancel", end);
    canvas.addEventListener("dblclick", resetView);
  }

  function onResize() {
    R.drawSurface(el.surface, state);
    renderAll();
  }

  /* ------------------------------------------------------------------ meta */
  function updateMeta(C) {
    const g = C.grid;
    el.caseName.textContent = C.label;
    el.caseSub.textContent = C.solver;
    el.mDomain.textContent = C.domain.replace(/ \u00D7 /g, "\u00D7");
    el.mGrid.textContent = g.nx + "\u00D7" + g.ny + "\u00D7" + g.nz + " \u00B7 " + g.dx + " mm";
    el.mVoxels.textContent = fmtInt(C.n);
    el.mGt.textContent = C.metrics.gtVolume.toFixed(2) + " % of wall";
    el.mUnits.textContent = C.dUnits + " (" + C.scales.dmin.toFixed(2) + " – " + C.scales.dmax.toFixed(2) + ")";

    const rawCol = RAW_COL[C.id] || "raw mask";
    el.prov.innerHTML =
      "<b>" + fmtInt(C.n) + "</b> voxels · " + g.nx + "×" + g.ny + "×" + g.nz +
      " grid · " + g.dx + " mm spacing.<br>" +
      "Raw mask <code>" + rawCol + "</code> · calibrated = blind 6σ depth calibration.<br>" +
      "Published Dice <b>" + C.metrics.raw.dice.toFixed(3) + "</b> → <b>" +
      C.metrics.cal.dice.toFixed(3) + "</b> (reproduced).";
  }

  /* Flatten the three stage layers into a 2D canvas so the printed plate keeps
     the specimen even when a print engine declines to paint WebGL canvases. */
  let printSnapTimer = 0;
  function captureStage() {
    const base = $("c3d");
    const out = $("printStage");
    if (!base || !out || !base.width || !base.height) return;
    if (out.width !== base.width || out.height !== base.height) {
      out.width = base.width;
      out.height = base.height;
    }
    const ctx = out.getContext("2d");
    ctx.clearRect(0, 0, out.width, out.height);
    ["glow3d", "gl3d", "c3d"].forEach((id) => {
      const src = $(id);
      if (src && src.width && src.height) {
        try { ctx.drawImage(src, 0, 0, out.width, out.height); } catch (e) { /* no-op */ }
      }
    });
  }
  function schedulePrintSnap() {
    if (printMode) return;
    clearTimeout(printSnapTimer);
    printSnapTimer = setTimeout(() => {
      printSnapTimer = 0;
      if (!printMode) captureStage();
    }, 180);
  }

  /* ----------------------------------------------------------------- scene */
  let sceneInfo = { count: 0, predCount: 0, truthCount: 0 };
  let glReady = false;

  function initScene() {
    const glc = $("gl3d");
    glReady = !!(S3D && S3D.init(glc));
    if (!glReady) {
      glc.style.display = "none";
      if (el.glow) el.glow.style.display = "none";
      $("c3d").classList.add("fallback");
      el.viewer.classList.add("fallback");
      if (el.renderMode) el.renderMode.textContent = "Canvas fallback";
    }
  }

  function renderScene() {
    const C = CASES[state.caseIndex];
    const mask = currentMask(C);
    if (glReady) {
      sceneInfo = S3D.render($("gl3d"), $("c3d"), C, state, mask, el.glow);
    } else {
      sceneInfo = R.drawScene($("c3d"), C, state);
    }

    const noData = !(sceneInfo && sceneInfo.count > 0);
    el.emptyMsg.hidden = !noData;
    if (noData) {
      el.emptyMsg.textContent = state.view === "truth"
        ? "No ground-truth voxels above this cut"
        : state.view === "pred"
          ? "No predicted voxels at this depth"
          : "No predicted or ground-truth voxels above this cut";
    }

    const predN = sceneInfo.predCount != null ? sceneInfo.predCount : sceneInfo.count;
    const truthN = sceneInfo.truthCount != null ? sceneInfo.truthCount : 0;
    if (state.view === "truth") {
      el.viewerScale.textContent = "z ×" + state.exag.toFixed(1) + " display · " + fmtInt(truthN) + " truth voxels" +
        (glReady ? " · measured rings" : "");
    } else if (isCompare()) {
      el.viewerScale.textContent =
        "z ×" + state.exag.toFixed(1) + " · " + fmtInt(predN) + " predicted · " + fmtInt(truthN) + " truth";
    } else {
      el.viewerScale.textContent = "z ×" + state.exag.toFixed(1) + " display · " + fmtInt(predN) + " predicted voxels" +
        (glReady ? " · measured boundary sites" : "");
    }

    const z = C.zAt(state.cut);
    const cutNote = state.cut < C.grid.nz - 1 ? "cut z ≤ " + z.toFixed(1) + " mm" : "full wall";
    const fieldName = state.field === "cal" ? "Calibrated" : "Raw";
    const thr = state.thrMode;
    const ref = state.view === "truth";
    const cmp = isCompare();

    el.viewer.dataset.mode = state.view;
    el.viewer.dataset.specimen = ref ? "truth" : cmp ? "compare" : state.field;

    if (ref) {
      el.hudKicker.textContent = "Ground truth · reference specimen";
      el.viewerMode.textContent = "Complete reference mask · " + cutNote;
      el.specimenTitle.textContent = "Ground truth reference";
    } else if (cmp) {
      el.hudKicker.textContent = fieldName + " × Ground truth";
      el.viewerMode.textContent = (state.view === "both" ? "Overlay comparison" : "Side-by-side split") +
        (thr ? " · threshold mask" : "") + " · " + cutNote;
      el.specimenTitle.textContent = (thr ? "Threshold" : fieldName) + " × Ground truth";
    } else {
      el.hudKicker.textContent = fieldName + (thr ? " threshold" : " field");
      el.viewerMode.textContent = (thr ? "Thresholded fibrosis" : "Predicted fibrosis") + " · " + cutNote;
      el.specimenTitle.textContent = thr ? "Threshold mask" : fieldName + " fibrosis";
    }

    if (el.stageLegendText) {
      el.stageLegendText.textContent = ref ? "ground truth reference" : thr ? "threshold mask" : "predicted fibrosis";
    }
    if (el.legendPred) {
      el.legendPred.classList.toggle("off", ref);
      el.legendPred.classList.toggle("raw", state.field === "raw" && !ref);
    }
    if (el.stageLegend) el.stageLegend.classList.toggle("truth-mode", ref);
    if (el.figField) {
      const sub = " D<sub>&#8741;</sub>";
      if (ref) el.figField.innerHTML = "ground-truth mask";
      else if (cmp) el.figField.innerHTML = (thr ? "threshold" : state.field === "cal" ? "calibrated" : "raw") + sub + " + ground truth";
      else el.figField.innerHTML = (thr ? "threshold" : state.field === "cal" ? "calibrated" : "raw") + sub;
    }

    updateViewButtons();
    updateCompareActive();
    schedulePrintSnap();
  }

  function renderSlice() {
    const C = CASES[state.caseIndex];
    const cv = el.sliceCanvas;
    const px = Math.max(120, Math.round((cv.clientWidth || 320) * dpr()));
    const truth = state.view === "truth";
    R.drawSlice(cv, C, state, px, { scale: dpr(), mode: truth ? "truth" : "pred" });

    const z = C.zAt(state.sliceZ);
    el.sliceSub.textContent =
      "z = " + z.toFixed(1) + " mm · layer " + (state.sliceZ + 1) + " / " + C.grid.nz +
      (truth ? " · ground truth" : "");

    if (truth) {
      el.sliceNote.textContent =
        "Teal = ground-truth mask; estimated fields are in the comparison row.";
    } else {
      el.sliceNote.textContent =
        (state.heat ? "Background = D∥ field. " : "") +
        "Orange = " + (state.thrMode ? "threshold mask" : "predicted mask") +
        " · dashed outline = ground truth" +
        (C.id === "matlab" ? " · grey cells = voxels absent from the export" : "") + ".";
    }
    if (el.sliceLegendText) {
      el.sliceLegendText.textContent = truth ? "ground truth" : state.thrMode ? "threshold" : "predicted";
      const legend = el.sliceLegendText.closest(".legend");
      if (legend) legend.classList.toggle("truth", truth);
    }
    updateCompareActive();
  }

  function renderStrip() {
    const C = CASES[state.caseIndex];
    const k = dpr();
    const truth = state.view === "truth";
    Array.from(el.strip.querySelectorAll(".thumb")).forEach((btn, i) => {
      btn.classList.toggle("on", i === state.sliceZ);
      const cv = btn.querySelector("canvas");
      const s = Object.assign({}, state, { sliceZ: i });
      R.drawSlice(cv, C, s, Math.round(64 * k), {
        thumb: true, scale: k, mode: truth ? "truth" : "pred"
      });
    });
    if (el.stripNote) {
      el.stripNote.textContent =
        "Layer " + (state.sliceZ + 1) + " / " + C.grid.nz + " · z = " +
        C.zAt(state.sliceZ).toFixed(1) + " mm. Click to inspect.";
    }
  }

  function updateCompareActive() {
    if (!el.compareRow) return;
    const truth = state.view === "truth";
    const comparing = isCompare();
    el.compareRow.querySelectorAll(".cmp").forEach((btn) => {
      const f = btn.dataset.field;
      const on = truth ? f === "truth" : (!comparing && f === state.field && !state.thrMode);
      const source = comparing && f === state.field;
      const included = comparing && f === "truth";
      btn.classList.toggle("on", on);
      btn.classList.toggle("source", source);
      btn.classList.toggle("included", included);
      btn.setAttribute("aria-pressed", on ? "true" : "false");
    });
    if (el.compareSub) {
      const C = CASES[state.caseIndex];
      el.compareSub.textContent = "z = " + C.zAt(state.sliceZ).toFixed(1) + " mm";
    }
  }

  function renderCompareRow() {
    if (!el.compareRow) return;
    const C = CASES[state.caseIndex];
    const k = dpr();
    const jobs = [
      { cv: el.cmpRaw, field: "raw", truth: false },
      { cv: el.cmpCal, field: "cal", truth: false },
      { cv: el.cmpTruth, field: "cal", truth: true }
    ];
    jobs.forEach((job) => {
      if (!job.cv) return;
      const box = Math.max(40, Math.round((job.cv.clientWidth || 64) * k));
      const s = Object.assign({}, state, {
        field: job.field,
        thrMode: false,
        heat: false,
        gt: !job.truth,
        view: "pred"
      });
      R.drawSlice(job.cv, C, s, box, {
        thumb: true,
        scale: k,
        mode: job.truth ? "truth" : "pred"
      });
    });
    updateCompareActive();
  }

  /* --------------------------------------------------------------- metrics */
  function renderMetrics() {
    const C = CASES[state.caseIndex];
    const m = currentMetrics(C);
    const units = C.dUnits;
    const raw = C.metrics.raw;
    const cal = C.metrics.cal;
    const truth = truthMetrics(C);
    const rawVolErr = raw.volume_error != null ? raw.volume_error : raw.volumeError;
    const calVolErr = cal.volume_error != null ? cal.volume_error : cal.volumeError;
    const ref = state.view === "truth";
    const thr = state.thrMode;
    const spec = ref ? "truth" : state.field;
    const specColor = spec === "truth" ? "var(--truth)" : spec === "raw" ? "var(--raw)" : "var(--cal)";

    /* ---- hero Dice and the three first-class specimen bars ---- */
    el.mDice.textContent = m.dice.toFixed(3);
    if (el.dbRaw) el.dbRaw.style.width = (clamp(raw.dice, 0, 1) * 100).toFixed(1) + "%";
    if (el.dbCal) el.dbCal.style.width = (clamp(cal.dice, 0, 1) * 100).toFixed(1) + "%";
    if (el.dbTruth) el.dbTruth.style.width = (clamp(truth.dice, 0, 1) * 100).toFixed(1) + "%";
    if (el.dbValRaw) el.dbValRaw.textContent = raw.dice.toFixed(3);
    if (el.dbValCal) el.dbValCal.textContent = cal.dice.toFixed(3);
    if (el.dbValTruth) el.dbValTruth.textContent = Number(truth.dice).toFixed(3);

    if (el.mDelta) {
      if (ref) {
        el.mDelta.textContent = "Reference mask";
        el.mDelta.classList.remove("neg");
      } else {
        let base, label;
        if (thr) { base = C.metrics[state.field].dice; label = "vs pipeline"; }
        else if (state.field === "raw") { base = cal.dice; label = "vs cal"; }
        else { base = raw.dice; label = "vs raw"; }
        const d = m.dice - base;
        el.mDelta.textContent = (d >= 0 ? "+" : "\u2212") + Math.abs(d).toFixed(3) + " " + label;
        el.mDelta.classList.toggle("neg", d < 0);
      }
    }

    if (el.mChip) {
      if (ref) el.mChip.textContent = "Reference mask · Dice 1";
      else if (thr) el.mChip.textContent = "pipeline " + C.metrics[state.field].dice.toFixed(3);
      else if (state.field === "cal") el.mChip.textContent = "raw " + raw.dice.toFixed(3);
      else el.mChip.textContent = "calibrated " + cal.dice.toFixed(3);
    }

    if (el.metricContext) {
      el.metricContext.textContent = ref
        ? "Ground truth reference"
        : thr ? "Threshold vs ground truth"
          : state.field === "raw" ? "Raw vs ground truth" : "Calibrated vs ground truth";
    }

    /* ---- six readout cards ---- */
    el.mPrec.textContent = m.precision.toFixed(1) + " %";
    el.mRec.textContent = m.recall.toFixed(1) + " %";
    el.mVol.textContent = m.volume.toFixed(2) + " %";
    el.mVolErr.textContent = m.volumeError.toFixed(1) + " %";
    el.mCent.textContent = m.centroid == null ? "\u2014" : m.centroid.toFixed(2) + " mm";
    const maeNA = m.mae == null;
    el.mMae.textContent = maeNA ? "\u2014" : Number(m.mae).toFixed(4) + " " + units;
    el.mMae.classList.toggle("na", maeNA);
    el.mMae.title = maeNA
      ? "D\u2225 MAE is not defined for the ground-truth reference mask"
      : "Mean absolute error of D\u2225 against the reference field";

    if (el.rPrec) el.rPrec.textContent = raw.precision.toFixed(1) + " %";
    if (el.rRec) el.rRec.textContent = raw.recall.toFixed(1) + " %";
    if (el.rVol) el.rVol.textContent = raw.volume.toFixed(2) + " %";
    if (el.rVolErr) el.rVolErr.textContent = rawVolErr.toFixed(1) + " %";
    if (el.rCent) el.rCent.textContent = raw.centroid == null ? "\u2014" : raw.centroid.toFixed(2) + " mm";
    if (el.rMae) el.rMae.textContent = raw.mae == null ? "\u2014" : Number(raw.mae).toFixed(4);

    /* bars show active value / scale; the amber tick marks the Raw baseline */
    const cards = {
      precision: { a: m.precision, rawV: raw.precision, full: 100 },
      recall: { a: m.recall, rawV: raw.recall, full: 100 },
      volume: {
        a: m.volume, rawV: raw.volume,
        full: Math.max(m.volume, raw.volume, cal.volume, truth.volume, 0.001)
      },
      volumeError: {
        a: m.volumeError, rawV: rawVolErr,
        full: Math.max(m.volumeError, rawVolErr, calVolErr, 0.001)
      },
      centroid: {
        a: m.centroid == null ? 0 : m.centroid,
        rawV: raw.centroid == null ? 0 : raw.centroid,
        full: Math.max(m.centroid || 0, raw.centroid || 0, cal.centroid || 0, 0.001)
      },
      mae: {
        a: m.mae == null ? 0 : m.mae,
        rawV: raw.mae == null ? 0 : raw.mae,
        full: Math.max(m.mae == null ? 0 : m.mae, raw.mae || 0, cal.mae || 0, 0.0001)
      }
    };
    Object.keys(cards).forEach((key) => {
      const d = cards[key];
      const fill = document.querySelector('.mc-track > i[data-mc="' + key + '"]');
      const mark = document.querySelector('.mc-track > b[data-mcmark="' + key + '"]');
      if (!fill || !mark) return;
      const card = fill.closest(".metric-card");
      if (card) card.style.setProperty("--mc-color", specColor);
      fill.style.width = (clamp(d.a / d.full, 0, 1) * 100).toFixed(1) + "%";
      mark.style.left = (clamp(d.rawV / d.full, 0, 1) * 100).toFixed(1) + "%";
    });

    /* ---- interpretation line ---- */
    if (ref) {
      el.modeTag.textContent =
        "Ground-truth reference specimen read against itself. D\u2225 MAE is not defined for the reference mask.";
    } else if (thr) {
      el.modeTag.textContent =
        "Threshold mask recomputed in-browser; the pipeline comparison and published values stay unchanged.";
    } else if (state.field === "raw") {
      el.modeTag.textContent =
        "Raw network mask: single global threshold on D\u2225, before any depth calibration.";
    } else {
      el.modeTag.textContent =
        "Blind 6\u03C3 depth calibration; no ground-truth labels used.";
    }

    el.thrVal.textContent = "\u2264 " + state.thr.toFixed(3) + " " + units;
    el.thrTag.textContent = state.thrMode ? "Recomputed in browser" : "Pipeline mask";
    el.thrTag.classList.toggle("recomputed", state.thrMode);

    const z = C.zAt(state.cut);
    const all = state.cut >= C.grid.nz - 1;
    el.depthVal.textContent = all ? "all " + C.grid.nz + " layers" : "\u2264 " + z.toFixed(1) + " mm";
    el.depthNote.textContent = all
      ? "Full wall volume \u2014 drag to peel open."
      : "Layers above z = " + z.toFixed(1) + " mm removed \u00B7 " + (state.cut + 1) + " of " + C.grid.nz + " retained.";

    updateViewButtons();
    renderChart();
  }

  function renderChart() {
    const C = CASES[state.caseIndex];
    const metric = effectiveChart(C);
    updateChartButtons();
    if (el.chartTitle) el.chartTitle.textContent = CHART_LABEL[metric] + " across depth";
    R.drawChart(el.layerChart, C, metric, state, printMode);
  }

  /* ------------------------------------------------------------------- all */
  function paintRange(input) {
    if (!input) return;
    const min = parseFloat(input.min) || 0;
    const max = parseFloat(input.max);
    const v = parseFloat(input.value);
    const p = clamp((v - min) / ((max - min) || 1), 0, 1) * 100;
    input.style.setProperty("--p", p.toFixed(2) + "%");
  }

  function renderAll() {
    paintRange(el.depthSlider);
    paintRange(el.thrSlider);
    renderScene();
    renderSlice();
    renderStrip();
    renderMetrics();
    renderCompareRow();
  }

  /* ------------------------------------------------------------------- run */
  init();
})();
