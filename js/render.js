/* DeepMyo-3D Console - pure canvas renderers (no external dependencies).
   Everything is drawn from the decoded voxel tables; nothing is synthetic. */
(function () {
  "use strict";

  /* --------------------------------------------------------------- palettes */
  const PALETTES = {
    dark: {
      theme: "dark",
      slicePaper: "#0a121a",
      sliceInvalid: "rgba(255,255,255,.035)",
      sliceInk: "224,235,243",
      predFill: "rgba(255,128,78,.50)",
      predFillHeat: "rgba(255,133,82,.34)",
      predLine: "rgba(255,167,120,.92)",
      predLineHeat: "rgba(255,180,130,.96)",
      predHalo: "rgba(255,124,72,.34)",
      truthFill: "rgba(73,223,190,.28)",
      truthLine: "rgba(116,246,222,.96)",
      truthHalo: "rgba(4,10,15,.88)",
      gtLine: "rgba(126,240,220,.92)",
      heatLow: [11, 27, 42],
      heatMid: [26, 103, 124],
      heatHigh: [248, 182, 120],
      heatInvalid: [18, 28, 38],
      chartBg: "#0a1118",
      chartInk: "rgba(181,198,214,.88)",
      chartGrid: "rgba(143,174,203,.13)",
      chartRaw: "rgba(230,176,94,.78)",
      chartCal: "#ff8a5b",
      chartDot: "#0d151e",
      chartMarker: "rgba(92,200,255,.34)",
      chartArea: "255,138,91",
      surfaceA: "rgba(25,41,55,.94)",
      surfaceB: "rgba(10,17,25,.94)",
      surfaceLine: "rgba(92,200,255,.38)",
      surfaceLineSoft: "rgba(92,200,255,.15)",
      surfaceDot: "rgba(130,224,246,.82)",
      surfaceInk: "rgba(222,235,245,.76)",
      fallbackTop: "#0c151f",
      fallbackBottom: "#060b11",
      fallbackSlab: "rgba(151,190,222,.26)",
      fallbackSensor: "rgba(92,200,255,.72)",
      fallbackPlane: "rgba(92,200,255,.26)",
      fallbackAxis: "rgba(214,228,240,.74)",
      predFaces: ["#ff9566", "#ee7244", "#d55a30", "#f58556"],
      truthFaces: ["#6ee7d2", "#40c9b5", "#2aa897", "#56dbc6"]
    },
    light: {
      theme: "light",
      slicePaper: "#f8fafc",
      sliceInvalid: "rgba(22,48,74,.055)",
      sliceInk: "26,44,61",
      predFill: "rgba(213,91,48,.44)",
      predFillHeat: "rgba(213,91,48,.26)",
      predLine: "rgba(170,62,28,.86)",
      predLineHeat: "rgba(160,55,25,.92)",
      predHalo: "rgba(120,52,28,.18)",
      truthFill: "rgba(12,138,124,.24)",
      truthLine: "rgba(8,108,98,.95)",
      truthHalo: "rgba(255,255,255,.92)",
      gtLine: "rgba(9,103,96,.90)",
      heatLow: [232, 242, 248],
      heatMid: [120, 176, 187],
      heatHigh: [214, 91, 52],
      heatInvalid: [226, 234, 241],
      chartBg: "#ffffff",
      chartInk: "rgba(54,79,102,.86)",
      chartGrid: "rgba(22,52,82,.12)",
      chartRaw: "rgba(154,111,45,.78)",
      chartCal: "#d55b30",
      chartDot: "#ffffff",
      chartMarker: "rgba(11,116,181,.30)",
      chartArea: "213,91,48",
      surfaceA: "rgba(255,255,255,.96)",
      surfaceB: "rgba(222,236,246,.96)",
      surfaceLine: "rgba(11,116,181,.40)",
      surfaceLineSoft: "rgba(11,116,181,.16)",
      surfaceDot: "rgba(11,116,181,.68)",
      surfaceInk: "rgba(36,61,84,.72)",
      fallbackTop: "#eef4f8",
      fallbackBottom: "#dbe6ee",
      fallbackSlab: "rgba(30,68,98,.26)",
      fallbackSensor: "rgba(11,116,181,.72)",
      fallbackPlane: "rgba(11,116,181,.24)",
      fallbackAxis: "rgba(40,64,86,.78)",
      predFaces: ["#dc6c42", "#c4532c", "#ab4222", "#cf5f36"],
      truthFaces: ["#45b8aa", "#2d9f93", "#21867d", "#3bada0"]
    }
  };

  const PRINT = {
    theme: "print",
    chartBg: "#FFFFFF",
    chartInk: "rgba(46,62,74,.86)",
    chartGrid: "rgba(20,38,54,.13)",
    chartRaw: "rgba(120,96,66,.72)",
    chartCal: "#c65025",
    chartDot: "#FFFFFF",
    chartMarker: "rgba(20,45,68,.20)",
    chartArea: "198,80,37"
  };

  function themeKey(state) {
    return (state && state.theme) || document.documentElement.getAttribute("data-theme") || "dark";
  }
  function palette(state) {
    return PALETTES[themeKey(state) === "light" ? "light" : "dark"];
  }

  function clamp(v, a, b) { return v < a ? a : v > b ? b : v; }

  function activeMask(C, state) {
    if (state.thrMode && state.thrMask) return state.thrMask;
    return state.field === "cal" ? C.maskCal : C.maskRaw;
  }
  function activeField(C, state) {
    return state.field === "cal" ? C.Dcal : C.Draw;
  }

  /* ------------------------------------------------ ground-truth contours */
  /* Marching squares on a slightly blurred binary mask -> dashed(ish) outline. */
  function buildContours(C) {
    const g = C.grid, nx = g.nx, ny = g.ny, nz = g.nz;
    const layer = nx * ny;
    const out = [];
    const v = new Float32Array(nx * ny);

    for (let k = 0; k < nz; k++) {
      // 3x3 box blur (outside = 0) so the polyline gets diagonal cuts
      for (let j = 0; j < ny; j++) {
        for (let i = 0; i < nx; i++) {
          let s = 0;
          for (let dj = -1; dj <= 1; dj++) {
            for (let di = -1; di <= 1; di++) {
              const ii = i + di, jj = j + dj;
              if (ii < 0 || jj < 0 || ii >= nx || jj >= ny) continue;
              s += C.truth[ii + jj * nx + k * layer] ? 1 : 0;
            }
          }
          v[i + j * nx] = s / 9;
        }
      }

      const segs = [];
      const at = (i, j) => v[i + j * nx];
      for (let j = 0; j < ny - 1; j++) {
        for (let i = 0; i < nx - 1; i++) {
          const a = at(i, j), b = at(i + 1, j), c = at(i + 1, j + 1), d = at(i, j + 1);
          let id = 0;
          if (a > 0.5) id |= 1;
          if (b > 0.5) id |= 2;
          if (c > 0.5) id |= 4;
          if (d > 0.5) id |= 8;
          if (id === 0 || id === 15) continue;

          const eb = () => [i + (0.5 - a) / (b - a || 1e-9), j];
          const er = () => [i + 1, j + (0.5 - b) / (c - b || 1e-9)];
          const et = () => [i + (0.5 - d) / (c - d || 1e-9), j + 1];
          const el = () => [i, j + (0.5 - a) / (d - a || 1e-9)];

          const push = (p, q) => segs.push(p[0], p[1], q[0], q[1]);
          switch (id) {
            case 1: push(el(), eb()); break;
            case 2: push(eb(), er()); break;
            case 3: push(el(), er()); break;
            case 4: push(er(), et()); break;
            case 5: push(el(), eb()); push(er(), et()); break;
            case 6: push(eb(), et()); break;
            case 7: push(el(), et()); break;
            case 8: push(et(), el()); break;
            case 9: push(eb(), et()); break;
            case 10: push(eb(), er()); push(et(), el()); break;
            case 11: push(er(), et()); break;
            case 12: push(el(), er()); break;
            case 13: push(eb(), er()); break;
            case 14: push(el(), eb()); break;
          }
        }
      }
      out.push(segs);
    }
    return out;
  }

  /* ------------------------------------------------ slice renderer */
  let scratch = null;

  /* 3x3 blur of a scalar 2D field, edges clamped */
  function blur2D(f, nx, ny) {
    const out = new Float32Array(nx * ny);
    for (let j = 0; j < ny; j++) {
      for (let i = 0; i < nx; i++) {
        let s = 0;
        for (let dj = -1; dj <= 1; dj++) {
          for (let di = -1; di <= 1; di++) {
            const ii = Math.min(nx - 1, Math.max(0, i + di));
            const jj = Math.min(ny - 1, Math.max(0, j + dj));
            s += f[ii + jj * nx];
          }
        }
        out[i + j * nx] = s / 9;
      }
    }
    return out;
  }

  /* marching squares -> closed loops in grid coordinates */
  function contourLoops(f, nx, ny, iso) {
    iso = iso == null ? 0.5 : iso;
    const segs = [];
    for (let j = 0; j < ny - 1; j++) {
      for (let i = 0; i < nx - 1; i++) {
        const a = f[i + j * nx], b = f[i + 1 + j * nx];
        const c = f[i + 1 + (j + 1) * nx], d = f[i + (j + 1) * nx];
        let id = 0;
        if (a > iso) id |= 1;
        if (b > iso) id |= 2;
        if (c > iso) id |= 4;
        if (d > iso) id |= 8;
        if (id === 0 || id === 15) continue;
        const eb = [i + (iso - a) / (b - a || 1e-9), j];
        const er = [i + 1, j + (iso - b) / (c - b || 1e-9)];
        const et = [i + (iso - d) / (c - d || 1e-9), j + 1];
        const el = [i, j + (iso - a) / (d - a || 1e-9)];
        const push = (p, q) => segs.push([p, q]);
        switch (id) {
          case 1: push(el, eb); break;
          case 2: push(eb, er); break;
          case 3: push(el, er); break;
          case 4: push(er, et); break;
          case 5: push(el, eb); push(er, et); break;
          case 6: push(eb, et); break;
          case 7: push(el, et); break;
          case 8: push(et, el); break;
          case 9: push(eb, et); break;
          case 10: push(eb, er); push(et, el); break;
          case 11: push(er, et); break;
          case 12: push(el, er); break;
          case 13: push(eb, er); break;
          case 14: push(el, eb); break;
        }
      }
    }
    if (!segs.length) return [];

    const key = (p) => Math.round(p[0] * 1e4) + "," + Math.round(p[1] * 1e4);
    const adj = new Map();
    for (let s = 0; s < segs.length; s++) {
      const ka = key(segs[s][0]), kb = key(segs[s][1]);
      if (!adj.has(ka)) adj.set(ka, []);
      if (!adj.has(kb)) adj.set(kb, []);
      adj.get(ka).push(s);
      adj.get(kb).push(s);
    }
    const used = new Uint8Array(segs.length);
    const loops = [];
    for (let s = 0; s < segs.length; s++) {
      if (used[s]) continue;
      used[s] = 1;
      const loop = [segs[s][0].slice(), segs[s][1].slice()];
      let p = segs[s][1];
      let guard = 0;
      while (guard++ < 4000) {
        if (key(p) === key(loop[0])) break;
        const list = adj.get(key(p)) || [];
        let next = -1;
        for (let q = 0; q < list.length; q++) {
          if (!used[list[q]]) { next = list[q]; break; }
        }
        if (next < 0) break;
        used[next] = 1;
        const sg = segs[next];
        p = key(sg[0]) === key(p) ? sg[1] : sg[0];
        loop.push(p.slice());
      }
      if (loop.length > 3) loops.push(loop);
    }
    return loops;
  }

  function loopPath(loops, map) {
    const path = new Path2D();
    for (let l = 0; l < loops.length; l++) {
      const lp = loops[l];
      for (let i = 0; i < lp.length; i++) {
        const p = map(lp[i][0], lp[i][1]);
        if (i === 0) path.moveTo(p[0], p[1]);
        else path.lineTo(p[0], p[1]);
      }
      path.closePath();
    }
    return path;
  }

  function maskLoops(C, iz, predicate) {
    const g = C.grid, nx = g.nx, ny = g.ny;
    const layer = nx * ny;
    const mf = new Float32Array(nx * ny);
    let count = 0;
    for (let j = 0; j < ny; j++) {
      const iy = ny - 1 - j;
      for (let i = 0; i < nx; i++) {
        const id = i + iy * nx + iz * layer;
        const on = C.valid[id] && predicate(id);
        mf[i + j * nx] = on ? 1 : 0;
        if (on) count++;
      }
    }
    const mb = blur2D(mf, nx, ny);
    const px = nx + 2, py = ny + 2;
    const pf = new Float32Array(px * py);
    for (let j = 0; j < ny; j++) {
      for (let i = 0; i < nx; i++) pf[(i + 1) + (j + 1) * px] = mb[i + j * nx];
    }
    return { loops: contourLoops(pf, px, py, 0.5), count, px, py };
  }

  function drawSlice(canvas, C, state, box, opts) {
    opts = opts || {};
    const sc = opts.scale || 1;
    const g = C.grid, nx = g.nx, ny = g.ny, nz = g.nz;
    const layer = nx * ny;
    const iz = clamp(state.sliceZ, 0, nz - 1);
    const mask = activeMask(C, state);
    const field = activeField(C, state);
    const p = palette(state);
    const truthOnly = opts.mode === "truth";

    canvas.width = box;
    canvas.height = box;
    const ctx = canvas.getContext("2d");
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, box, box);

    const pad = opts.thumb ? 2 : box * 0.045;
    const cell = Math.min((box - 2 * pad) / nx, (box - 2 * pad) / ny);
    const ox = (box - cell * nx) / 2;
    const oy = (box - cell * ny) / 2;

    const dmin = C.scales.dmin, dmax = C.scales.dmax;
    const span = dmax - dmin || 1;
    let nMask = 0, nTruth = 0;

    /* --- background: smooth D field (three-stop perceptual ramp) -------- */
    if (state.heat && !truthOnly) {
      if (!scratch) scratch = document.createElement("canvas");
      scratch.width = nx; scratch.height = ny;
      const sctx = scratch.getContext("2d");
      const img = sctx.createImageData(nx, ny);
      const data = img.data;
      for (let j = 0; j < ny; j++) {
        const iy = ny - 1 - j;
        for (let i = 0; i < nx; i++) {
          const id = i + iy * nx + iz * layer;
          const o = 4 * (i + j * nx);
          let r, gg, b;
          if (!C.valid[id]) {
            r = p.heatInvalid[0]; gg = p.heatInvalid[1]; b = p.heatInvalid[2];
          } else {
            const t = clamp((field[id] - dmin) / span, 0, 1);
            let lo, hi, u;
            if (t < 0.5) { lo = p.heatLow; hi = p.heatMid; u = t * 2; }
            else { lo = p.heatMid; hi = p.heatHigh; u = (t - 0.5) * 2; }
            r = lo[0] + (hi[0] - lo[0]) * u;
            gg = lo[1] + (hi[1] - lo[1]) * u;
            b = lo[2] + (hi[2] - lo[2]) * u;
          }
          data[o] = r; data[o + 1] = gg; data[o + 2] = b; data[o + 3] = 255;
        }
      }
      sctx.putImageData(img, 0, 0);
      ctx.imageSmoothingEnabled = true;
      ctx.imageSmoothingQuality = "high";
      ctx.drawImage(scratch, ox, oy, nx * cell, ny * cell);
    } else {
      ctx.fillStyle = p.slicePaper;
      ctx.fillRect(ox, oy, nx * cell, ny * cell);
      if (!opts.thumb) {
        ctx.fillStyle = p.sliceInvalid;
        for (let j = 0; j < ny; j++) {
          const iy = ny - 1 - j;
          for (let i = 0; i < nx; i++) {
            if (C.valid[i + iy * nx + iz * layer]) continue;
            ctx.fillRect(ox + i * cell, oy + j * cell, cell, cell);
          }
        }
      }
    }

    /* --- ground-truth-only plate ----------------------------------------- */
    if (truthOnly) {
      const built = maskLoops(C, iz, (id) => C.truth[id]);
      nTruth = built.count;
      if (built.loops.length) {
        const path = loopPath(built.loops, (gx, gy) => [
          ox + (gx - 1 + 0.5) * cell,
          oy + (ny - 1 - (gy - 1) + 0.5) * cell
        ]);
        ctx.save();
        ctx.beginPath();
        ctx.rect(ox, oy, nx * cell, ny * cell);
        ctx.clip();
        if (!opts.thumb) {
          ctx.shadowColor = p.gtLine;
          ctx.shadowBlur = 7 * sc;
        }
        ctx.fillStyle = p.truthFill;
        ctx.fill(path, "evenodd");
        ctx.restore();
        ctx.strokeStyle = p.truthLine;
        ctx.lineWidth = (opts.thumb ? 1 : 1.35) * sc;
        ctx.lineJoin = "round";
        ctx.stroke(path);
      }
    } else {
      /* --- smooth predicted-mask fill ------------------------------------ */
      const built = maskLoops(C, iz, (id) => mask[id]);
      nMask = built.count;
      if (built.loops.length) {
        const path = loopPath(built.loops, (gx, gy) => [
          ox + (gx - 1 + 0.5) * cell,
          oy + (ny - 1 - (gy - 1) + 0.5) * cell
        ]);
        ctx.save();
        ctx.beginPath();
        ctx.rect(ox, oy, nx * cell, ny * cell);
        ctx.clip();
        ctx.save();
        if (!opts.thumb) {
          ctx.shadowColor = p.predHalo;
          ctx.shadowBlur = 6 * sc;
        }
        ctx.fillStyle = state.heat ? p.predFillHeat : p.predFill;
        ctx.fill(path, "evenodd");
        ctx.restore();

        ctx.strokeStyle = state.heat ? p.predLineHeat : p.predLine;
        ctx.lineWidth = (opts.thumb ? 1 : 1.2) * sc;
        ctx.lineJoin = "round";
        ctx.stroke(path);
        ctx.restore();
      }

      /* --- ground-truth outline (soft halo + dashed line) ---------------- */
      if (state.gt && C.contours && C.contours[iz] && C.contours[iz].length) {
        const segs = C.contours[iz];
        const drawGT = (color, width, dash) => {
          ctx.save();
          ctx.strokeStyle = color;
          ctx.lineWidth = width;
          ctx.setLineDash(dash || []);
          ctx.lineCap = "round";
          ctx.lineJoin = "round";
          ctx.beginPath();
          for (let s = 0; s < segs.length; s += 4) {
            const x1 = ox + (segs[s] + 0.5) * cell;
            const y1 = oy + (ny - 1 - segs[s + 1] + 0.5) * cell;
            const x2 = ox + (segs[s + 2] + 0.5) * cell;
            const y2 = oy + (ny - 1 - segs[s + 3] + 0.5) * cell;
            ctx.moveTo(x1, y1); ctx.lineTo(x2, y2);
          }
          ctx.stroke();
          ctx.restore();
        };
        if (!opts.thumb) drawGT(p.truthHalo, 3.6 * sc);
        drawGT(p.gtLine, (opts.thumb ? 1.3 : 1.7) * sc, [4 * sc, 3 * sc]);
      }
    }

    /* count truth so the empty-state message is accurate */
    if (!truthOnly) {
      for (let j = 0; j < ny; j++) {
        const iy = ny - 1 - j;
        for (let i = 0; i < nx; i++) {
          const id = i + iy * nx + iz * layer;
          if (C.valid[id] && C.truth[id]) nTruth++;
        }
      }
    }

    /* --- frame, scale bar, heat legend ----------------------------------- */
    if (!opts.thumb) {
      ctx.strokeStyle = "rgba(" + p.sliceInk + ",.10)";
      ctx.lineWidth = 1;
      ctx.strokeRect(ox + 0.5, oy + 0.5, nx * cell - 1, ny * cell - 1);

      const want = [1, 2, 5, 10, 20];
      let barMm = want[0];
      for (const w of want) {
        if ((w / g.dx) * cell <= box * 0.32) barMm = w;
      }
      const barPx = (barMm / g.dx) * cell;
      const bx = ox + 12 * sc, by = oy + ny * cell - 14 * sc;
      ctx.strokeStyle = "rgba(" + p.sliceInk + ",.55)";
      ctx.lineWidth = 1.6 * sc;
      ctx.lineCap = "round";
      ctx.beginPath();
      ctx.moveTo(bx, by); ctx.lineTo(bx + barPx, by);
      ctx.moveTo(bx, by - 4 * sc); ctx.lineTo(bx, by + 4 * sc);
      ctx.moveTo(bx + barPx, by - 4 * sc); ctx.lineTo(bx + barPx, by + 4 * sc);
      ctx.stroke();
      ctx.fillStyle = "rgba(" + p.sliceInk + ",.60)";
      ctx.font = "600 " + Math.round(box * 0.027) + "px 'Segoe UI',system-ui,sans-serif";
      ctx.textAlign = "left";
      ctx.fillText(barMm + " mm", bx, by - 8 * sc);

      if (state.heat && !truthOnly) {
        const lw = 54 * sc, lh = 5 * sc;
        const lx = ox + nx * cell - lw - 12 * sc, ly = oy + ny * cell - 16 * sc;
        const lg = ctx.createLinearGradient(lx, 0, lx + lw, 0);
        lg.addColorStop(0, "rgb(" + p.heatLow.join(",") + ")");
        lg.addColorStop(0.5, "rgb(" + p.heatMid.join(",") + ")");
        lg.addColorStop(1, "rgb(" + p.heatHigh.join(",") + ")");
        ctx.fillStyle = lg;
        ctx.fillRect(lx, ly, lw, lh);
        ctx.strokeStyle = "rgba(" + p.sliceInk + ",.18)";
        ctx.lineWidth = 1;
        ctx.strokeRect(lx + 0.5, ly + 0.5, lw - 1, lh - 1);
        ctx.fillStyle = "rgba(" + p.sliceInk + ",.55)";
        ctx.font = "600 " + Math.round(box * 0.026) + "px 'Segoe UI',system-ui,sans-serif";
        ctx.fillText("D\u2225 low", lx, ly - 4 * sc);
        ctx.textAlign = "right";
        ctx.fillText("high", lx + lw, ly - 4 * sc);
        ctx.textAlign = "left";
      }
    }

    if ((truthOnly ? nTruth : nMask) === 0) {
      ctx.fillStyle = "rgba(" + p.sliceInk + ",.40)";
      ctx.font = "600 " + (opts.thumb ? 8 : 11) + "px 'Segoe UI',system-ui,sans-serif";
      ctx.textAlign = "center";
      ctx.fillText(truthOnly ? "no truth" : "no scar", ox + (nx * cell) / 2, oy + (ny * cell) / 2 + 3 * sc);
      ctx.textAlign = "left";
    }

    return { iz, cell, nMask, nTruth };
  }

  /* ------------------------------------------------ 3D scene (fallback) */
  function cross(a, b) {
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  }
  function norm(a) {
    const l = Math.hypot(a[0], a[1], a[2]) || 1;
    return [a[0] / l, a[1] / l, a[2] / l];
  }

  function drawFallbackBlock(ctx, C, state, mask, box, p, colors) {
    const g = C.grid;
    const ex = state.exag;
    const extX = g.nx * g.dx, extY = g.ny * g.dy, extZ = g.nz * g.dz * ex;
    const hx = extX / 2, hy = extY / 2, hz = extZ / 2;

    const az = state.yaw, el = state.pitch;
    const camx = Math.cos(el) * Math.sin(az);
    const camy = -Math.cos(el) * Math.cos(az);
    const camz = Math.sin(el);
    const f = norm([-camx, -camy, -camz]);
    const r = norm(cross(f, [0, 0, 1]));
    const u = cross(r, f);

    const R = 0.5 * Math.hypot(extX, extY, extZ);
    const scale = (0.5 * Math.min(box.w, box.h)) / R;
    const cx = box.x + box.w / 2, cy = box.y + box.h / 2 + 4;

    const project = (x, y, z) => [
      cx + (x * r[0] + y * r[1] + z * r[2]) * scale,
      cy - (x * u[0] + y * u[1] + z * u[2]) * scale,
      x * f[0] + y * f[1] + z * f[2]
    ];

    /* tissue bounding box, faintly */
    const corners = [];
    for (let b = 0; b < 8; b++) {
      corners.push(project((b & 1 ? hx : -hx), (b & 2 ? hy : -hy), (b & 4 ? hz : -hz)));
    }
    const edges = [[0,1],[1,3],[3,2],[2,0],[4,5],[5,7],[7,6],[6,4],[0,4],[1,5],[2,6],[3,7]];
    ctx.strokeStyle = p.fallbackSlab;
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (const e of edges) {
      ctx.moveTo(corners[e[0]][0], corners[e[0]][1]);
      ctx.lineTo(corners[e[1]][0], corners[e[1]][1]);
    }
    ctx.stroke();

    /* measurement plane + sensor lattice */
    const top = [
      project(-hx, -hy, hz), project(hx, -hy, hz), project(hx, hy, hz), project(-hx, hy, hz)
    ];
    ctx.save();
    ctx.setLineDash([5, 4]);
    ctx.strokeStyle = p.fallbackPlane;
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.moveTo(top[0][0], top[0][1]);
    for (let i = 1; i < 4; i++) ctx.lineTo(top[i][0], top[i][1]);
    ctx.closePath();
    ctx.stroke();
    ctx.restore();

    ctx.fillStyle = p.fallbackSensor;
    const NX = 7, NY = 7;
    for (let j = 0; j < NY; j++) {
      for (let i = 0; i < NX; i++) {
        const px = -hx * 0.84 + (i / (NX - 1)) * hx * 1.68;
        const py = -hy * 0.84 + (j / (NY - 1)) * hy * 1.68;
        const q = project(px, py, hz + 0.001);
        ctx.beginPath();
        ctx.arc(q[0], q[1], 1.4, 0, Math.PI * 2);
        ctx.fill();
      }
    }

    /* voxels, painter-sorted */
    const kMax = clamp(state.cut, 0, g.nz - 1);
    const list = [];
    for (let k = 0; k <= kMax; k++) {
      for (let j = 0; j < g.ny; j++) {
        for (let i = 0; i < g.nx; i++) {
          const id = i + j * g.nx + k * g.nx * g.ny;
          if (!mask[id] || !C.valid[id]) continue;
          const x = (i - (g.nx - 1) / 2) * g.dx;
          const y = (j - (g.ny - 1) / 2) * g.dy;
          const z = (k - (g.nz - 1) / 2) * g.dz * ex;
          const q = project(x, y, z);
          list.push({ sx: q[0], sy: q[1], d: q[2] });
        }
      }
    }
    list.sort((a, b) => b.d - a.d);

    const ghx = g.dx * 0.46, ghy = g.dy * 0.46, ghz = g.dz * ex * 0.46;
    const off = [];
    for (let b = 0; b < 8; b++) {
      const ox = b & 1 ? ghx : -ghx;
      const oy = b & 2 ? ghy : -ghy;
      const oz = b & 4 ? ghz : -ghz;
      off.push([
        (ox * r[0] + oy * r[1] + oz * r[2]) * scale,
        -(ox * u[0] + oy * u[1] + oz * u[2]) * scale
      ]);
    }

    const F_TOP = [4, 5, 7, 6];
    const F_XP = [1, 3, 7, 5], F_XN = [0, 2, 6, 4];
    const F_YP = [2, 3, 7, 6], F_YN = [0, 1, 5, 4];
    const faces = [
      { i: F_TOP, c: colors[0] },
      { i: camx > 0 ? F_XP : F_XN, c: colors[1] },
      { i: camy > 0 ? F_YP : F_YN, c: colors[2] }
    ];

    for (const vox of list) {
      const x0 = vox.sx, y0 = vox.sy;
      for (const face of faces) {
        const idx = face.i;
        const a = off[idx[0]], b2 = off[idx[1]], c2 = off[idx[2]], d2 = off[idx[3]];
        ctx.beginPath();
        ctx.moveTo(x0 + a[0], y0 + a[1]);
        ctx.lineTo(x0 + b2[0], y0 + b2[1]);
        ctx.lineTo(x0 + c2[0], y0 + c2[1]);
        ctx.lineTo(x0 + d2[0], y0 + d2[1]);
        ctx.closePath();
        ctx.fillStyle = face.c;
        ctx.fill();
      }
    }

    /* cut plane when peeling */
    if (kMax < g.nz - 1) {
      const zc = (kMax - (g.nz - 1) / 2) * g.dz * ex + (g.dz * ex) / 2;
      const cp = [
        project(-hx, -hy, zc), project(hx, -hy, zc), project(hx, hy, zc), project(-hx, hy, zc)
      ];
      ctx.save();
      ctx.setLineDash([4, 4]);
      ctx.strokeStyle = p.fallbackPlane;
      ctx.beginPath();
      ctx.moveTo(cp[0][0], cp[0][1]);
      for (let i = 1; i < 4; i++) ctx.lineTo(cp[i][0], cp[i][1]);
      ctx.closePath();
      ctx.stroke();
      ctx.restore();
    }

    return list.length;
  }

  function drawScene(canvas, C, state) {
    const host = canvas.parentElement;
    const W = Math.max(240, host.clientWidth);
    const H = Math.max(240, host.clientHeight);
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    if (canvas.width !== Math.round(W * dpr) || canvas.height !== Math.round(H * dpr)) {
      canvas.width = Math.round(W * dpr);
      canvas.height = Math.round(H * dpr);
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, W, H);

    const p = palette(state);
    const bg = ctx.createLinearGradient(0, 0, 0, H);
    bg.addColorStop(0, p.fallbackTop);
    bg.addColorStop(1, p.fallbackBottom);
    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, W, H);

    const view = state.view || "pred";
    const mask = activeMask(C, state);
    let count = 0;

    if (view === "split") {
      const halfW = W / 2;
      count += drawFallbackBlock(ctx, C, state, mask, { x: 0, y: 0, w: halfW, h: H }, p, p.predFaces);
      count += drawFallbackBlock(ctx, C, state, C.truth, { x: halfW, y: 0, w: halfW, h: H }, p, p.truthFaces);
      ctx.strokeStyle = p.fallbackSlab;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(halfW + .5, 16);
      ctx.lineTo(halfW + .5, H - 16);
      ctx.stroke();
      ctx.fillStyle = p.fallbackAxis;
      ctx.textBaseline = "alphabetic";
      ctx.font = "600 8px 'Cascadia Mono',Consolas,monospace";
      const ly = H - 25;
      ctx.textAlign = "right";
      ctx.fillText(state.field === "raw" ? "RAW" : "CALIBRATED", halfW - 18, ly);
      ctx.textAlign = "left";
      ctx.fillText("GROUND TRUTH", halfW + 18, ly);
      ctx.textAlign = "left";
    } else if (view === "truth") {
      count = drawFallbackBlock(ctx, C, state, C.truth, { x: 0, y: 0, w: W, h: H }, p, p.truthFaces);
    } else if (view === "both") {
      drawFallbackBlock(ctx, C, state, C.truth, { x: 0, y: 0, w: W, h: H }, p, p.truthFaces);
      count = drawFallbackBlock(ctx, C, state, mask, { x: 0, y: 0, w: W, h: H }, p, p.predFaces);
    } else {
      count = drawFallbackBlock(ctx, C, state, mask, { x: 0, y: 0, w: W, h: H }, p, p.predFaces);
    }

    return { count, predCount: count, truthCount: count, mode: view };
  }

  /* ------------------------------------------------ surface schematic */
  /* a gently warped tissue boundary with sparse measurement sites. The
     schematic follows the active colour theme so it sits naturally in the rail. */
  function drawSurface(canvas, state) {
    const host = canvas.parentElement;
    const cs = window.getComputedStyle(host);
    const inset = (parseFloat(cs.paddingLeft) || 0) + (parseFloat(cs.paddingRight) || 0);
    const W = Math.max(140, host.clientWidth - inset - 2);
    const H = 50;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const p = palette(state || { theme: document.documentElement.getAttribute("data-theme") || "dark" });
    canvas.width = Math.round(W * dpr);
    canvas.height = Math.round(H * dpr);
    canvas.style.width = W + "px";
    canvas.style.height = H + "px";
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, W, H);

    const TL = [W * 0.13, H * 0.37], TR = [W * 0.86, H * 0.24];
    const BR = [W * 0.80, H * 0.78], BL = [W * 0.08, H * 0.70];
    const map = (u, v) => {
      const x = (1 - u) * (1 - v) * TL[0] + u * (1 - v) * TR[0] + u * v * BR[0] + (1 - u) * v * BL[0];
      const y = (1 - u) * (1 - v) * TL[1] + u * (1 - v) * TR[1] + u * v * BR[1] + (1 - u) * v * BL[1];
      return [x, y - Math.sin(Math.PI * u) * Math.sin(Math.PI * v) * H * 0.075];
    };
    const edge = (steps, fn) => {
      const pts = [];
      for (let i = 0; i <= steps; i++) pts.push(fn(i / steps));
      return pts;
    };
    const trace = (pts) => {
      ctx.beginPath();
      pts.forEach((q, i) => (i ? ctx.lineTo(q[0], q[1]) : ctx.moveTo(q[0], q[1])));
    };
    const outline = [
      ...edge(30, (t) => map(t, 0)),
      ...edge(16, (t) => map(1, t)).slice(1),
      ...edge(30, (t) => map(1 - t, 1)).slice(1),
      ...edge(16, (t) => map(0, 1 - t)).slice(1)
    ];
    const path = new Path2D();
    outline.forEach((q, i) => (i ? path.lineTo(q[0], q[1]) : path.moveTo(q[0], q[1])));
    path.closePath();

    ctx.save();
    ctx.shadowColor = "rgba(0,0,0,.22)";
    ctx.shadowBlur = 10;
    ctx.shadowOffsetY = 4;
    const fill = ctx.createLinearGradient(0, TL[1], 0, BR[1]);
    fill.addColorStop(0, p.surfaceA);
    fill.addColorStop(1, p.surfaceB);
    ctx.fillStyle = fill;
    ctx.fill(path);
    ctx.restore();

    ctx.strokeStyle = p.surfaceLine;
    ctx.lineWidth = 1.05;
    ctx.lineJoin = "round";
    ctx.stroke(path);

    ctx.save();
    ctx.clip(path);
    ctx.strokeStyle = p.surfaceLineSoft;
    ctx.lineWidth = 1;
    for (let c = 1; c < 4; c++) {
      const u = c / 4;
      trace(edge(24, (t) => map(u, t)));
      ctx.stroke();
    }
    for (let c = 1; c < 3; c++) {
      const v = c / 3;
      trace(edge(36, (t) => map(t, v)));
      ctx.stroke();
    }
    ctx.restore();

    ctx.save();
    const dotCol = p.surfaceDot;
    for (let j = 0; j < 4; j++) {
      for (let i = 0; i < 7; i++) {
        const q = map(0.055 + i * 0.148, 0.17 + j * 0.22);
        ctx.beginPath();
        ctx.arc(q[0], q[1], 2.1, 0, Math.PI * 2);
        ctx.fillStyle = "rgba(0,0,0,.20)";
        ctx.fill();
        ctx.beginPath();
        ctx.arc(q[0], q[1], 1.35, 0, Math.PI * 2);
        ctx.fillStyle = dotCol;
        ctx.fill();
      }
    }
    ctx.restore();

    ctx.fillStyle = p.surfaceInk;
    ctx.font = "600 9px 'Segoe UI',system-ui,sans-serif";
    ctx.fillText("\u2202\u03A9", 1, 11);
    ctx.font = "500 6.4px 'Cascadia Mono',Consolas,monospace";
    ctx.textAlign = "right";
    ctx.fillText("BOUNDARY SAMPLES", W - 1, 10);
    ctx.textAlign = "left";
  }

  /* ------------------------------------------------ metric chart */
  function drawChart(canvas, C, metric, state, printMode) {
    metric = metric || "recall";
    const W = Math.max(140, canvas.clientWidth || 300);
    const H = Math.max(40, canvas.clientHeight || 80);
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.round(W * dpr);
    canvas.height = Math.round(H * dpr);
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, W, H);

    const p = printMode ? PRINT : palette(state);
    const max = metric === "dice" ? 1 : 100;
    const fmt = (v) => metric === "dice" ? v.toFixed(1) : String(v);

    ctx.fillStyle = p.chartBg;
    ctx.fillRect(0, 0, W, H);

    const padL = 27, padR = 9, padT = 8, padB = 18;
    const nz = C.layers.length;
    const xOf = (i) => padL + (nz > 1 ? i / (nz - 1) : 0) * (W - padL - padR);
    const yOf = (v) => padT + (1 - clamp(v, 0, max) / max) * (H - padT - padB);

    /* horizontal guides and tick labels */
    ctx.lineWidth = 1;
    ctx.font = "500 8px 'Cascadia Mono',Consolas,monospace";
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    const ticks = metric === "dice" ? [0, 0.5, 1] : [0, 50, 100];
    for (const v of ticks) {
      const y = Math.round(yOf(v)) + 0.5;
      ctx.strokeStyle = p.chartGrid;
      ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(W - padR, y); ctx.stroke();
      ctx.fillStyle = p.chartInk;
      ctx.fillText(fmt(v), padL - 5, y);
    }
    ctx.textAlign = "left";

    /* luminous active-layer band */
    if (state && state.sliceZ != null) {
      const i = clamp(Math.round(state.sliceZ), 0, nz - 1);
      const x = xOf(i);
      const half = Math.min(11, (W - padL - padR) / Math.max(1, nz * 2));
      const markerBase = p.chartMarker.replace(/[\d.]+\)$/, "");
      const band = ctx.createLinearGradient(x - half, 0, x + half, 0);
      band.addColorStop(0, markerBase + "0)");
      band.addColorStop(0.5, markerBase + "0.18)");
      band.addColorStop(1, markerBase + "0)");
      ctx.fillStyle = band;
      ctx.fillRect(x - half, padT, half * 2, H - padT - padB);

      ctx.save();
      ctx.strokeStyle = p.chartMarker;
      ctx.lineWidth = 1;
      ctx.setLineDash([3, 3]);
      ctx.beginPath(); ctx.moveTo(x + 0.5, padT); ctx.lineTo(x + 0.5, H - padB); ctx.stroke();
      ctx.restore();
    }

    /* calibrated area under the curve */
    const calPts = [];
    for (let i = 0; i < nz; i++) {
      const d = C.layers[i].cal;
      if (d) calPts.push([xOf(i), yOf(d[metric])]);
    }
    if (calPts.length > 1) {
      const y0 = yOf(0);
      const grd = ctx.createLinearGradient(0, padT, 0, y0);
      grd.addColorStop(0, "rgba(" + p.chartArea + ",.24)");
      grd.addColorStop(1, "rgba(" + p.chartArea + ",.015)");
      ctx.beginPath();
      ctx.moveTo(calPts[0][0], y0);
      for (const q of calPts) ctx.lineTo(q[0], q[1]);
      ctx.lineTo(calPts[calPts.length - 1][0], y0);
      ctx.closePath();
      ctx.fillStyle = grd;
      ctx.fill();
    }

    function drawSeries(which, color, dash, width, filled) {
      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = width;
      ctx.setLineDash(dash);
      ctx.lineJoin = "round";
      ctx.lineCap = "round";
      if (filled && !printMode) {
        ctx.shadowColor = "rgba(" + p.chartArea + ",.35)";
        ctx.shadowBlur = 7;
      }
      let started = false, startedAny = false;
      ctx.beginPath();
      for (let i = 0; i < nz; i++) {
        const d = C.layers[i][which];
        if (!d) { started = false; continue; }
        const x = xOf(i), y = yOf(d[metric]);
        if (!started) { ctx.moveTo(x, y); started = true; startedAny = true; }
        else ctx.lineTo(x, y);
      }
      if (startedAny) ctx.stroke();
      ctx.restore();

      for (let i = 0; i < nz; i++) {
        const d = C.layers[i][which];
        if (!d) continue;
        const x = xOf(i), y = yOf(d[metric]);
        const active = state && Math.round(state.sliceZ) === i;
        if (active) {
          ctx.beginPath();
          ctx.arc(x, y, 6.5, 0, Math.PI * 2);
          ctx.fillStyle = "rgba(" + p.chartArea + ",.18)";
          ctx.fill();
        }
        ctx.beginPath();
        ctx.arc(x, y, filled ? 3.0 : 2.5, 0, Math.PI * 2);
        ctx.fillStyle = filled ? color : p.chartDot;
        ctx.fill();
        if (!filled) {
          ctx.lineWidth = 1.4;
          ctx.strokeStyle = color;
          ctx.stroke();
        } else if (!printMode) {
          ctx.lineWidth = 1.2;
          ctx.strokeStyle = p.chartDot;
          ctx.stroke();
        }
        if (active) {
          ctx.beginPath();
          ctx.arc(x, y, 4.9, 0, Math.PI * 2);
          ctx.strokeStyle = filled ? color : p.chartInk;
          ctx.lineWidth = 1.2;
          ctx.stroke();
        }
      }
    }

    drawSeries("raw", p.chartRaw, [3.5, 3], 1.35, false);
    drawSeries("cal", p.chartCal, [], 2.15, true);

    /* layer ticks */
    ctx.fillStyle = p.chartInk;
    ctx.font = "500 7.5px 'Cascadia Mono',Consolas,monospace";
    ctx.textAlign = "center";
    ctx.textBaseline = "alphabetic";
    for (let i = 0; i < nz; i++) {
      if (nz > 9 && i % 2) continue;
      const x = xOf(i);
      ctx.fillText(C.layers[i].z.toFixed(1), Math.max(padL, Math.min(W - padR, x)), H - 4);
    }
    ctx.textAlign = "left";
  }

  function chartLayerAt(canvas, C, clientX) {
    const rect = canvas.getBoundingClientRect();
    const W = Math.max(140, rect.width || 300);
    const padL = 27, padR = 9;
    const nz = C.layers.length;
    const t = clamp((clientX - rect.left - padL) / ((W - padL - padR) || 1), 0, 1);
    return Math.round(t * (nz - 1));
  }

  window.DMRender = {
    buildContours, drawSlice, drawScene, drawSurface, drawChart, chartLayerAt,
    activeMask, palette
  };
})();
