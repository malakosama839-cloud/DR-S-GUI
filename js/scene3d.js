/* DeepMyo-3D Console â€” smooth WebGL scene (no dependencies).

   Turns the binary predicted mask into an organic, smoothly shaded surface
   (marching tetrahedra on a Gaussian-smoothed density field) and draws it
   inside a soft glass slab. The cut plane is clipped in the shader and the
   exposed cross-section is drawn as a smooth cap on a 2D overlay.

   Everything is still derived from the exported voxel tables. The surface is
   a display-level reconstruction of the mask, not new data. */
(function () {
  "use strict";

  const ISO = 0.5;

  /* cube corners + 6-tet decomposition around the 0-6 diagonal */
  const CORNERS = [
    [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
    [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]
  ];
  const TETS = [
    [0, 1, 2, 6], [0, 2, 3, 6], [0, 3, 7, 6], [0, 7, 4, 6], [0, 4, 5, 6], [0, 5, 1, 6]
  ];

  /* ------------------------------------------------------------------ math */
  function norm3(a) {
    const l = Math.hypot(a[0], a[1], a[2]) || 1;
    return [a[0] / l, a[1] / l, a[2] / l];
  }
  function cross(a, b) {
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  }
  function dot(a, b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }

  /* ------------------------------------------------------------- smoothing */
  function smoothAxis(src, dst, nx, ny, nz, axis) {
    const sxy = nx * ny;
    for (let k = 0; k < nz; k++) {
      const km = k > 0 ? k - 1 : 0, kp = k < nz - 1 ? k + 1 : nz - 1;
      for (let j = 0; j < ny; j++) {
        const jm = j > 0 ? j - 1 : 0, jp = j < ny - 1 ? j + 1 : ny - 1;
        for (let i = 0; i < nx; i++) {
          const im = i > 0 ? i - 1 : 0, ip = i < nx - 1 ? i + 1 : nx - 1;
          const idx = i + j * nx + k * sxy;
          let a, b, c;
          if (axis === 0) {
            a = src[im + j * nx + k * sxy];
            b = src[idx];
            c = src[ip + j * nx + k * sxy];
          } else if (axis === 1) {
            a = src[i + jm * nx + k * sxy];
            b = src[idx];
            c = src[i + jp * nx + k * sxy];
          } else {
            a = src[i + j * nx + km * sxy];
            b = src[idx];
            c = src[i + j * nx + kp * sxy];
          }
          dst[idx] = (a + 2 * b + c) * 0.25;
        }
      }
    }
  }

  function buildDensity(C, mask) {
    const g = C.grid, nx = g.nx, ny = g.ny, nz = g.nz;
    const sxy = nx * ny;
    const px = nx + 2, py = ny + 2, pz = nz + 2;
    const pxy = px * py;
    const a = new Float32Array(px * py * pz);
    const b = new Float32Array(px * py * pz);
    for (let k = 0; k < nz; k++) {
      for (let j = 0; j < ny; j++) {
        for (let i = 0; i < nx; i++) {
          const id = i + j * nx + k * sxy;
          if (C.valid[id] && mask[id]) a[(i + 1) + (j + 1) * px + (k + 1) * pxy] = 1;
        }
      }
    }
    for (let q = 0; q < 3; q++) {
      smoothAxis(a, b, px, py, pz, 0);
      smoothAxis(b, a, px, py, pz, 1);
      smoothAxis(a, b, px, py, pz, 2);
      a.set(b);
    }
    return { data: a, nx: px, ny: py, nz: pz };
  }

  /* outward (decreasing density) gradients in index space */
  function buildGrad(dens, pd) {
    const nx = pd.nx, ny = pd.ny, nz = pd.nz, sxy = nx * ny;
    const out = new Float32Array(nx * ny * nz * 3);
    for (let k = 0; k < nz; k++) {
      for (let j = 0; j < ny; j++) {
        for (let i = 0; i < nx; i++) {
          const idx = i + j * nx + k * sxy;
          const im = i > 0 ? i - 1 : i, ip = i < nx - 1 ? i + 1 : i;
          const jm = j > 0 ? j - 1 : j, jp = j < ny - 1 ? j + 1 : j;
          const km = k > 0 ? k - 1 : k, kp = k < nz - 1 ? k + 1 : k;
          out[idx * 3] = -(dens[ip + j * nx + k * sxy] - dens[im + j * nx + k * sxy]) / ((ip - im) || 1);
          out[idx * 3 + 1] = -(dens[i + jp * nx + k * sxy] - dens[i + jm * nx + k * sxy]) / ((jp - jm) || 1);
          out[idx * 3 + 2] = -(dens[i + j * nx + kp * sxy] - dens[i + j * nx + km * sxy]) / ((kp - km) || 1);
        }
      }
    }
    return out;
  }

  function sampleDens(dens, nx, ny, nz, x, y, z) {
    if (x < 0 || y < 0 || z < 0 || x > nx - 1 || y > ny - 1 || z > nz - 1) return 0;
    let i0 = Math.floor(x), j0 = Math.floor(y), k0 = Math.floor(z);
    if (i0 > nx - 2) i0 = nx - 2;
    if (j0 > ny - 2) j0 = ny - 2;
    if (k0 > nz - 2) k0 = nz - 2;
    if (i0 < 0) i0 = 0; if (j0 < 0) j0 = 0; if (k0 < 0) k0 = 0;
    const fx = x - i0, fy = y - j0, fz = z - k0;
    const sxy = nx * ny;
    const c000 = dens[i0 + j0 * nx + k0 * sxy];
    const c100 = dens[i0 + 1 + j0 * nx + k0 * sxy];
    const c010 = dens[i0 + (j0 + 1) * nx + k0 * sxy];
    const c110 = dens[i0 + 1 + (j0 + 1) * nx + k0 * sxy];
    const c001 = dens[i0 + j0 * nx + (k0 + 1) * sxy];
    const c101 = dens[i0 + 1 + j0 * nx + (k0 + 1) * sxy];
    const c011 = dens[i0 + (j0 + 1) * nx + (k0 + 1) * sxy];
    const c111 = dens[i0 + 1 + (j0 + 1) * nx + (k0 + 1) * sxy];
    const x00 = c000 + (c100 - c000) * fx, x10 = c010 + (c110 - c010) * fx;
    const x01 = c001 + (c101 - c001) * fx, x11 = c011 + (c111 - c011) * fx;
    const y0 = x00 + (x10 - x00) * fy, y1 = x01 + (x11 - x01) * fy;
    return y0 + (y1 - y0) * fz;
  }

  function aoAt(dens, nx, ny, nz, x, y, z, n) {
    const d = [0.65, 1.35, 2.2], w = [0.55, 0.30, 0.15];
    let occ = 0;
    for (let s = 0; s < 3; s++) {
      const f = sampleDens(dens, nx, ny, nz,
        x + n[0] * d[s], y + n[1] * d[s], z + n[2] * d[s]);
      if (f > 0) occ += f * w[s];
    }
    return Math.max(0.36, Math.min(1, 1 - 1.05 * occ));
  }

  /* --------------------------------------------------------------- meshing */
  const pbuf = [];
  for (let i = 0; i < 4; i++) pbuf.push({ x: 0, y: 0, z: 0, gx: 0, gy: 0, gz: 0, nx: 0, ny: 0, nz: 0 });

  function buildMesh(C, densObj, grad, ex) {
    const g = C.grid, nx = g.nx, ny = g.ny, nz = g.nz;
    const dens = densObj.data, px = densObj.nx, py = densObj.ny, pz = densObj.nz;
    const pxy = px * py;
    const dx = g.dx, dy = g.dy, dz = g.dz, sz = dz * ex;
    const cx = (nx - 1) / 2, cy = (ny - 1) / 2, cz = (nz - 1) / 2;

    let cap = 1 << 15;
    let pos = new Float32Array(cap * 3);
    let nrm = new Float32Array(cap * 3);
    let aoA = new Float32Array(cap);
    let nv = 0;

    function grow() {
      cap *= 2;
      const p2 = new Float32Array(cap * 3); p2.set(pos); pos = p2;
      const n2 = new Float32Array(cap * 3); n2.set(nrm); nrm = n2;
      const a2 = new Float32Array(cap); a2.set(aoA); aoA = a2;
    }

    const v = new Float32Array(8);
    const GX = new Float32Array(8), GY = new Float32Array(8), GZ = new Float32Array(8);
    const GI = new Int32Array(8);

    function emit(p) {
      if (nv >= cap) grow();
      const o = nv * 3;
      pos[o] = (p.gx - cx) * dx;
      pos[o + 1] = (p.gy - cy) * dy;
      pos[o + 2] = (p.gz - cz) * sz;

      let ax = p.nx / dx, ay = p.ny / dy, az = p.nz / sz;
      const l = Math.hypot(ax, ay, az) || 1;
      nrm[o] = ax / l; nrm[o + 1] = ay / l; nrm[o + 2] = az / l;

      const gl2 = Math.hypot(p.nx, p.ny, p.nz) || 1;
      aoA[nv] = aoAt(dens, px, py, pz, p.gx + 1, p.gy + 1, p.gz + 1,
        [p.nx / gl2, p.ny / gl2, p.nz / gl2]);
      nv++;
    }

    function emitTri(a, b, c) {
      emit(a); emit(b); emit(c);
    }

    /* order the 3-4 points of a tet cut and fan them */
    function emitPoly(n) {
      if (n < 3) return;
      let cx0 = 0, cy0 = 0, cz0 = 0;
      for (let i = 0; i < n; i++) { cx0 += pbuf[i].gx; cy0 += pbuf[i].gy; cz0 += pbuf[i].gz; }
      cx0 /= n; cy0 /= n; cz0 /= n;

      let nx0 = 0, ny0 = 0, nz0 = 0;
      for (let i = 0; i < n; i++) { nx0 += pbuf[i].nx; ny0 += pbuf[i].ny; nz0 += pbuf[i].nz; }
      let nn = norm3([nx0, ny0, nz0]);

      let ux = 1, uy = 0, uz = 0;
      if (Math.abs(nn[0]) > 0.8) { ux = 0; uy = 1; uz = 0; }
      const ud = ux * nn[0] + uy * nn[1] + uz * nn[2];
      ux -= nn[0] * ud; uy -= nn[1] * ud; uz -= nn[2] * ud;
      const ul = Math.hypot(ux, uy, uz) || 1;
      ux /= ul; uy /= ul; uz /= ul;
      const vx = nn[1] * uz - nn[2] * uy;
      const vy = nn[2] * ux - nn[0] * uz;
      const vz = nn[0] * uy - nn[1] * ux;

      const order = [];
      for (let i = 0; i < n; i++) {
        const qx = pbuf[i].gx - cx0, qy = pbuf[i].gy - cy0, qz = pbuf[i].gz - cz0;
        order.push({
          i: i,
          a: Math.atan2(qx * vx + qy * vy + qz * vz, qx * ux + qy * uy + qz * uz)
        });
      }
      order.sort((p, q) => p.a - q.a);
      for (let t = 1; t < n - 1; t++) {
        emitTri(pbuf[order[0].i], pbuf[order[t].i], pbuf[order[t + 1].i]);
      }
    }

    for (let pk = 0; pk < pz - 1; pk++) {
      for (let pj = 0; pj < py - 1; pj++) {
        for (let pi = 0; pi < px - 1; pi++) {
          let any = false, all = true;
          for (let c = 0; c < 8; c++) {
            const o = CORNERS[c];
            const gx = pi + o[0] - 1, gy = pj + o[1] - 1, gz = pk + o[2] - 1;
            const id = (pi + o[0]) + (pj + o[1]) * px + (pk + o[2]) * pxy;
            GI[c] = id;
            GX[c] = gx; GY[c] = gy; GZ[c] = gz;
            v[c] = dens[id];
            const inside = v[c] > ISO;
            if (inside) any = true; else all = false;
          }
          if (!any || all) continue;

          for (let t = 0; t < 6; t++) {
            const T = TETS[t];
            const f0 = v[T[0]], f1 = v[T[1]], f2 = v[T[2]], f3 = v[T[3]];
            const b0 = f0 > ISO, b1 = f1 > ISO, b2 = f2 > ISO, b3 = f3 > ISO;
            const cnt = (b0 ? 1 : 0) + (b1 ? 1 : 0) + (b2 ? 1 : 0) + (b3 ? 1 : 0);
            if (cnt === 0 || cnt === 4) continue;

            const ins = [b0, b1, b2, b3];
            const tv = [f0, f1, f2, f3];
            const tc = [T[0], T[1], T[2], T[3]];
            let np = 0;

            for (let u = 0; u < 4; u++) {
              for (let w = u + 1; w < 4; w++) {
                if (ins[u] === ins[w]) continue;
                const a = tc[u], b = tc[w];
                const fa = tv[u], fb = tv[w];
                let tt = (ISO - fa) / (fb - fa);
                if (!isFinite(tt)) tt = 0.5;
                if (tt < 0) tt = 0; if (tt > 1) tt = 1;
                const p = pbuf[np++];
                p.gx = GX[a] + (GX[b] - GX[a]) * tt;
                p.gy = GY[a] + (GY[b] - GY[a]) * tt;
                p.gz = GZ[a] + (GZ[b] - GZ[a]) * tt;
                p.nx = grad[GI[a] * 3] + (grad[GI[b] * 3] - grad[GI[a] * 3]) * tt;
                p.ny = grad[GI[a] * 3 + 1] + (grad[GI[b] * 3 + 1] - grad[GI[a] * 3 + 1]) * tt;
                p.nz = grad[GI[a] * 3 + 2] + (grad[GI[b] * 3 + 2] - grad[GI[a] * 3 + 2]) * tt;
              }
            }
            emitPoly(np);
          }
        }
      }
    }

    return {
      pos: pos.subarray(0, nv * 3),
      nrm: nrm.subarray(0, nv * 3),
      ao: aoA.subarray(0, nv),
      count: nv / 3
    };
  }

  /* ------------------------------------------- cut cross-section (loops) */
  function marchLoops(f, nx, ny) {
    const segs = [];
    for (let j = 0; j < ny - 1; j++) {
      for (let i = 0; i < nx - 1; i++) {
        const a = f[i + j * nx], b = f[i + 1 + j * nx];
        const c = f[i + 1 + (j + 1) * nx], d = f[i + (j + 1) * nx];
        let id = 0;
        if (a > 0.5) id |= 1;
        if (b > 0.5) id |= 2;
        if (c > 0.5) id |= 4;
        if (d > 0.5) id |= 8;
        if (id === 0 || id === 15) continue;
        const eb = [i + (0.5 - a) / (b - a || 1e-9), j];
        const er = [i + 1, j + (0.5 - b) / (c - b || 1e-9)];
        const et = [i + (0.5 - d) / (c - d || 1e-9), j + 1];
        const el = [i, j + (0.5 - a) / (d - a || 1e-9)];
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

  function buildCap(C, densObj, cut) {
    const px = densObj.nx, py = densObj.ny, pxy = px * py;
    const f = new Float32Array(px * py);
    const a = (cut + 1) * pxy, b = (cut + 2) * pxy;
    for (let i = 0; i < px * py; i++) f[i] = 0.5 * (densObj.data[a + i] + densObj.data[b + i]);
    const loops = marchLoops(f, px, py);
    for (let l = 0; l < loops.length; l++) {
      for (let i = 0; i < loops[l].length; i++) {
        loops[l][i][0] -= 1;
        loops[l][i][1] -= 1;
      }
    }
    return loops;
  }

  /* --------------------------------------------------------------- themes */
  function themeKey(state) {
    const v = (state && state.theme) || document.documentElement.getAttribute("data-theme") || "dark";
    return v === "light" ? "light" : "dark";
  }

  const SCENE = {
    dark: {
      predBase: [0.85, 0.35, 0.15],
      predRim: [1.0, 0.50, 0.24],
      predShadow: [0.50, 0.16, 0.055],
      predCool: [0.88, 0.95, 1.0],
      predWarm: [1.0, 0.88, 0.76],
      rawBase: [0.82, 0.57, 0.25],
      rawRim: [1.0, 0.75, 0.42],
      rawShadow: [0.42, 0.25, 0.07],
      rawCool: [1.0, 0.96, 0.88],
      rawWarm: [1.0, 0.90, 0.72],
      truthBase: [0.15, 0.52, 0.46],
      truthRim: [0.48, 0.95, 0.84],
      truthShadow: [0.01, 0.19, 0.15],
      truthCool: [0.78, 1.0, 0.95],
      truthWarm: [0.76, 1.0, 0.90],
      slabGlass: [0.50, 0.72, 0.84],
      slabRim: [0.92, 0.98, 1.0],
      slabTopA: 0.012,
      slabSideA: 0.020,
      slabRimA: 0.34,
      slabFresA: 0.060,
      overlay: {
        sensorOuter: "rgba(118,206,211,.13)",
        sensorInner: "rgba(128,216,220,.92)",
        sensorShadow: "rgba(99,180,185,.5)",
        lattice: "rgba(99,180,185,.065)",
        sheenA: "rgba(130,205,210,.055)",
        sheenB: "rgba(99,180,185,.014)",
        sheenC: "rgba(99,180,185,0)",
        glassEdge: "rgba(99,180,185,.075)",
        glassEdgeSoft: "rgba(145,214,218,.24)",
        glassEdgeFaint: "rgba(145,214,218,.30)",
        glassEdgeZero: "rgba(145,214,218,0)",
        cutFill: "rgba(99,180,185,.018)",
        cutLine: "rgba(99,180,185,.34)",
        capPred0: "rgba(240,132,90,.985)",
        capPred1: "rgba(214,98,60,.985)",
        capPred2: "rgba(172,68,38,.985)",
        capPredShadow: "rgba(120,42,22,.25)",
        capPredEdge: "rgba(74,26,12,.46)",
        capPredBevel: "rgba(255,206,172,.32)",
        capPredGrainA: "rgba(255,198,160,.05)",
        capPredGrainB: "rgba(80,26,12,.06)",
        capPredInner: "rgba(86,30,14,.16)",
        capRaw0: "rgba(240,188,106,.985)",
        capRaw1: "rgba(214,156,76,.985)",
        capRaw2: "rgba(172,116,48,.985)",
        capRawShadow: "rgba(96,66,24,.22)",
        capRawEdge: "rgba(64,42,12,.46)",
        capRawBevel: "rgba(255,232,190,.32)",
        capRawInner: "rgba(84,56,20,.15)",
        capTruth0: "rgba(112,226,204,.985)",
        capTruth1: "rgba(62,166,148,.985)",
        capTruth2: "rgba(40,124,112,.985)",
        capTruthShadow: "rgba(12,58,52,.24)",
        capTruthEdge: "rgba(10,54,48,.46)",
        capTruthBevel: "rgba(212,255,242,.30)",
        capTruthInner: "rgba(18,66,58,.15)",
        axisX: "rgba(124,145,155,.82)",
        axisY: "rgba(99,180,185,.88)",
        axisZ: "rgba(217,106,61,.78)",
        axisRing: "rgba(237,231,220,.085)",
        axisCenter: "rgba(237,231,220,.7)",
        overlayInk: "rgba(237,231,220,.68)",
        divider: "rgba(237,231,220,.14)"
      },
      glow: {
        envA: "rgba(64,140,176,.11)",
        envB: "rgba(44,106,136,.04)",
        envC: "rgba(44,106,136,0)",
        pred0: "rgba(255,132,84,.18)",
        pred1: "rgba(238,108,66,.09)",
        pred2: "rgba(210,88,50,.032)",
        pred3: "rgba(210,88,50,0)",
        raw0: "rgba(235,176,98,.16)",
        raw1: "rgba(214,154,78,.07)",
        raw2: "rgba(188,130,62,.025)",
        raw3: "rgba(188,130,62,0)",
        truth0: "rgba(84,224,198,.17)",
        truth1: "rgba(58,168,150,.08)",
        truth2: "rgba(40,128,116,.028)",
        truth3: "rgba(40,128,116,0)",
        pool0: "rgba(92,200,255,.085)",
        pool1: "rgba(92,200,255,.028)",
        pool2: "rgba(92,200,255,0)",
        refl0: "rgba(255,132,84,.085)",
        refl1: "rgba(226,108,68,.03)",
        refl2: "rgba(226,108,68,0)"
      }
    },
    light: {
      predBase: [0.70, 0.27, 0.13],
      predRim: [0.98, 0.52, 0.30],
      predShadow: [0.22, 0.06, 0.015],
      predCool: [0.94, 0.98, 1.0],
      predWarm: [1.0, 0.93, 0.84],
      rawBase: [0.62, 0.44, 0.17],
      rawRim: [0.96, 0.74, 0.42],
      rawShadow: [0.22, 0.13, 0.03],
      rawCool: [1.0, 0.98, 0.92],
      rawWarm: [1.0, 0.93, 0.80],
      truthBase: [0.10, 0.43, 0.38],
      truthRim: [0.50, 0.90, 0.80],
      truthShadow: [0.01, 0.16, 0.14],
      truthCool: [0.82, 1.0, 0.97],
      truthWarm: [0.80, 1.0, 0.92],
      slabGlass: [0.36, 0.48, 0.52],
      slabRim: [0.16, 0.28, 0.34],
      slabTopA: 0.006,
      slabSideA: 0.014,
      slabRimA: 0.17,
      slabFresA: 0.026,
      overlay: {
        sensorOuter: "rgba(53,111,114,.14)",
        sensorInner: "rgba(37,86,92,.90)",
        sensorShadow: "rgba(53,111,114,.38)",
        lattice: "rgba(53,111,114,.075)",
        sheenA: "rgba(53,111,114,.032)",
        sheenB: "rgba(53,111,114,.010)",
        sheenC: "rgba(53,111,114,0)",
        glassEdge: "rgba(53,111,114,.065)",
        glassEdgeSoft: "rgba(53,111,114,.20)",
        glassEdgeFaint: "rgba(53,111,114,.24)",
        glassEdgeZero: "rgba(53,111,114,0)",
        cutFill: "rgba(53,111,114,.020)",
        cutLine: "rgba(53,111,114,.30)",
        capPred0: "rgba(204,94,58,.985)",
        capPred1: "rgba(172,68,38,.985)",
        capPred2: "rgba(136,44,24,.985)",
        capPredShadow: "rgba(90,34,20,.22)",
        capPredEdge: "rgba(62,22,12,.46)",
        capPredBevel: "rgba(255,216,188,.28)",
        capPredGrainA: "rgba(255,222,194,.055)",
        capPredGrainB: "rgba(60,20,10,.06)",
        capPredInner: "rgba(70,24,12,.17)",
        capRaw0: "rgba(206,162,86,.985)",
        capRaw1: "rgba(172,128,60,.985)",
        capRaw2: "rgba(136,96,40,.985)",
        capRawShadow: "rgba(74,52,20,.20)",
        capRawEdge: "rgba(58,38,12,.46)",
        capRawBevel: "rgba(255,236,198,.28)",
        capRawInner: "rgba(76,52,18,.15)",
        capTruth0: "rgba(82,200,182,.985)",
        capTruth1: "rgba(38,150,136,.985)",
        capTruth2: "rgba(22,116,106,.985)",
        capTruthShadow: "rgba(10,52,47,.22)",
        capTruthEdge: "rgba(9,54,48,.46)",
        capTruthBevel: "rgba(206,250,240,.30)",
        capTruthInner: "rgba(14,62,55,.15)",
        axisX: "rgba(100,90,70,.80)",
        axisY: "rgba(53,111,114,.90)",
        axisZ: "rgba(143,50,40,.80)",
        axisRing: "rgba(43,35,26,.14)",
        axisCenter: "rgba(43,35,26,.62)",
        overlayInk: "rgba(43,35,26,.66)",
        divider: "rgba(43,35,26,.20)"
      },
      glow: {
        envA: "rgba(58,140,178,.055)",
        envB: "rgba(46,122,148,.022)",
        envC: "rgba(46,122,148,0)",
        pred0: "rgba(213,91,48,.12)",
        pred1: "rgba(213,91,48,.055)",
        pred2: "rgba(213,91,48,.018)",
        pred3: "rgba(213,91,48,0)",
        raw0: "rgba(170,128,62,.11)",
        raw1: "rgba(154,111,45,.05)",
        raw2: "rgba(154,111,45,.016)",
        raw3: "rgba(154,111,45,0)",
        truth0: "rgba(28,158,140,.11)",
        truth1: "rgba(12,138,124,.05)",
        truth2: "rgba(12,138,124,.016)",
        truth3: "rgba(12,138,124,0)",
        pool0: "rgba(11,116,181,.055)",
        pool1: "rgba(11,116,181,.018)",
        pool2: "rgba(11,116,181,0)",
        refl0: "rgba(213,91,48,.06)",
        refl1: "rgba(213,91,48,.02)",
        refl2: "rgba(213,91,48,0)"
      }
    }
  };

  function scenePal(state) { return SCENE[themeKey(state)]; }

  /* ------------------------------------------------------------------- GL */
  const VS_PROJ = `
    attribute vec3 aPos;
    uniform vec3 uR, uU, uF;
    uniform float uScale, uHalfW, uHalfH, uDepth;
    vec4 project(vec3 p) {
      return vec4(dot(p, uR) * uScale / uHalfW,
                  dot(p, uU) * uScale / uHalfH,
                  dot(p, uF) / uDepth, 1.0);
    }`;

  const FS_MESH = `
    precision highp float;
    varying vec3 vN; varying vec3 vP; varying float vAO;
    uniform vec3 uView, uBase, uRight, uUp, uRim, uShadow, uCool, uWarm;
    uniform float uCut, uCutOn, uHalfZ, uAlpha;

    float hash31(vec3 p) {
      p = fract(p * 0.1031);
      p += dot(p, p.yzx + 33.33);
      return fract((p.x + p.y) * p.z);
    }
    float vnoise(vec3 p) {
      vec3 i = floor(p), f = fract(p);
      f = f * f * (3.0 - 2.0 * f);
      float a = hash31(i + vec3(0.0, 0.0, 0.0));
      float b = hash31(i + vec3(1.0, 0.0, 0.0));
      float c = hash31(i + vec3(0.0, 1.0, 0.0));
      float d = hash31(i + vec3(1.0, 1.0, 0.0));
      float e = hash31(i + vec3(0.0, 0.0, 1.0));
      float g = hash31(i + vec3(1.0, 0.0, 1.0));
      float h = hash31(i + vec3(0.0, 1.0, 1.0));
      float k = hash31(i + vec3(1.0, 1.0, 1.0));
      return mix(mix(mix(a, b, f.x), mix(c, d, f.x), f.y),
                 mix(mix(e, g, f.x), mix(h, k, f.x), f.y), f.z) * 2.0 - 1.0;
    }

    void main() {
      if (uCutOn > 0.5 && vP.z > uCut) discard;
      vec3 n = normalize(vN);
      if (dot(n, uView) < 0.0) n = -n;

      /* studio lights are anchored to the screen, so the form reads while rotating */
      vec3 keyDir = normalize(-0.52 * uRight + 0.58 * uUp + 0.78 * uView);
      vec3 fillDir = normalize(0.78 * uRight - 0.20 * uUp + 0.34 * uView);
      float d1 = max(dot(n, keyDir), 0.0);
      float d2 = max(dot(n, fillDir), 0.0);

      float ao = mix(0.52, 1.0, vAO);
      float vert = clamp(vP.z / max(uHalfZ, 0.001) * 0.5 + 0.5, 0.0, 1.0);
      vec3 base = uBase * mix(0.80, 1.06, vert);

      /* isotropic value-noise grain: no plaid, no directional banding */
      float nA = vnoise(vP * 26.0);
      float nB = vnoise(vP * 54.0 + vec3(7.3, 2.1, 5.9));
      float nC = vnoise(vP * 5.5 + vec3(1.7, 4.3, 2.9));
      vec3 nb = normalize(n + vec3(
        nA * 0.032 + nB * 0.020 + nC * 0.055,
        nA * 0.028 - nB * 0.018 - nC * 0.040,
        (nA - nB) * 0.022 + nC * 0.045));
      float k1 = max(dot(nb, keyDir), 0.0);
      float k2 = max(dot(nb, fillDir), 0.0);

      /* matte fibrous body with a soft, living sheen */
      vec3 col = base * (0.21 + 1.18 * k1) * ao;
      col *= mix(uCool, uWarm, k1);
      col += base * vec3(0.56, 0.80, 0.94) * k2 * 0.14 * ao;
      col += uShadow * max(-n.z, 0.0) * 0.11 * ao;
      col *= 1.0 - 0.28 * max(dot(n, -uUp), 0.0);

      /* soft translucent rim, no hard plastic hotspot */
      float fr = pow(1.0 - abs(dot(n, uView)), 2.7);
      col += uRim * fr * 0.22;

      /* low-frequency mottling makes the fibrotic body feel heterogeneous */
      float m1 = vnoise(vP * 5.2 + vec3(0.7, 2.1, 1.3));
      float m2 = vnoise(vP * 11.3 + vec3(3.1, 0.9, 2.7));
      float mott = m1 * 0.68 + m2 * 0.32;
      col *= 1.0 + mott * 0.038;
      col *= mix(vec3(0.93, 0.96, 1.0), vec3(1.06, 0.98, 0.90), m1 * 0.30 + 0.5);

      /* damp micro-grain + a wide, quiet specular lobe give the tissue weight */
      col *= 1.0 + (nA * 0.6 + nB * 0.4) * 0.024;
      vec3 halfV = normalize(keyDir + uView);
      float spec = pow(max(dot(nb, halfV), 0.0), 28.0);
      col += mix(uRim, vec3(1.0), 0.32) * spec * 0.13 * ao;

      col = col / (1.0 + col * 0.052);
      gl_FragColor = vec4(col, uAlpha);
    }`;

  const VS_MESH = VS_PROJ + `
    attribute vec3 aNrm; attribute float aAO;
    varying vec3 vN; varying vec3 vP; varying float vAO;
    void main() {
      float n1 = 0.60 * sin(dot(aPos, vec3(7.1, 5.9, 9.3)) + 0.6)
               + 0.35 * sin(dot(aPos, vec3(-5.3, 8.1, 4.7)) + 2.1);
      float n2 = 0.50 * sin(dot(aPos, vec3(15.7, 13.1, 17.9)) + 2.3)
               + 0.30 * sin(dot(aPos, vec3(-11.3, 16.7, 9.1)) + 0.7);
      vec3 p = aPos + aNrm * (n1 * 0.042 + n2 * 0.012);
      gl_Position = project(p);
      vN = aNrm; vP = p; vAO = aAO;
    }`;

  const FS_SLAB = `
    precision highp float;
    varying vec3 vN; varying vec2 vUv; varying float vFace; varying vec3 vP;
    uniform vec3 uView, uGlass, uRim;
    uniform float uCut, uCutOn;
    uniform float uTopA, uSideA, uRimA, uFresA;
    uniform vec2 uHeroPx, uRes;
    uniform float uHeroR;
    void main() {
      if (uCutOn > 0.5 && vP.z > uCut) discard;
      float d = min(min(vUv.x, 1.0 - vUv.x), min(vUv.y, 1.0 - vUv.y));
      float rim = 1.0 - smoothstep(0.0, 0.070, d);
      float fres = pow(1.0 - abs(dot(normalize(vN), uView)), 2.0);

      /* let the specimen sit in front of the glass: no edge cuts the hero */
      float hero = smoothstep(uHeroR * 0.86, uHeroR * 1.16, distance(gl_FragCoord.xy, uHeroPx));

      /* faint frost grain keeps the plate from feeling like a wire box */
      float grain = fract(sin(dot(vUv * vec2(113.7, 71.3), vec2(12.9898, 78.233))) * 43758.5453);

      vec3 col = uGlass;
      col = mix(col, uRim, rim * hero * 0.55 + fres * hero * 0.12);

      float a;
      if (vFace > 0.5 && vFace < 1.5) {
        a = uTopA + uRimA * rim * hero + uFresA * fres * hero;      /* top face: clear glass */
      } else {
        a = uSideA + uRimA * 1.55 * rim * hero + uFresA * 1.35 * fres * hero; /* side faces: luminous edge */
      }
      a += (grain - 0.5) * 0.004;
      gl_FragColor = vec4(col, clamp(a, 0.0, 1.0));
    }`;

  const VS_SLAB = VS_PROJ + `
    attribute vec3 aNrm; attribute vec2 aUv; attribute float aFace;
    varying vec3 vN; varying vec2 vUv; varying float vFace; varying vec3 vP;
    void main() {
      gl_Position = project(aPos);
      vN = aNrm; vUv = aUv; vFace = aFace; vP = aPos;
    }`;

  const FS_PTS = `
    precision mediump float;
    uniform vec3 uColor;
    void main() {
      vec2 c = gl_PointCoord * 2.0 - 1.0;
      float r = length(c);
      if (r > 1.0) discard;
      float core = smoothstep(0.34, 0.08, r);
      float halo = smoothstep(1.0, 0.24, r) * 0.30;
      vec3 col = mix(vec3(0.93, 0.98, 0.97), uColor, smoothstep(0.62, 0.05, r));
      gl_FragColor = vec4(col, core * 0.92 + halo);
    }`;

  const VS_PTS = VS_PROJ + `
    uniform float uSize;
    void main() {
      gl_Position = project(aPos);
      gl_PointSize = uSize;
    }`;

  const VS_LINE = VS_PROJ + `
    varying vec3 vP;
    void main() {
      gl_Position = project(aPos);
      vP = aPos;
    }`;

  const FS_LINE = `
    precision mediump float;
    varying vec3 vP;
    uniform vec4 uColor;
    uniform float uCut, uCutOn;
    void main() {
      if (uCutOn > 0.5 && vP.z > uCut) discard;
      gl_FragColor = uColor;
    }`;

  let gl = null;
  let ok = false;
  let P = null;             // programs
  let loc = {};             // uniform locations
  let buffers = {};
  const cache = {
    C: null, mask: null, ex: 0,
    dens: null, mesh: null, cap: null, capCut: -1, glow: null, ptsN: 0,
    truthC: null, truthEx: 0, truthDens: null, truthMesh: null,
    truthCap: null, truthCapCut: -1, truthGlow: null
  };

  function compile(type, src) {
    const s = gl.createShader(type);
    gl.shaderSource(s, src);
    gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) {
      console.error("shader:", gl.getShaderInfoLog(s), src);
      return null;
    }
    return s;
  }

  function program(vs, fs) {
    const v = compile(gl.VERTEX_SHADER, vs);
    const f = compile(gl.FRAGMENT_SHADER, fs);
    if (!v || !f) return null;
    const p = gl.createProgram();
    gl.attachShader(p, v); gl.attachShader(p, f);
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) {
      console.error("link:", gl.getProgramInfoLog(p));
      return null;
    }
    return p;
  }

  function init(canvasEl) {
    if (ok) return true;
    gl = canvasEl.getContext("webgl", {
      alpha: true, antialias: true, depth: true,
      premultipliedAlpha: false, preserveDrawingBuffer: true
    }) || canvasEl.getContext("experimental-webgl");
    if (!gl) return false;

    const pm = program(VS_MESH, FS_MESH);
    const ps = program(VS_SLAB, FS_SLAB);
    const pp = program(VS_PTS, FS_PTS);
    const pl = program(VS_LINE, FS_LINE);
    if (!pm || !ps || !pp || !pl) return false;

    P = { mesh: pm, slab: ps, pts: pp, line: pl };
    loc = {
      mesh: {
        pos: gl.getAttribLocation(pm, "aPos"),
        nrm: gl.getAttribLocation(pm, "aNrm"),
        ao: gl.getAttribLocation(pm, "aAO"),
        R: gl.getUniformLocation(pm, "uR"),
        U: gl.getUniformLocation(pm, "uU"),
        F: gl.getUniformLocation(pm, "uF"),
        scale: gl.getUniformLocation(pm, "uScale"),
        hw: gl.getUniformLocation(pm, "uHalfW"),
        hh: gl.getUniformLocation(pm, "uHalfH"),
        depth: gl.getUniformLocation(pm, "uDepth"),
        view: gl.getUniformLocation(pm, "uView"),
        base: gl.getUniformLocation(pm, "uBase"),
        cut: gl.getUniformLocation(pm, "uCut"),
        cutOn: gl.getUniformLocation(pm, "uCutOn"),
        hz: gl.getUniformLocation(pm, "uHalfZ"),
        right: gl.getUniformLocation(pm, "uRight"),
        up: gl.getUniformLocation(pm, "uUp"),
        rim: gl.getUniformLocation(pm, "uRim"),
        shadow: gl.getUniformLocation(pm, "uShadow"),
        cool: gl.getUniformLocation(pm, "uCool"),
        warm: gl.getUniformLocation(pm, "uWarm"),
        alpha: gl.getUniformLocation(pm, "uAlpha")
      },
      slab: {
        pos: gl.getAttribLocation(ps, "aPos"),
        nrm: gl.getAttribLocation(ps, "aNrm"),
        uv: gl.getAttribLocation(ps, "aUv"),
        face: gl.getAttribLocation(ps, "aFace"),
        R: gl.getUniformLocation(ps, "uR"),
        U: gl.getUniformLocation(ps, "uU"),
        F: gl.getUniformLocation(ps, "uF"),
        scale: gl.getUniformLocation(ps, "uScale"),
        hw: gl.getUniformLocation(ps, "uHalfW"),
        hh: gl.getUniformLocation(ps, "uHalfH"),
        depth: gl.getUniformLocation(ps, "uDepth"),
        view: gl.getUniformLocation(ps, "uView"),
        cut: gl.getUniformLocation(ps, "uCut"),
        cutOn: gl.getUniformLocation(ps, "uCutOn"),
        heroPx: gl.getUniformLocation(ps, "uHeroPx"),
        heroR: gl.getUniformLocation(ps, "uHeroR"),
        res: gl.getUniformLocation(ps, "uRes"),
        glass: gl.getUniformLocation(ps, "uGlass"),
        rim: gl.getUniformLocation(ps, "uRim"),
        topA: gl.getUniformLocation(ps, "uTopA"),
        sideA: gl.getUniformLocation(ps, "uSideA"),
        rimA: gl.getUniformLocation(ps, "uRimA"),
        fresA: gl.getUniformLocation(ps, "uFresA")
      },
      pts: {
        pos: gl.getAttribLocation(pp, "aPos"),
        R: gl.getUniformLocation(pp, "uR"),
        U: gl.getUniformLocation(pp, "uU"),
        F: gl.getUniformLocation(pp, "uF"),
        scale: gl.getUniformLocation(pp, "uScale"),
        hw: gl.getUniformLocation(pp, "uHalfW"),
        hh: gl.getUniformLocation(pp, "uHalfH"),
        depth: gl.getUniformLocation(pp, "uDepth"),
        size: gl.getUniformLocation(pp, "uSize"),
        color: gl.getUniformLocation(pp, "uColor")
      },
      line: {
        pos: gl.getAttribLocation(pl, "aPos"),
        R: gl.getUniformLocation(pl, "uR"),
        U: gl.getUniformLocation(pl, "uU"),
        F: gl.getUniformLocation(pl, "uF"),
        scale: gl.getUniformLocation(pl, "uScale"),
        hw: gl.getUniformLocation(pl, "uHalfW"),
        hh: gl.getUniformLocation(pl, "uHalfH"),
        depth: gl.getUniformLocation(pl, "uDepth"),
        cut: gl.getUniformLocation(pl, "uCut"),
        cutOn: gl.getUniformLocation(pl, "uCutOn"),
        color: gl.getUniformLocation(pl, "uColor")
      }
    };

    buffers.slab = gl.createBuffer();
    buffers.pts = gl.createBuffer();
    buffers.pred = {
      pos: gl.createBuffer(), nrm: gl.createBuffer(), ao: gl.createBuffer(), count: 0
    };
    buffers.truth = {
      pos: gl.createBuffer(), nrm: gl.createBuffer(), ao: gl.createBuffer(),
      line: gl.createBuffer(), count: 0, lineCount: 0
    };

    ok = true;
    return true;
  }

  function uploadMesh(mesh, b) {
    gl.bindBuffer(gl.ARRAY_BUFFER, b.pos);
    gl.bufferData(gl.ARRAY_BUFFER, mesh.pos, gl.STATIC_DRAW);
    gl.bindBuffer(gl.ARRAY_BUFFER, b.nrm);
    gl.bufferData(gl.ARRAY_BUFFER, mesh.nrm, gl.STATIC_DRAW);
    gl.bindBuffer(gl.ARRAY_BUFFER, b.ao);
    gl.bufferData(gl.ARRAY_BUFFER, mesh.ao, gl.STATIC_DRAW);
    b.count = mesh.pos.length / 3;
  }

  /* sparse axial contours of the truth mask, lifted into the same 3D frame.
     Nine rings read as a measured specimen cage; thousands of surface edges
     would read as a net. */
  function buildRings(C, ex) {
    const g = C.grid, nx = g.nx, ny = g.ny, nz = g.nz;
    const cx = (nx - 1) / 2, cy = (ny - 1) / 2, cz = (nz - 1) / 2;
    const out = [];
    for (let k = 0; k < nz; k++) {
      const segs = C.contours[k] || [];
      const z = (k - cz) * g.dz * ex;
      for (let s = 0; s < segs.length; s += 4) {
        const x1 = (segs[s] - cx) * g.dx;
        const y1 = (segs[s + 1] - cy) * g.dy;
        const x2 = (segs[s + 2] - cx) * g.dx;
        const y2 = (segs[s + 3] - cy) * g.dy;
        out.push(x1, y1, z, x2, y2, z);
      }
    }
    return new Float32Array(out);
  }

  function uploadSlab(C, ex) {
    const g = C.grid;
    const hx = (g.nx * g.dx) / 2 + 0.02;
    const hy = (g.ny * g.dy) / 2 + 0.02;
    const hz = (g.nz * g.dz * ex) / 2 + 0.005;
    const out = [];

    function quad(a, b, c, d, n, face) {
      const verts = [a, b, c, a, c, d];
      const uvs = [[0, 0], [1, 0], [1, 1], [0, 0], [1, 1], [0, 1]];
      for (let i = 0; i < 6; i++) {
        out.push(verts[i][0], verts[i][1], verts[i][2], n[0], n[1], n[2], uvs[i][0], uvs[i][1], face);
      }
    }

    quad([-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz], [0, 0, 1], 1);
    quad([-hx, -hy, -hz], [-hx, hy, -hz], [hx, hy, -hz], [hx, -hy, -hz], [0, 0, -1], 2);
    quad([hx, -hy, -hz], [hx, hy, -hz], [hx, hy, hz], [hx, -hy, hz], [1, 0, 0], 0);
    quad([-hx, -hy, -hz], [-hx, -hy, hz], [-hx, hy, hz], [-hx, hy, -hz], [-1, 0, 0], 0);
    quad([-hx, hy, -hz], [-hx, hy, hz], [hx, hy, hz], [hx, hy, -hz], [0, 1, 0], 0);
    quad([-hx, -hy, -hz], [hx, -hy, -hz], [hx, -hy, hz], [-hx, -hy, hz], [0, -1, 0], 0);

    gl.bindBuffer(gl.ARRAY_BUFFER, buffers.slab);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(out), gl.STATIC_DRAW);
  }

  function buildPoints(C, ex) {
    const g = C.grid;
    const hx = (g.nx * g.dx) / 2;
    const hy = (g.ny * g.dy) / 2;
    const hz = (g.nz * g.dz * ex) / 2;
    const N = 6, out = [];
    for (let j = 0; j < N; j++) {
      for (let i = 0; i < N; i++) {
        out.push(-hx * 0.84 + (i / (N - 1)) * hx * 1.68,
          -hy * 0.84 + (j / (N - 1)) * hy * 1.68,
          hz + 0.002);
      }
    }
    gl.bindBuffer(gl.ARRAY_BUFFER, buffers.pts);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(out), gl.STATIC_DRAW);
    return out.length / 3;
  }

  /* --------------------------------------------------------------- camera */
  function makeCamera(C, state, W, H) {
    const g = C.grid;
    const ex = state.exag;
    const extX = g.nx * g.dx, extY = g.ny * g.dy, extZ = g.nz * g.dz * ex;
    const az = state.yaw, el = state.pitch;
    const camx = Math.cos(el) * Math.sin(az);
    const camy = -Math.cos(el) * Math.cos(az);
    const camz = Math.sin(el);
    const f = [-camx, -camy, -camz];
    const r = norm3(cross(f, [0, 0, 1]));
    const u = cross(r, f);

    const hx = extX / 2, hy = extY / 2, hz = extZ / 2;
    let minX = 1e9, maxX = -1e9, minY = 1e9, maxY = -1e9;
    for (let b = 0; b < 8; b++) {
      const x = (b & 1 ? hx : -hx), y = (b & 2 ? hy : -hy), z = (b & 4 ? hz : -hz);
      const px = x * r[0] + y * r[1] + z * r[2];
      const py = x * u[0] + y * u[1] + z * u[2];
      if (px < minX) minX = px; if (px > maxX) maxX = px;
      if (py < minY) minY = py; if (py > maxY) maxY = py;
    }
    const scale = Math.min((W * 0.94) / Math.max(0.001, maxX - minX),
      (H * 0.90) / Math.max(0.001, maxY - minY));

    return {
      r, u, f, scale, W, H,
      view: [camx, camy, camz],
      depth: 3 * Math.hypot(extX, extY, extZ),
      hz
    };
  }

  function setProjection(programLoc, cam) {
    gl.uniform3fv(programLoc.R, cam.r);
    gl.uniform3fv(programLoc.U, cam.u);
    gl.uniform3fv(programLoc.F, cam.f);
    gl.uniform1f(programLoc.scale, cam.scale);
    gl.uniform1f(programLoc.hw, cam.W / 2);
    gl.uniform1f(programLoc.hh, cam.H / 2);
    gl.uniform1f(programLoc.depth, cam.depth);
  }

  /* ------------------------------------------------ soft projection glow */
  function computeGlow(C, mask, ex) {
    const g = C.grid, nx = g.nx, ny = g.ny, nz = g.nz;
    const sxy = nx * ny;
    let sx = 0, sy = 0, sz = 0, n = 0;
    for (let k = 0; k < nz; k++) {
      for (let j = 0; j < ny; j++) {
        for (let i = 0; i < nx; i++) {
          const id = i + j * nx + k * sxy;
          if (!mask[id] || !C.valid[id]) continue;
          sx += (i - (nx - 1) / 2) * g.dx;
          sy += (j - (ny - 1) / 2) * g.dy;
          sz += (k - (nz - 1) / 2) * g.dz * ex;
          n++;
        }
      }
    }
    if (!n) return null;
    const cx = sx / n, cy = sy / n, cz = sz / n;
    let r2 = 0;
    for (let k = 0; k < nz; k++) {
      for (let j = 0; j < ny; j++) {
        for (let i = 0; i < nx; i++) {
          const id = i + j * nx + k * sxy;
          if (!mask[id] || !C.valid[id]) continue;
          const x = (i - (nx - 1) / 2) * g.dx - cx;
          const y = (j - (ny - 1) / 2) * g.dy - cy;
          const z = (k - (nz - 1) / 2) * g.dz * ex - cz;
          const d = x * x + y * y + z * z;
          if (d > r2) r2 = d;
        }
      }
    }
    return { c: [cx, cy, cz], r: Math.sqrt(r2) };
  }

  /* --------------------------------------------------------------- cache */
  function ensureState(C, mask, state) {
    if (cache.C !== C || cache.mask !== mask || cache.ex !== state.exag) {
      cache.C = C; cache.mask = mask; cache.ex = state.exag;
      cache.dens = buildDensity(C, mask);
      const grad = buildGrad(cache.dens.data, cache.dens);
      cache.mesh = buildMesh(C, cache.dens, grad, state.exag);
      uploadMesh(cache.mesh, buffers.pred);
      uploadSlab(C, state.exag);
      cache.ptsN = buildPoints(C, state.exag);
      cache.cap = null; cache.capCut = -1;
      cache.glow = computeGlow(C, mask, state.exag);
    }
    if (cache.capCut !== state.cut) {
      cache.capCut = state.cut;
      cache.cap = (state.cut < C.grid.nz - 1) ? buildCap(C, cache.dens, state.cut) : null;
    }
  }

  function ensureTruth(C, state) {
    if (cache.truthC !== C || cache.truthEx !== state.exag) {
      cache.truthC = C; cache.truthEx = state.exag;
      cache.truthDens = buildDensity(C, C.truth);
      const grad = buildGrad(cache.truthDens.data, cache.truthDens);
      cache.truthMesh = buildMesh(C, cache.truthDens, grad, state.exag);
      uploadMesh(cache.truthMesh, buffers.truth);
      const rings = buildRings(C, state.exag);
      gl.bindBuffer(gl.ARRAY_BUFFER, buffers.truth.line);
      gl.bufferData(gl.ARRAY_BUFFER, rings, gl.STATIC_DRAW);
      buffers.truth.lineCount = rings.length / 3;
      cache.truthCap = null; cache.truthCapCut = -1;
      cache.truthGlow = computeGlow(C, C.truth, state.exag);
    }
    if (cache.truthCapCut !== state.cut) {
      cache.truthCapCut = state.cut;
      cache.truthCap = (state.cut < C.grid.nz - 1) ? buildCap(C, cache.truthDens, state.cut) : null;
    }
  }

  function voxelCount(C, mask, cut) {
    const g = C.grid, sxy = g.nx * g.ny;
    let n = 0;
    for (let k = 0; k <= cut; k++) {
      for (let i = k * sxy; i < (k + 1) * sxy; i++) {
        if (mask[i] && C.valid[i]) n++;
      }
    }
    return n;
  }

  /* --------------------------------------------------------------- draw */
  function drawSolid(cam, b, base, rim, shadow, cool, warm, cutZ, cutOn, hz, alpha) {
    gl.useProgram(P.mesh);
    setProjection(loc.mesh, cam);
    gl.uniform3fv(loc.mesh.view, cam.view);
    gl.uniform3fv(loc.mesh.base, base);
    gl.uniform3fv(loc.mesh.right, cam.r);
    gl.uniform3fv(loc.mesh.up, cam.u);
    gl.uniform3fv(loc.mesh.rim, rim);
    gl.uniform3fv(loc.mesh.shadow, shadow);
    gl.uniform3fv(loc.mesh.cool, cool);
    gl.uniform3fv(loc.mesh.warm, warm);
    gl.uniform1f(loc.mesh.cut, cutZ);
    gl.uniform1f(loc.mesh.cutOn, cutOn ? 1 : 0);
    gl.uniform1f(loc.mesh.hz, hz);
    gl.uniform1f(loc.mesh.alpha, alpha == null ? 1 : alpha);

    if (alpha != null && alpha < 1) {
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
      gl.depthMask(false);
    } else {
      gl.disable(gl.BLEND);
      gl.depthMask(true);
    }

    gl.bindBuffer(gl.ARRAY_BUFFER, b.pos);
    gl.enableVertexAttribArray(loc.mesh.pos);
    gl.vertexAttribPointer(loc.mesh.pos, 3, gl.FLOAT, false, 0, 0);
    gl.bindBuffer(gl.ARRAY_BUFFER, b.nrm);
    gl.enableVertexAttribArray(loc.mesh.nrm);
    gl.vertexAttribPointer(loc.mesh.nrm, 3, gl.FLOAT, false, 0, 0);
    gl.bindBuffer(gl.ARRAY_BUFFER, b.ao);
    gl.enableVertexAttribArray(loc.mesh.ao);
    gl.vertexAttribPointer(loc.mesh.ao, 1, gl.FLOAT, false, 0, 0);
    gl.drawArrays(gl.TRIANGLES, 0, b.count);
    gl.disableVertexAttribArray(loc.mesh.pos);
    gl.disableVertexAttribArray(loc.mesh.nrm);
    gl.disableVertexAttribArray(loc.mesh.ao);

    if (alpha != null && alpha < 1) {
      gl.depthMask(true);
      gl.disable(gl.BLEND);
    }
  }

  function drawEdges(cam, color, cutZ, cutOn, through) {
    if (!buffers.truth.lineCount) return;
    if (through) gl.disable(gl.DEPTH_TEST);
    gl.useProgram(P.line);
    setProjection(loc.line, cam);
    gl.uniform1f(loc.line.cut, cutZ);
    gl.uniform1f(loc.line.cutOn, cutOn ? 1 : 0);
    gl.uniform4fv(loc.line.color, color);
    gl.bindBuffer(gl.ARRAY_BUFFER, buffers.truth.line);
    gl.enableVertexAttribArray(loc.line.pos);
    gl.vertexAttribPointer(loc.line.pos, 3, gl.FLOAT, false, 0, 0);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    gl.depthMask(false);
    gl.drawArrays(gl.LINES, 0, buffers.truth.lineCount);
    gl.depthMask(true);
    gl.disable(gl.BLEND);
    gl.disableVertexAttribArray(loc.line.pos);
    if (through) gl.enable(gl.DEPTH_TEST);
  }

  function drawSlab(cam, hero, cw, ch, pal) {
    hero = hero || { px: [-1e4, -1e4], r: 0 };
    gl.useProgram(P.slab);
    setProjection(loc.slab, cam);
    gl.uniform3fv(loc.slab.view, cam.view);
    gl.uniform3fv(loc.slab.glass, pal.slabGlass);
    gl.uniform3fv(loc.slab.rim, pal.slabRim);
    gl.uniform1f(loc.slab.cut, 0);
    gl.uniform1f(loc.slab.cutOn, 0);   // the glass block stays intact; only the tissue is peeled
    gl.uniform2f(loc.slab.res, cw, ch);
    gl.uniform2f(loc.slab.heroPx, hero.px[0], hero.px[1]);
    gl.uniform1f(loc.slab.heroR, hero.r);
    gl.uniform1f(loc.slab.topA, pal.slabTopA);
    gl.uniform1f(loc.slab.sideA, pal.slabSideA);
    gl.uniform1f(loc.slab.rimA, pal.slabRimA);
    gl.uniform1f(loc.slab.fresA, pal.slabFresA);

    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    gl.depthMask(false);
    gl.enable(gl.CULL_FACE);
    gl.cullFace(gl.BACK);

    gl.bindBuffer(gl.ARRAY_BUFFER, buffers.slab);
    const stride = 9 * 4;
    gl.enableVertexAttribArray(loc.slab.pos);
    gl.vertexAttribPointer(loc.slab.pos, 3, gl.FLOAT, false, stride, 0);
    gl.enableVertexAttribArray(loc.slab.nrm);
    gl.vertexAttribPointer(loc.slab.nrm, 3, gl.FLOAT, false, stride, 12);
    gl.enableVertexAttribArray(loc.slab.uv);
    gl.vertexAttribPointer(loc.slab.uv, 2, gl.FLOAT, false, stride, 24);
    gl.enableVertexAttribArray(loc.slab.face);
    gl.vertexAttribPointer(loc.slab.face, 1, gl.FLOAT, false, stride, 32);
    gl.drawArrays(gl.TRIANGLES, 0, 36);

    gl.disableVertexAttribArray(loc.slab.pos);
    gl.disableVertexAttribArray(loc.slab.nrm);
    gl.disableVertexAttribArray(loc.slab.uv);
    gl.disableVertexAttribArray(loc.slab.face);
    gl.disable(gl.CULL_FACE);
    gl.depthMask(true);
    gl.disable(gl.BLEND);
  }

  function heroFor(cam, glow, W, H, dpr, xOff) {
    if (!glow) return { px: [-1e4, -1e4], r: 0 };
    const hc = glow.c;
    const hsx = W / 2 + (hc[0] * cam.r[0] + hc[1] * cam.r[1] + hc[2] * cam.r[2]) * cam.scale;
    const hsy = H / 2 - (hc[0] * cam.u[0] + hc[1] * cam.u[1] + hc[2] * cam.u[2]) * cam.scale;
    return {
      px: [(xOff + hsx) * dpr, (H - hsy) * dpr],
      r: Math.max(6, glow.r * cam.scale * 1.06 * dpr)
    };
  }

  function clearGL(cw, ch) {
    gl.viewport(0, 0, cw, ch);
    gl.clearColor(0, 0, 0, 0);
    gl.disable(gl.BLEND);
    gl.disable(gl.SCISSOR_TEST);
    gl.disable(gl.CULL_FACE);
    gl.depthMask(true);
    gl.enable(gl.DEPTH_TEST);
    gl.depthFunc(gl.LEQUAL);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
  }

  /* --------------------------------------------------------------- render */
  function render(glc, ov, C, state, mask, glowc) {
    if (!ok) return { count: 0, predCount: 0, truthCount: 0, mode: "pred" };
    const host = glc.parentElement;
    const W = Math.max(240, host.clientWidth);
    const H = Math.max(240, host.clientHeight);
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const cw = Math.round(W * dpr), ch = Math.round(H * dpr);

    if (glc.width !== cw || glc.height !== ch) {
      glc.width = cw; glc.height = ch;
      ov.width = cw; ov.height = ch;
    }
    if (glowc && (glowc.width !== cw || glowc.height !== ch)) {
      glowc.width = cw; glowc.height = ch;
    }

    const view = state.view || "pred";
    ensureState(C, mask, state);
    if (view !== "pred") ensureTruth(C, state);

    const cam = makeCamera(C, state, W, H);
    const cutOn = state.cut < C.grid.nz - 1;
    const cutZ = ((state.cut - (C.grid.nz - 1) / 2) + 0.5) * C.grid.dz * state.exag;
    const predCount = voxelCount(C, mask, state.cut);
    const truthCount = voxelCount(C, C.truth, state.cut);
    const count = view === "truth" ? truthCount : view === "pred" ? predCount : predCount + truthCount;
    const pal = scenePal(state);
    const rawMode = state.field === "raw";
    const pBase = rawMode ? pal.rawBase : pal.predBase;
    const pRim = rawMode ? pal.rawRim : pal.predRim;
    const pShadow = rawMode ? pal.rawShadow : pal.predShadow;
    const pCool = rawMode ? pal.rawCool : pal.predCool;
    const pWarm = rawMode ? pal.rawWarm : pal.predWarm;
    const predCapStyle = rawMode ? "raw" : "pred";
    const ringCol = themeKey(state) === "light"
      ? [0.06, 0.42, 0.38, 0.54]
      : [0.62, 0.97, 0.86, 0.46];

    clearGL(cw, ch);

    if (view === "split") {
      const halfW = W / 2;
      const camHalf = makeCamera(C, state, halfW, H);
      const leftCw = Math.floor(cw / 2);
      const rightCw = cw - leftCw;

      gl.viewport(0, 0, leftCw, ch);
      if (predCount > 0) drawSolid(camHalf, buffers.pred, pBase, pRim, pShadow, pCool, pWarm, cutZ, cutOn, camHalf.hz, 1);
      drawSlab(camHalf, predCount > 0 ? heroFor(camHalf, cache.glow, halfW, H, dpr, 0) : null, cw, ch, pal);

      gl.viewport(leftCw, 0, rightCw, ch);
      if (truthCount > 0) {
        drawSolid(camHalf, buffers.truth, pal.truthBase, pal.truthRim, pal.truthShadow, pal.truthCool, pal.truthWarm, cutZ, cutOn, camHalf.hz, 1);
        drawEdges(camHalf, [ringCol[0], ringCol[1], ringCol[2], 0.30], cutZ, cutOn);
      }
      drawSlab(camHalf, truthCount > 0 ? heroFor(camHalf, cache.truthGlow, halfW, H, dpr, halfW) : null, cw, ch, pal);

      if (glowc) clearGlow(glowc, W, H, dpr);
    } else {
      gl.viewport(0, 0, cw, ch);

      if (view === "truth") {
        if (truthCount > 0) {
          drawSolid(cam, buffers.truth, pal.truthBase, pal.truthRim, pal.truthShadow, pal.truthCool, pal.truthWarm, cutZ, cutOn, cam.hz, 1);
          drawEdges(cam, [ringCol[0], ringCol[1], ringCol[2], 0.30], cutZ, cutOn);
        }
      } else if (view === "both") {
        if (predCount > 0) drawSolid(cam, buffers.pred, pBase, pRim, pShadow, pCool, pWarm, cutZ, cutOn, cam.hz, 1);
        if (truthCount > 0) {
          drawSolid(cam, buffers.truth, pal.truthBase, pal.truthRim, pal.truthShadow, pal.truthCool, pal.truthWarm, cutZ, cutOn, cam.hz, 0.18);
          drawEdges(cam, ringCol, cutZ, cutOn, true);
        }
      } else {
        if (predCount > 0) drawSolid(cam, buffers.pred, pBase, pRim, pShadow, pCool, pWarm, cutZ, cutOn, cam.hz, 1);
      }

      const primaryGlow = view === "truth" || (view === "both" && predCount === 0)
        ? cache.truthGlow
        : cache.glow;
      drawSlab(cam, count > 0 ? heroFor(cam, primaryGlow, W, H, dpr, 0) : null, cw, ch, pal);

      if (glowc) {
        if (count > 0) {
          drawGlow(glowc, W, H, dpr, cam, C, {
            glow: primaryGlow,
            truthGlow: view === "both" ? cache.truthGlow : null,
            mode: view,
            raw: rawMode,
            pal: pal
          });
        } else {
          clearGlow(glowc, W, H, dpr);
        }
      }
    }

    /* --- 2D overlay: cut cap, measurement lattice, orientation triad --- */
    const ctx = ov.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, W, H);

    if (view === "split") {
      const halfW = W / 2;
      const camHalf = makeCamera(C, state, halfW, H);
      ctx.save();
      drawOverlay(ctx, halfW, H, camHalf, C, state, cutOn, cutZ, predCount > 0, {
        cap: cache.cap, capStyle: predCapStyle, glow: cache.glow, triad: false
      });
      ctx.restore();

      ctx.save();
      ctx.translate(halfW, 0);
      drawOverlay(ctx, halfW, H, camHalf, C, state, cutOn, cutZ, truthCount > 0, {
        cap: cache.truthCap, capStyle: "truth", glow: cache.truthGlow, triad: true
      });
      ctx.restore();

      drawSplitMarks(ctx, W, H, pal, rawMode);
    } else {
      const opts = {
        cap: view === "truth" ? cache.truthCap : cache.cap,
        capStyle: view === "truth" ? "truth" : predCapStyle,
        glow: view === "truth" ? cache.truthGlow : cache.glow,
        truthCap: view === "both" ? cache.truthCap : null,
        triad: true
      };
      drawOverlay(ctx, W, H, cam, C, state, cutOn, cutZ,
        view === "truth" ? truthCount > 0 : predCount > 0, opts);
    }

    return { count, predCount, truthCount, mode: view };
  }

  /* -------------------------------------------------------------- overlay */
  function clearGlow(canvas, W, H, dpr) {
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, W, H);
  }

  function drawGlow(canvas, W, H, dpr, cam, C, opts) {
    opts = opts || {};
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, W, H);
    const info = opts.glow;
    if (!info) return;
    const p = opts.pal || scenePal({ theme: "dark" });
    const g = p.glow;
    const { r, u, scale } = cam;
    const project = (x, y, z) => [
      W / 2 + (x * r[0] + y * r[1] + z * r[2]) * scale,
      H / 2 - (x * u[0] + y * u[1] + z * u[2]) * scale
    ];

    const q = project(info.c[0], info.c[1], info.c[2]);
    const R = Math.max(38, Math.min(info.r * scale * 2.05, Math.min(W, H) * 0.46));

    /* soft studio environment behind the whole specimen */
    const env = ctx.createRadialGradient(W * 0.5, H * 0.45, 0, W * 0.5, H * 0.45, Math.min(W, H) * 0.62);
    env.addColorStop(0, g.envA);
    env.addColorStop(0.55, g.envB);
    env.addColorStop(1, g.envC);
    ctx.fillStyle = env;
    ctx.fillRect(0, 0, W, H);

    const aura = (center, radius, cols) => {
      const gr = ctx.createRadialGradient(center[0], center[1], radius * 0.035, center[0], center[1], radius);
      gr.addColorStop(0, cols[0]);
      gr.addColorStop(0.30, cols[1]);
      gr.addColorStop(0.66, cols[2]);
      gr.addColorStop(1, cols[3]);
      ctx.fillStyle = gr;
      ctx.fillRect(0, 0, W, H);
    };

    if (opts.truthGlow) {
      const tq = project(opts.truthGlow.c[0], opts.truthGlow.c[1], opts.truthGlow.c[2]);
      const TR = Math.max(30, Math.min(opts.truthGlow.r * scale * 1.75, Math.min(W, H) * 0.40));
      aura(tq, TR, [g.truth0, g.truth1, g.truth2, g.truth3]);
    }

    if (opts.mode === "truth") {
      aura(q, R, [g.truth0, g.truth1, g.truth2, g.truth3]);
    } else if (opts.raw && g.raw0) {
      aura(q, R, [g.raw0, g.raw1, g.raw2, g.raw3]);
    } else {
      aura(q, R, [g.pred0, g.pred1, g.pred2, g.pred3]);
    }

    /* soft pool of light under the suspended slab */
    const b = project(0, 0, -cam.hz);
    const rw = Math.min(W, H) * 0.46;
    const y = b[1] + H * 0.075;
    ctx.save();
    ctx.translate(b[0], y);
    ctx.scale(1, 0.22);
    const pool = ctx.createRadialGradient(0, 0, 0, 0, 0, rw);
    pool.addColorStop(0, g.pool0);
    pool.addColorStop(0.55, g.pool1);
    pool.addColorStop(1, g.pool2);
    ctx.fillStyle = pool;
    ctx.beginPath();
    ctx.arc(0, 0, rw, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();

    /* a warm suggestion of reflection anchors the floating slab */
    const rr = Math.max(34, info.r * scale * 1.15);
    ctx.save();
    ctx.translate(q[0], b[1] + H * 0.105);
    ctx.scale(1, 0.16);
    const refl = ctx.createRadialGradient(0, 0, 0, 0, 0, rr);
    refl.addColorStop(0, g.refl0);
    refl.addColorStop(0.55, g.refl1);
    refl.addColorStop(1, g.refl2);
    ctx.fillStyle = refl;
    ctx.beginPath();
    ctx.arc(0, 0, rr, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();
  }

  function capPath(loops, project) {
    const path = new Path2D();
    let minX = 1e9, maxX = -1e9, minY = 1e9, maxY = -1e9;
    for (const loop of loops) {
      for (let i = 0; i < loop.length; i++) {
        const gx = loop[i][0], gy = loop[i][1];
        const q = project(gx, gy);
        if (i === 0) path.moveTo(q[0], q[1]);
        else path.lineTo(q[0], q[1]);
        if (q[0] < minX) minX = q[0];
        if (q[0] > maxX) maxX = q[0];
        if (q[1] < minY) minY = q[1];
        if (q[1] > maxY) maxY = q[1];
      }
      path.closePath();
    }
    return { path, minX, maxX, minY, maxY };
  }

  function drawCap(ctx, loops, project, style, p) {
    if (!loops || !loops.length) return;
    const built = capPath(loops, project);
    const { path, minX, maxX, minY, maxY } = built;
    const cx = (minX + maxX) / 2, cy = (minY + maxY) / 2;
    const rad = Math.max(24, Math.hypot(maxX - minX, maxY - minY) * 0.62);

    const cols = style === "truth"
      ? [p.capTruth0, p.capTruth1, p.capTruth2]
      : style === "raw"
        ? [p.capRaw0, p.capRaw1, p.capRaw2]
        : [p.capPred0, p.capPred1, p.capPred2];
    const edge = style === "truth" ? p.capTruthEdge : style === "raw" ? p.capRawEdge : p.capPredEdge;
    const bevel = style === "truth" ? p.capTruthBevel : style === "raw" ? p.capRawBevel : p.capPredBevel;
    const inner = style === "truth" ? p.capTruthInner : style === "raw" ? p.capRawInner : p.capPredInner;
    const shadow = style === "truth" ? p.capTruthShadow : style === "raw" ? p.capRawShadow : p.capPredShadow;
    const grainA = p.capPredGrainA, grainB = p.capPredGrainB;

    ctx.save();
    ctx.shadowColor = shadow;
    ctx.shadowBlur = 7;
    const grd = ctx.createLinearGradient(cx - rad * 0.52, cy - rad * 0.58, cx + rad * 0.46, cy + rad * 0.5);
    grd.addColorStop(0, cols[0]);
    grd.addColorStop(0.55, cols[1]);
    grd.addColorStop(1, cols[2]);
    ctx.fillStyle = grd;
    ctx.fill(path, "evenodd");
    ctx.restore();

    /* the cut face is a section: grain and faint internal contours, not a dome */
    ctx.save();
    ctx.clip(path, "evenodd");
    for (let i = 0; i < 170; i++) {
      const h = (i * 2654435761) >>> 0;
      const ax = ((h & 0xffff) / 65535), ay = (((h >>> 16) & 0xffff) / 65535);
      const sx = minX + ax * (maxX - minX);
      const sy = minY + ay * (maxY - minY);
      const sr = 0.65 + (((h >>> 8) & 3) * 0.35);
      ctx.fillStyle = i % 3 ? grainA : grainB;
      ctx.beginPath();
      ctx.arc(sx, sy, sr, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.strokeStyle = inner;
    ctx.lineWidth = 0.8;
    for (const sc of [0.72, 0.45]) {
      ctx.save();
      ctx.translate(cx, cy);
      ctx.scale(sc, sc);
      ctx.translate(-cx, -cy);
      ctx.stroke(path);
      ctx.restore();
    }
    ctx.restore();

    /* clean section edge: a thin dark wall and an inner bevel */
    ctx.strokeStyle = edge;
    ctx.lineWidth = 1.7;
    ctx.stroke(path);
    ctx.strokeStyle = bevel;
    ctx.lineWidth = 0.6;
    ctx.stroke(path);
  }

  function drawOverlay(ctx, W, H, cam, C, state, cutOn, cutZ, showCap, opts) {
    opts = opts || {};
    const p = scenePal(state).overlay;
    const g = C.grid;
    const { r, u, scale } = cam;
    const project = (x, y, z) => [
      W / 2 + (x * r[0] + y * r[1] + z * r[2]) * scale,
      H / 2 - (x * u[0] + y * u[1] + z * u[2]) * scale
    ];
    const c01 = (v) => (v < 0 ? 0 : v > 1 ? 1 : v);

    /* measurement-surface rim (the plane the boundary data live on) */
    const hx = (g.nx * g.dx) / 2, hy = (g.ny * g.dy) / 2;
    const tz = cam.hz;
    const t0 = project(-hx, -hy, tz), t1 = project(hx, -hy, tz);
    const t2 = project(hx, hy, tz), t3 = project(-hx, hy, tz);

    ctx.save();
    ctx.beginPath();
    ctx.moveTo(t0[0], t0[1]);
    ctx.lineTo(t1[0], t1[1]);
    ctx.lineTo(t2[0], t2[1]);
    ctx.lineTo(t3[0], t3[1]);
    ctx.closePath();
    const midFar = [(t3[0] + t2[0]) / 2, (t3[1] + t2[1]) / 2];
    const midNear = [(t0[0] + t1[0]) / 2, (t0[1] + t1[1]) / 2];
    const sheenGrad = ctx.createLinearGradient(midFar[0], midFar[1], midNear[0], midNear[1]);
    sheenGrad.addColorStop(0, p.sheenA);
    sheenGrad.addColorStop(0.55, p.sheenB);
    sheenGrad.addColorStop(1, p.sheenC);
    ctx.fillStyle = sheenGrad;
    ctx.fill();
    ctx.restore();

    /* delicate boundary lattice â€” the measurement sites, connected */
    const N = 6;
    ctx.save();
    ctx.strokeStyle = p.lattice;
    ctx.lineWidth = 0.7;
    ctx.beginPath();
    for (let j = 0; j < N; j++) {
      for (let i = 0; i < N; i++) {
        const x = -hx * 0.84 + (i / (N - 1)) * hx * 1.68;
        const y = -hy * 0.84 + (j / (N - 1)) * hy * 1.68;
        const q = project(x, y, tz);
        if (i === 0) ctx.moveTo(q[0], q[1]);
        else ctx.lineTo(q[0], q[1]);
      }
    }
    for (let i = 0; i < N; i++) {
      for (let j = 0; j < N; j++) {
        const x = -hx * 0.84 + (i / (N - 1)) * hx * 1.68;
        const y = -hy * 0.84 + (j / (N - 1)) * hy * 1.68;
        const q = project(x, y, tz);
        if (j === 0) ctx.moveTo(q[0], q[1]);
        else ctx.lineTo(q[0], q[1]);
      }
    }
    ctx.stroke();
    ctx.restore();

    /* fine sensor nodes on the boundary plane; skip any that sit over the hero */
    const glowInfo = opts.glow !== undefined ? opts.glow : cache.glow;
    let scx = 0, scy = 0, srad = -1;
    if (glowInfo) {
      const cp = project(glowInfo.c[0], glowInfo.c[1], glowInfo.c[2]);
      scx = cp[0]; scy = cp[1]; srad = glowInfo.r * scale * 1.02;
    }
    ctx.save();
    ctx.shadowColor = p.sensorShadow;
    ctx.shadowBlur = 4;
    for (let j = 0; j < N; j++) {
      for (let i = 0; i < N; i++) {
        const x = -hx * 0.84 + (i / (N - 1)) * hx * 1.68;
        const y = -hy * 0.84 + (j / (N - 1)) * hy * 1.68;
        const q = project(x, y, tz);
        if (srad > 0 && Math.hypot(q[0] - scx, q[1] - scy) < srad) continue;
        ctx.beginPath();
        ctx.arc(q[0], q[1], 2.3, 0, Math.PI * 2);
        ctx.fillStyle = p.sensorOuter;
        ctx.fill();
        ctx.beginPath();
        ctx.arc(q[0], q[1], 1.1, 0, Math.PI * 2);
        ctx.fillStyle = p.sensorInner;
        ctx.fill();
      }
    }
    ctx.restore();

    /* luminous glass edge â€” the near edge opens around the hero, never slicing it */
    const uScar = c01((scx - t0[0]) / ((t1[0] - t0[0]) || 1));
    const gapA = c01(uScar - 0.18);
    const gapB = c01(uScar - 0.09);
    const gapC = c01(uScar + 0.09);
    const gapD = c01(uScar + 0.18);
    const nearGrad = ctx.createLinearGradient(t0[0], t0[1], t1[0], t1[1]);
    nearGrad.addColorStop(0, p.glassEdgeSoft);
    nearGrad.addColorStop(gapA, p.glassEdgeSoft);
    nearGrad.addColorStop(gapB, p.glassEdgeZero);
    nearGrad.addColorStop(gapC, p.glassEdgeZero);
    nearGrad.addColorStop(gapD, p.glassEdgeSoft);
    nearGrad.addColorStop(1, p.glassEdgeSoft);

    ctx.save();
    ctx.shadowColor = p.sensorShadow;
    ctx.shadowBlur = 8;
    ctx.strokeStyle = p.glassEdge;
    ctx.lineWidth = 5;
    ctx.beginPath();
    ctx.moveTo(t3[0], t3[1]); ctx.lineTo(t2[0], t2[1]); ctx.lineTo(t1[0], t1[1]);
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(t0[0], t0[1]); ctx.lineTo(t3[0], t3[1]);
    ctx.stroke();
    ctx.restore();

    ctx.lineWidth = 1;
    ctx.strokeStyle = p.glassEdgeFaint;
    ctx.beginPath();
    ctx.moveTo(t3[0], t3[1]); ctx.lineTo(t2[0], t2[1]); ctx.lineTo(t1[0], t1[1]);
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(t0[0], t0[1]); ctx.lineTo(t3[0], t3[1]);
    ctx.stroke();

    ctx.strokeStyle = nearGrad;
    ctx.beginPath();
    ctx.moveTo(t0[0], t0[1]); ctx.lineTo(t1[0], t1[1]);
    ctx.stroke();

    if (cutOn) {
      const p0 = project(-hx, -hy, cutZ), p1 = project(hx, -hy, cutZ);
      const p2 = project(hx, hy, cutZ), p3 = project(-hx, hy, cutZ);

      ctx.beginPath();
      ctx.moveTo(p0[0], p0[1]); ctx.lineTo(p1[0], p1[1]);
      ctx.lineTo(p2[0], p2[1]); ctx.lineTo(p3[0], p3[1]);
      ctx.closePath();
      ctx.fillStyle = p.cutFill;
      ctx.fill();

      const cap = opts.cap !== undefined ? opts.cap : cache.cap;
      const capStyle = opts.capStyle || "pred";
      if (showCap && cap && cap.length) {
        drawCap(ctx, cap, (gx, gy) => {
          const x = (gx - (g.nx - 1) / 2) * g.dx;
          const y = (gy - (g.ny - 1) / 2) * g.dy;
          return project(x, y, cutZ);
        }, capStyle, p);
      }

      /* in overlay mode, the truth section is a thin teal registration line */
      if (opts.truthCap && opts.truthCap.length) {
        const built = capPath(opts.truthCap, (gx, gy) => {
          const x = (gx - (g.nx - 1) / 2) * g.dx;
          const y = (gy - (g.ny - 1) / 2) * g.dy;
          return project(x, y, cutZ);
        });
        ctx.save();
        ctx.strokeStyle = p.capTruthBevel;
        ctx.lineWidth = 1.1;
        ctx.setLineDash([3, 3]);
        ctx.stroke(built.path);
        ctx.restore();
      }

      ctx.save();
      ctx.setLineDash([3, 5]);
      ctx.strokeStyle = p.cutLine;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(p0[0], p0[1]);
      ctx.lineTo(p1[0], p1[1]);
      ctx.lineTo(p2[0], p2[1]);
      ctx.lineTo(p3[0], p3[1]);
      ctx.closePath();
      ctx.stroke();
      ctx.restore();
    }

    /* orientation triad */
    if (opts.triad !== false) {
      const ox = W - 42, oy = 42, len = 18;
      const axes = [
        { dir: [1, 0, 0], col: p.axisX, label: "X" },
        { dir: [0, 1, 0], col: p.axisY, label: "Y" },
        { dir: [0, 0, 1], col: p.axisZ, label: "Z" }
      ];
      ctx.save();
      ctx.strokeStyle = p.axisRing;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.arc(ox, oy, 16.5, 0, Math.PI * 2);
      ctx.stroke();
      ctx.font = "500 7px 'Cascadia Mono',Consolas,monospace";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      for (const a of axes) {
        let dx = a.dir[0] * r[0] + a.dir[1] * r[1] + a.dir[2] * r[2];
        let dy = -(a.dir[0] * u[0] + a.dir[1] * u[1] + a.dir[2] * u[2]);
        const l = Math.hypot(dx, dy) || 1;
        dx /= l; dy /= l;
        ctx.strokeStyle = a.col;
        ctx.lineWidth = 1.15;
        ctx.beginPath();
        ctx.moveTo(ox, oy);
        ctx.lineTo(ox + dx * len, oy + dy * len);
        ctx.stroke();
        ctx.beginPath();
        ctx.arc(ox + dx * len, oy + dy * len, 1.5, 0, Math.PI * 2);
        ctx.fillStyle = a.col;
        ctx.fill();
        ctx.fillStyle = a.col;
        ctx.fillText(a.label, ox + dx * (len + 7), oy + dy * (len + 7));
      }
      ctx.beginPath();
      ctx.arc(ox, oy, 1.6, 0, Math.PI * 2);
      ctx.fillStyle = p.axisCenter;
      ctx.fill();
      ctx.restore();
      ctx.textAlign = "left";
      ctx.textBaseline = "alphabetic";
    }
  }

  function drawSplitMarks(ctx, W, H, pal, rawMode) {
    const p = pal.overlay;
    ctx.save();
    ctx.strokeStyle = p.divider;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(W / 2 + 0.5, 16);
    ctx.lineTo(W / 2 + 0.5, H - 16);
    ctx.stroke();

    const y = H - 25;
    ctx.font = "600 8px 'Cascadia Mono',Consolas,monospace";
    ctx.fillStyle = p.overlayInk;
    ctx.textAlign = "right";
    ctx.fillText(rawMode ? "RAW" : "CALIBRATED", W / 2 - 18, y);
    ctx.textAlign = "left";
    ctx.fillStyle = p.overlayInk;
    ctx.fillText("GROUND TRUTH", W / 2 + 18, y);
    ctx.restore();
  }

  window.DMScene3D = {
    init: init,
    render: render,
    voxelCount: voxelCount,
    available: () => ok
  };
})();
