# DeepMyo-3D · Fibrosis Imaging Workstation

A static, dependency-free viewer for the intramural fibrosis reconstructions in the
DeepMyo-3D benchmark. It replays the precomputed voxel tables in the browser and presents
them as a quantitative imaging workstation — not a clinical product.

Two complete themes share one layout and one set of interactions:

- **Dark** — deep slate, luminous data colours and a glass tissue stage.
- **Light** — cool porcelain, precise ink and the same data colours on a bright stage.

![DeepMyo-3D workstation, Dark theme](preview.png)
*Case B (openCARP), calibrated specimen, Dark theme, 1600×1000.*

![DeepMyo-3D workstation, Light theme](preview_matlab.png)
*Case A (MATLAB), calibrated × ground-truth overlay, Light theme, 1600×1000.*

---

## What this is

- **Replays two precomputed cases** from the exported voxel tables. Nothing is inferred or
  solved at runtime.
- **Treats Raw, Calibrated and Ground Truth as three complete 3D specimens**, each with its
  own 3D reconstruction, axial series, layer thumbnails, Dice score and metric cards.
- **Shows the D∥ diffusivity field**, the raw and depth-calibrated predicted masks, and the
  ground-truth mask — in 3D and in axial section.
- **Recomputes every metric in the browser** (Dice, precision, recall, volume, volume error,
  centroid error, D∥ MAE) directly from the voxel values. The numbers reproduce the
  published raw → calibrated tables exactly.
- **Includes a printable one-page A4 landscape plate** and addressable deep links for
  reproducible figures.

---

## Specimens, truth and comparisons

### Three first-class 3D specimens

The **Specimen** control, the three Dice bars and the three field-comparison thumbnails all
switch between complete specimens:

| Specimen | Colour | What it is |
|---|---|---|
| **Raw** | gold / amber | Raw network mask thresholded globally on D∥, before depth calibration |
| **Calibrated** | coral / orange | Blind 6σ depth-calibrated mask |
| **Ground truth** | mint / teal | Complete reference mask with measured contour rings |

Selecting **Raw** or **Calibrated** shows that predicted specimen alone and clears any
threshold what-if back to the stored pipeline mask. Selecting **Ground truth** shows the
reference mask as its own solid 3D specimen with solid-filled axial slices. Nothing is
borrowed from the prediction to draw the reference.

Ground-truth metrics are computed honestly from the reference mask against itself:

- Dice `1.000`, precision `100.0 %`, recall `100.0 %`
- volume equals the case's ground-truth wall share, volume error `0.0 %`, centroid error
  `0.00 mm`
- **D∥ MAE is shown as `—`**, never as a fabricated number. Its card explains that D∥ MAE is
  not defined for the reference mask.

### Overlay and Split

**Overlay** shows the translucent ground-truth surface and measured rings over the active
prediction specimen, so shape agreement and disagreement read in one view. **Split** places
the prediction specimen and the ground-truth specimen side by side with a divider and
labels (`RAW` or `CALIBRATED` on the left, `GROUND TRUTH` on the right).

- The prediction source in comparison is the last selected estimation field (`Raw` or
  `Calibrated`). For example: choose **Calibrated**, then **Overlay** for Calibrated ×
  Ground truth; choose **Raw**, then **Split** for Raw × Ground truth.
- Pressing the active comparison button again returns to the single predicted specimen.
- Selecting **Raw**, **Calibrated** or **Ground truth** while comparing exits the comparison
  to that single specimen.
- The Dice bars and field-comparison thumbnails mark the prediction in the comparison as
  the **source** and Ground truth as **included**. In single-specimen mode the active
  specimen is highlighted instead.

Case switching preserves the current view/field (for example, staying in Calibrated ×
Ground truth with the same field highlighted) while resetting the depth cut to the full
wall, the axial slice to that case's informative layer, and threshold mode to the stored
pipeline mask.

### How the 3D is drawn

The volume is a **display reconstruction**, not a stack of cubes. The stored binary mask is
Gaussian-smoothed in 3D, an iso-surface is extracted with marching tetrahedra, and the
result is shaded with vertex-baked ambient occlusion and a camera-relative studio rig in
WebGL. The surface carries fine 3D value noise so the specimen reads as fibrous tissue
rather than a smooth ball. The tissue block is a translucent glass slab (slate glass in
Dark, pale glass in Light); boundary measurement sites are drawn on its top face as a fine
lattice of sensor dots, masked where the specimen covers them. The depth cut clips the
surface and paints a flat section cap with a thin rim, not a dome.

- Raw uses a gold mesh/cap palette, Calibrated coral/orange, Ground truth mint/teal.
- Ground truth has solid measured contour rings; in Overlay it becomes a translucent
  surface with those rings so the prediction stays readable.
- Empty layers are handled honestly: a cut with no voxels leaves the stage empty with a
  matching message, and empty layer thumbnails are labelled `no scar` or `no truth`.

### Canvas fallback

If WebGL is unavailable or fails to initialise, the workstation automatically switches to a
2D Canvas voxel renderer. The stage badge reads **Canvas fallback**, the controls, themes,
metrics, comparison modes, slice and thumbnails all keep working, and the print snapshot
still works. The fallback is a stepped voxel display rather than the smooth WebGL surface.

---

## What this is not

- Not a diagnostic system. The data is synthetic benchmark data and the header says
  *Research prototype · Synthetic data · Not for clinical use* at all times.
- **No invented patient information, surface voltage traces or electrode coordinates.**
  Those signals are not in the source tables. The boundary schematic is a tissue-surface
  illustration, not an electrode layout.
- Not a live model. Both cases are replayed from disk; there is no live AI inference.
- Not anatomy beyond the data: the block is a tissue slab/wall, not a whole ventricle.

---

## Run

Open `index.html` in a modern browser. `file://` works — no server, no build step, no CDN,
no external fonts.

To regenerate the payloads from the source tables:

```bash
pip install pandas numpy
python convert.py
```

`convert.py` reads the two CSV paths declared in `CASES` (top of the file) and rewrites
`data/matlab.js` and `data/opencarp.js`. Nothing else needs to be rebuilt.

---

## Cases (from the exported tables)

| | A · Transmural | B · Mid-wall |
|---|---|---|
| Solver | MATLAB finite difference | openCARP finite element |
| Domain | 10 × 10 × 1.0 mm | 20 × 20 × 5.0 mm |
| Grid | 100 × 100 × 8 @ 0.1 mm | 39 × 39 × 9 @ 0.5 mm |
| Exported voxels | 79,511 / 80,000 | 13,689 / 13,689 |
| Ground-truth volume | 4.85 % | 11.30 % |
| D∥ units | mm²/ms | cm²/s |
| Dice, raw → calibrated | **0.596 → 0.726** | **0.289 → 0.721** |
| Precision, raw → calibrated | 78.8 % → 64.7 % | 17.0 % → 74.8 % |
| Recall, raw → calibrated | 47.9 % → 82.7 % | 98.1 % → 69.6 % |
| Predicted volume, raw → calibrated | 2.95 % → 6.19 % | 65.26 % → 10.50 % |
| Volume error, raw → calibrated | 39.2 % → 27.8 % | 477.5 % → 7.0 % |
| Centroid error, raw → calibrated | 0.23 → 0.44 mm | 0.18 → 1.50 mm |
| D∥ MAE, raw → calibrated | 0.0362 → 0.0052 mm²/ms | 1.3083 → 0.2185 cm²/s |

Raw masks: `core_pred` (MATLAB) and `scar_pred` (openCARP). Calibrated masks:
`pred_scar_blind_6sd` in both tables. Ground truth: `true_scar`.

---

## Reading the UI

- **Header** — benchmark case tabs, the persistent research disclaimer, the Light / Dark
  theme toggle and **Print plate**.
- **Left rail** — active study identity and metadata (field of view, voxel grid, valid
  voxels, ground-truth share, D∥ range and units), exploration controls, the boundary-input
  schematic, and data provenance.
- **Centre stage** — the volumetric reconstruction. The stage head carries the render badge
  (WebGL / Canvas fallback), reset-view button, Specimen selector, Compare buttons
  (Overlay / Split) and the current view title. The stage HUD reports the active specimen
  and cut/field context; the stage foot reports the display exaggeration, visible voxel
  counts, legend and view hint. A full-width horizontal depth slider sits above the stage
  with clearly surfaced endpoints and a draggable thumb.
- **Right rail** — **Dice agreement** hero with raw / calibrated / ground-truth bars, six
  metric cards (precision, recall, volume, volume error, centroid error, D∥ MAE) with raw
  reference values, the case's depth chart, the **Axial section** card with layer/exact-z
  readout, scale bar and optional D∥ heat map, the **Field comparison** strip, and the
  slice legend/note.
- **Footer** — **Depth series**: one centered thumbnail per layer, surface → interior, with
  the active layer framed in cyan. Layers with no scar/truth are shown as labelled empty
  tiles.

### Axial section and depth chart

The axial canvas is theme-aware and redraws when the theme, specimen, field, threshold,
contour or heatmap settings change. In prediction modes the ground-truth outline is a dashed
teal contour over the orange/coral mask; in Ground truth mode the reference mask is shown
solid on its own. The optional **D∥ heatmap** draws a smooth three-stop field behind the
section with a low/mid/high legend and keeps the predicted mask and truth outline legible.

The depth chart shows the active field's calibrated curve (filled) against raw (dashed
orange) with a marker at the current slice. Its default metric is case-specific because it
shows each case's dramatic failure mode:

- **Case A (MATLAB)** defaults to **Recall** across depth.
- **Case B (openCARP)** defaults to **Precision** across depth.

The **Dice / Recall / Precision** buttons on the chart switch metric; clicking any point on
the chart moves the depth cut and axial slice to that layer.

---

## Interactions

| Action | Result |
|---|---|
| Drag in the 3D view | Rotate the specimen slab (yaw / pitch) |
| Double-click the 3D view | Reset camera |
| Reset-view icon in the stage head | Return camera to the default view |
| **Raw / Calibrated** in Specimen | Show that complete 3D specimen alone; reset threshold mode |
| **Ground truth** in Specimen | Show the complete reference specimen alone |
| **Overlay / Split** | Compare the active field against Ground truth; press again to return to single prediction |
| **Dice bars** (Raw / Calibrated / Ground truth) | Jump to that specimen, exit threshold mode or comparison |
| **Field comparison thumbnails** | Jump to Raw, Calibrated or Ground truth |
| **Depth cut** slider | Peel layers off from the surface (`z ≤ …`); `all layers` at the far right |
| **Threshold on D∥** slider | Rebuild the mask live, recompute metrics, and switch out of Ground truth view to the predicted specimen |
| **Reset** (threshold row) | Return to the pipeline mask and default threshold |
| **Ground-truth contour** switch | Show / hide the dashed truth contour on the axial slice |
| **D∥ heatmap** switch | Show the diffusivity field behind the section |
| Click a depth-series thumbnail | Jump both the axial slice and 3D depth cut to that layer |
| **Dice / Recall / Precision** | Change the depth-chart metric |
| Click the depth chart | Move the depth cut and slice to the nearest layer |
| Case tab | Switch datasets, preserving view/field while resetting cut, slice and threshold state |
| **Light / Dark** | Switch the complete theme; the manual choice is remembered in `localStorage` (`dm3d-theme`) |
| **Print plate** | Flatten the stage and print a one-page A4 landscape plate |

### Threshold what-if

Threshold mode rebuilds the prediction mask live from the D∥ field at the chosen value.
It never modifies the stored pipeline mask. When active:

- the stage title reads **Threshold mask** and the legend reads threshold;
- the metrics chip switches to *Threshold mask recomputed in-browser; the pipeline
  comparison and published values stay unchanged*;
- the right-rail note names the active threshold; Reset returns to the pipeline mask.

In Overlay or Split, a threshold applies to the prediction side being compared with Ground
truth. Choosing Raw or Calibrated from Specimen clears the what-if.

---

## Print plate

**Print plate** (or Ctrl/Cmd+P) renders a single A4 landscape research plate:

1. `beforeprint` forces the Light palette, re-themes the 2D surfaces/chart/slice and redraws
   the 3D stage, then flattens the stage layers into the 2D `#printStage` snapshot so it
   survives print engines that skip WebGL canvases.
2. Print CSS hides the tabs, buttons, controls, field-comparison row, legends and footer and
   lays out the study metadata, boundary schematic and provenance on the left, the specimen
   stage in the centre, and the metric cards, depth chart and axial section on the right.
3. `afterprint` restores the previous theme and redraws live surfaces. A headless PDF export
   triggers the same `beforeprint` / `afterprint` pair automatically.

The plate has been verified to fit one A4 landscape page for both cases, in Ground truth
mode, and in Canvas fallback, with light 3D, readable metrics and no interactive chrome
leaking into the PDF. Browser print headers/footers remain under the browser's control.

---

## Deep links

Every view is addressable, which makes figures reproducible:

```
index.html?case=matlab&field=cal&view=both&cut=3&slice=3&heat=1&gt=1&theme=light
```

`cut` controls the 3D peel and `slice` the 2D section. The depth-series thumbnails and
slice slider keep them in sync during use; a URL can set them independently. Invalid or
out-of-range parameters are ignored or clamped safely.

| Param | Values | Meaning |
|---|---|---|
| `case` | `matlab`, `opencarp` | Case to load |
| `field` | `cal`, `raw` | Active pipeline mask / prediction source |
| `view` | `pred`, `truth`, `both`, `split` | Single prediction, complete Ground truth specimen, Overlay or Split |
| `theme` | `light`, `dark` | Colour theme |
| `cut` | `0 … nz-1` | 3D depth cut (layer index, 0-based) |
| `slice` | `0 … nz-1` | Axial slice (layer index, 0-based) |
| `thr` | number | Enter threshold mode at this D∥ value (clamped to the field range) |
| `heat` | `0`, `1` | D∥ heatmap behind the axial section |
| `gt` | `0`, `1` | Ground-truth contour on the axial section |
| `chart` | `dice`, `recall`, `precision` | Depth-chart metric |
| `yaw`, `pitch` | radians / clamped radians | Camera angle |

A theme passed in the URL applies to that view without overwriting the manually remembered
theme. The deliberately documented example from `app.js`
(`?case=matlab&field=raw&cut=3&slice=3&thr=0.1&heat=1&gt=0&view=truth&theme=light`) is also
supported: the explicit `view=truth` wins and shows the complete MATLAB reference specimen.

---

## Data mapping

Both tables share one schema. The only differences are the raw-mask column and the units.

| Field | MATLAB column | openCARP column |
|---|---|---|
| Raw mask | `core_pred` | `scar_pred` |
| Calibrated mask | `pred_scar_blind_6sd` | `pred_scar_blind_6sd` |
| Ground truth | `true_scar` | `true_scar` |
| D∥ prediction | `D_trace_pred` | `D_trace_pred` |
| D∥ calibrated | `D_trace_pred_calibrated` | `D_trace_pred_calibrated` |
| D∥ truth | `D_trace_true` | `D_trace_true` |
| Absolute error | `D_trace_cal_error_abs` | `D_trace_cal_error_abs` |

Coordinates (`x`, `y`, `z`) are voxel centres in mm. Volume percentages use the number of
**valid exported voxels** as the denominator, so the 489 absent MATLAB voxels do not count
as healthy tissue. The depth axis is drawn relative to the exported layers and labels each
layer with its exact z coordinate and layer number / count.

---

## Responsive layout

- **Desktop wider than 1100 px** — a fixed-height workstation shell: header, three-column
  main area with the stage in the centre, and footer. At 1600×1000 and 1440×900 all cards fit
  without rail scrolling; at shorter desktops (for example 1280×800) the side rails scroll
  internally while the stage and depth footer stay usable. Compact height rules tighten
  type, card padding, chart and plate sizes while keeping every control present.
- **Tablet and mobile at 1100 px and below** — natural document flow: the page scrolls
  vertically and the depth-series footer follows all content instead of covering it. The
  stage remains first, with controls and metrics flowing below; at tablet width the metric
  cards and slice card sit side by side. At narrow widths the stage legend and tip are
  hidden, controls span the width, and the thumbnail strip scrolls horizontally. Tested
  widths include 1024, 860, 640 and 440 px without horizontal overflow.

---

## Design rules

- **Dark** uses deep slate/near-black surfaces with luminous coral (calibrated), gold (raw),
  mint (teal ground truth) and cyan focus. **Light** uses cool porcelain surfaces with
  precise ink and the same data semantics.
- Typography is Segoe UI Variable / Segoe UI for interface text, with Cascadia Mono /
  Consolas for measurements. No external fonts, no CDNs.
- Rounded glass cards and a restrained stage viewport grid/glow replace the earlier
  archival/parchment styling. No blocky graphics in WebGL; the Canvas fallback is explicitly
  a voxel renderer and is labelled as such.
- Colour semantics are consistent everywhere (3D, Dice bars, slice legend, chart, rail):
  Raw = gold/amber, Calibrated = coral/orange, Ground truth = mint/teal, interaction focus =
  cyan/blue.
- Units and number formats switch per case (mm²/ms vs cm²/s); slider units match the field.
- The z axis is exaggerated per case so the thin slab is visible; the factor is printed in
  the stage foot (`z ×1.1`, `z ×3.3`). In-plane voxel sizes are true.
- No ECG traces, no invented anatomy or patient identifiers.

---

## Known limitations

- **MATLAB grid is 79,511 / 80,000 voxels** — 489 voxels are absent from the export and are
  drawn as light grey cells; they are excluded from all metrics.
- **MATLAB calibrated mask has 4 connected components**: the main scar (4,632 voxels), two
  thin components at the `x ≈ 9.9–10.0` domain edge (201 + 58 voxels) and one corner
  component (33 voxels). They are boundary artefacts of the blind detector, but they are
  part of the exported mask and the published Dice, so they are shown unfiltered in 3D,
  slices, thumbnails and the print plate.
- **openCARP boundary layers `z = 0.5` and `z = 4.5` contain no ground-truth scar.** The
  depth-series tiles mark them `no scar` / `no truth`; the chart handles them as part of the
  profile. This is the mid-wall story, not missing data.
- The 3D block is the **tissue slab/wall**, not a whole ventricle. No epicardial/endocardial
  anatomy is implied.
- Ground truth is the benchmark's synthetic label, not histology. The workstation is a
  research prototype and says so in the header at all times.
- **Replay only.** There is no live solver, no upload, and no patient workflow.
- **The 3D surface, contour rings and slice fills are display reconstructions.** The binary
  mask is smoothed and iso-surfaced (WebGL) or drawn as stepped voxels (Canvas fallback) for
  legibility; every metric is computed from the unsmoothed voxels. Very small components are
  kept, but their rendered shape is rounded at the chosen smoothing scale.
- Two cases only. No healthy control or additional dataset was fabricated.
- Print is tuned for A4 landscape and verified in Chromium/Edge; other browsers may apply
  their own page headers, margins or font substitution.

---

## Files

```
index.html            # workstation shell / markup, favicon, print stage canvas
css/app.css           # theme tokens, layout, responsive and print rules
js/app.js             # state, decoding, live metrics, truth specimen, views, print, deep links
js/render.js          # 2D renderers: slices, heatmap, contours, chart, surface schematic, Canvas fallback
js/scene3d.js         # WebGL scene: glass slab, Raw/Calibrated/Truth surfaces, rings, split labels, triad
convert.py            # CSV → base64 JS payloads + per-layer metrics
data/matlab.js        # case A payload
data/opencarp.js      # case B payload
preview.png           # case B, calibrated specimen, Dark, 1600×1000
preview_matlab.png    # case A, calibrated × ground-truth overlay, Light, 1600×1000
README.md             # this file
```
