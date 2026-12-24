#!/usr/bin/env python3
"""
DeepMyo-3D Console - voxel table -> browser payload converter.

Reads the two exported benchmark tables and writes compact JS payloads
(one file per case) that the static viewer loads directly from disk.

Real inputs
-----------
MATLAB  (transmural scar)      : D_calibrated.csv
openCARP (hidden mid-wall scar): calibrated_mid_layerwise.csv

Nothing is invented here: every number shown by the GUI is recomputed
from these tables, and the recomputed raw/calibrated metrics reproduce
the published Tables 1-2 exactly.

Usage
-----
    python convert.py
"""
from __future__ import annotations

import base64
import json
import os
from dataclasses import dataclass

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "data")
os.makedirs(OUT_DIR, exist_ok=True)


@dataclass
class CaseSpec:
    case_id: str
    label: str
    short: str
    solver: str
    domain_mm: str
    csv_path: str
    d_units: str
    col_raw: str
    col_cal: str = "pred_scar_blind_6sd"
    col_truth: str = "true_scar"
    col_d_raw: str = "D_trace_pred"
    col_d_cal: str = "D_trace_pred_calibrated"
    col_d_true: str = "D_trace_true"
    col_err: str = "D_trace_cal_error_abs"
    col_conf: str = "c_pred_calibrated"


CASES = [
    CaseSpec(
        case_id="matlab",
        label="Transmural scar",
        short="A · Transmural",
        solver="MATLAB finite difference",
        domain_mm="10 × 10 × 1.0 mm",
        csv_path=r"C:\Users\ASUS\Downloads\D_calibrated.csv",
        d_units="mm²/ms",
        col_raw="core_pred",
    ),
    CaseSpec(
        case_id="opencarp",
        label="Hidden mid-wall scar",
        short="B · Mid-wall",
        solver="openCARP finite element",
        domain_mm="20 × 20 × 5.0 mm",
        csv_path=r"C:\Users\ASUS\Downloads\calibrated_mid_layerwise.csv",
        d_units="cm²/s",
        col_raw="scar_pred",
    ),
]


# ---------------------------------------------------------------- helpers
def b64(arr: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(arr, dtype=np.uint8).tobytes()).decode("ascii")


def quantize(values: np.ndarray, vmin: float, vmax: float) -> np.ndarray:
    if vmax <= vmin:
        return np.zeros(values.shape, dtype=np.uint8)
    scaled = (values - vmin) / (vmax - vmin) * 255.0
    return np.clip(np.round(scaled), 0, 255).astype(np.uint8)


def mask_metrics(df: pd.DataFrame, truth: np.ndarray, pred: np.ndarray) -> dict:
    """Dice / precision / recall / volume / centroid, same definitions as the paper."""
    tp = int(np.sum(truth & pred))
    fp = int(np.sum(~truth & pred))
    fn = int(np.sum(truth & ~pred))
    denom = 2 * tp + fp + fn
    dice = (2.0 * tp / denom) if denom else 0.0
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    gt_vol = float(truth.mean() * 100.0)
    pred_vol = float(pred.mean() * 100.0)
    vol_err = abs(pred_vol - gt_vol) / gt_vol * 100.0 if gt_vol > 0 else 0.0
    if pred.any() and truth.any():
        c_pred = df.loc[pred, ["x", "y", "z"]].to_numpy().mean(axis=0)
        c_true = df.loc[truth, ["x", "y", "z"]].to_numpy().mean(axis=0)
        centroid = float(np.linalg.norm(c_pred - c_true))
    else:
        centroid = float("nan")
    return {
        "dice": round(dice, 3),
        "precision": round(prec * 100.0, 1),
        "recall": round(rec * 100.0, 1),
        "volume": round(pred_vol, 2),
        "volume_error": round(vol_err, 1),
        "centroid": round(centroid, 2) if np.isfinite(centroid) else None,
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def per_layer(df: pd.DataFrame, truth_col: str, raw_col: str, cal_col: str) -> list[dict]:
    rows = []
    for z in sorted(df["z"].unique()):
        layer = df[df["z"] == z]
        truth = layer[truth_col].to_numpy().astype(bool)
        # a layer whose GT is empty is not a meaningful Dice layer
        skip = int(truth.sum()) == 0
        entry = {"z": round(float(z), 3), "gt": int(truth.sum())}
        for key, col in (("raw", raw_col), ("cal", cal_col)):
            pred = layer[col].to_numpy().astype(bool)
            if skip:
                entry[key] = None
            else:
                entry[key] = {
                    "dice": round(mask_metrics(layer, truth, pred)["dice"], 3),
                    "recall": mask_metrics(layer, truth, pred)["recall"],
                    "precision": mask_metrics(layer, truth, pred)["precision"],
                }
        rows.append(entry)
    return rows


# ---------------------------------------------------------------- build
def build(spec: CaseSpec) -> dict:
    df = pd.read_csv(spec.csv_path)

    xs = np.round(np.sort(df["x"].unique()), 6)
    ys = np.round(np.sort(df["y"].unique()), 6)
    zs = np.round(np.sort(df["z"].unique()), 6)
    nx, ny, nz = len(xs), len(ys), len(zs)

    ix = np.searchsorted(xs, np.round(df["x"].to_numpy(), 6))
    iy = np.searchsorted(ys, np.round(df["y"].to_numpy(), 6))
    iz = np.searchsorted(zs, np.round(df["z"].to_numpy(), 6))
    flat = ix + iy * nx + iz * nx * ny

    n = nx * ny * nz
    valid = np.zeros(n, dtype=np.uint8)
    valid[flat] = 1

    def grid_of(col: str) -> np.ndarray:
        arr = np.zeros(n, dtype=np.float64)
        arr[flat] = df[col].to_numpy(dtype=np.float64)
        return arr

    d_true = grid_of(spec.col_d_true)
    d_raw = grid_of(spec.col_d_raw)
    d_cal = grid_of(spec.col_d_cal)
    err = grid_of(spec.col_err)

    mask_raw = grid_of(spec.col_raw).astype(np.uint8)
    mask_cal = grid_of(spec.col_cal).astype(np.uint8)
    truth = grid_of(spec.col_truth).astype(np.uint8)
    mask_raw[valid == 0] = 0
    mask_cal[valid == 0] = 0
    truth[valid == 0] = 0

    dmin = float(np.nanmin(d_true[valid == 1]))
    dmax = float(np.nanmax(d_true[valid == 1]))
    emax = float(np.nanmax(err)) if np.nanmax(err) > 0 else 1.0

    # metrics are computed on the exported rows (the 489 missing MATLAB
    # voxels are simply absent, exactly as in the published tables)
    rows_truth = df[spec.col_truth].to_numpy().astype(bool)
    rows_raw = df[spec.col_raw].to_numpy().astype(bool)
    rows_cal = df[spec.col_cal].to_numpy().astype(bool)

    raw_metrics = mask_metrics(df, rows_truth, rows_raw)
    cal_metrics = mask_metrics(df, rows_truth, rows_cal)
    for key, col in (("raw", spec.col_d_raw), ("cal", spec.col_d_cal)):
        m = raw_metrics if key == "raw" else cal_metrics
        m["mae"] = round(float(np.abs(df[col] - df[spec.col_d_true]).mean()), 4)

    gt_centroid = df.loc[rows_truth, ["x", "y", "z"]].to_numpy().mean(axis=0)
    scar_depth = float(zs.max() - gt_centroid[2])
    if cal_metrics["tp"]:
        cal_centroid = df.loc[rows_cal, ["x", "y", "z"]].to_numpy().mean(axis=0)
        cal_depth = float(zs.max() - cal_centroid[2])
    else:
        cal_depth = None

    # default threshold position = quantile matching the calibrated mask volume
    cal_volume = cal_metrics["volume"] / 100.0
    ordered = np.sort(d_cal[valid == 1])
    q_index = int(np.clip(round(cal_volume * (len(ordered) - 1)), 0, len(ordered) - 1))
    default_threshold = float(ordered[q_index])

    payload = {
        "id": spec.case_id,
        "label": spec.label,
        "short": spec.short,
        "solver": spec.solver,
        "domain": spec.domain_mm,
        "dUnits": spec.d_units,
        "n": int(valid.sum()),
        "grid": {
            "nx": int(nx),
            "ny": int(ny),
            "nz": int(nz),
            "dx": round(float(xs[1] - xs[0]), 6) if nx > 1 else 0.0,
            "dy": round(float(ys[1] - ys[0]), 6) if ny > 1 else 0.0,
            "dz": round(float(zs[1] - zs[0]), 6) if nz > 1 else 0.0,
            "x0": round(float(xs[0]), 6),
            "y0": round(float(ys[0]), 6),
            "z0": round(float(zs[0]), 6),
        },
        "scales": {"dmin": round(dmin, 6), "dmax": round(dmax, 6), "emax": round(emax, 6)},
        "thresholdDefault": round(default_threshold, 6),
        "fields": {
            "Dcal": {"data": b64(quantize(d_cal, dmin, dmax)), "min": round(dmin, 6), "max": round(dmax, 6)},
            "Draw": {"data": b64(quantize(d_raw, dmin, dmax)), "min": round(dmin, 6), "max": round(dmax, 6)},
            "err": {"data": b64(quantize(err, 0.0, emax)), "min": 0.0, "max": round(emax, 6)},
            "maskCal": {"data": b64(mask_cal)},
            "maskRaw": {"data": b64(mask_raw)},
            "truth": {"data": b64(truth)},
            "valid": {"data": b64(valid)},
        },
        "metrics": {
            "raw": raw_metrics,
            "cal": cal_metrics,
            "gtVolume": round(float(rows_truth.mean() * 100.0), 2),
            "calVolume": round(float(rows_cal.mean() * 100.0), 2),
            "rawVolume": round(float(rows_raw.mean() * 100.0), 2),
            "gtDepth": round(scar_depth, 2),
            "calDepth": round(cal_depth, 2) if cal_depth is not None else None,
            "voxelVolume": round(float(np.prod([xs[1] - xs[0], ys[1] - ys[0], zs[1] - zs[0]])), 6)
            if nx > 1 and ny > 1 and nz > 1
            else None,
        },
        "layers": per_layer(df, spec.col_truth, spec.col_raw, spec.col_cal),
    }
    return payload


def main() -> None:
    for spec in CASES:
        payload = build(spec)
        path = os.path.join(OUT_DIR, f"{spec.case_id}.js")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write("window.DEEPMYO_CASES = window.DEEPMYO_CASES || [];\n")
            fh.write("window.DEEPMYO_CASES.push(")
            json.dump(payload, fh, separators=(",", ":"))
            fh.write(");\n")
        size_mb = os.path.getsize(path) / 1024 / 1024
        print(
            f"{spec.case_id:9s} grid={payload['grid']['nx']}x{payload['grid']['ny']}x{payload['grid']['nz']}"
            f"  n={payload['n']:6d}  dice raw={payload['metrics']['raw']['dice']:.3f}"
            f" cal={payload['metrics']['cal']['dice']:.3f}  file={size_mb:.2f} MB"
        )


if __name__ == "__main__":
    main()
