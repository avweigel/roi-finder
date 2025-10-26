#!/usr/bin/env python3
"""
compute_min_roi.py

Compute the minimal ROI that contains all line segments listed in one or more CSV files.

Each CSV row should describe a line segment with endpoint coordinates. The tool
supports both 2D and 3D. It can also account for voxel size, add a safety margin,
and clamp to a known image volume shape if you pass it.

Supported input column patterns (case insensitive, extra columns are ignored):

2D options:
  - x1, y1, x2, y2
  - x_start, y_start, x_end, y_end

3D options:
  - x1, y1, z1, x2, y2, z2
  - x_start, y_start, z_start, x_end, y_end, z_end

If your CSV uses different names, use --cols to map your column names.

Examples
--------
# Basic 2D
python compute_min_roi.py lines.csv

# 3D with margin of 3 voxels and output JSON path
python compute_min_roi.py lines3d.csv --margin 3 --out roi.json

# Multiple CSVs at once
python compute_min_roi.py a.csv b.csv c.csv

# Custom column names
python compute_min_roi.py my.csv \
  --cols x1=X_start y1=Y_start x2=X_stop y2=Y_stop

# Clamp to a known image volume size (Z,Y,X) and force ints
python compute_min_roi.py lines3d.csv --shape 64 512 512 --int

# Supply voxel size to also report the ROI in physical units
python compute_min_roi.py lines3d.csv --voxel-size 0.3 0.01 0.01

Output
------
Printed JSON to stdout by default, or to --out. Keys included:
  kind: "2d" or "3d"
  mins: [z_min, y_min, x_min] for 3D or [y_min, x_min] for 2D
  maxs: [z_max, y_max, x_max] inclusive max before clamping and margin
  roi_index: origin + size in index units (z0, y0, x0, dz, dy, dx) or (y0, x0, dy, dx)
  roi_physical: same in physical units if --voxel-size was provided
  points_count: number of endpoints aggregated
  files: list of processed CSVs
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import pandas as pd
import numpy as np

DEFAULT_PATTERNS_2D = [
    ["x1", "y1", "x2", "y2"],
    ["x_start", "y_start", "x_end", "y_end"],
]
DEFAULT_PATTERNS_3D = [
    ["x1", "y1", "z1", "x2", "y2", "z2"],
    ["x_start", "y_start", "z_start", "x_end", "y_end", "z_end"],
]


def _lower_cols(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [c.strip().lower() for c in df.columns]
    return df


def _find_columns(df: pd.DataFrame, user_map: Dict[str, str] | None) -> Tuple[bool, List[str]]:
    ldf = _lower_cols(df)

    if user_map:
        umap = {k.lower(): v.lower() for k, v in user_map.items()}
        canon2d = ["x1", "y1", "x2", "y2"]
        canon3d = ["x1", "y1", "z1", "x2", "y2", "z2"]
        if all(umap.get(k) in ldf.columns for k in canon3d):
            return True, [umap[k] for k in canon3d]
        if all(umap.get(k) in ldf.columns for k in canon2d):
            return False, [umap[k] for k in canon2d]
        raise ValueError("--cols mapping did not match required column set")

    for patt in DEFAULT_PATTERNS_3D:
        if all(c in ldf.columns for c in patt):
            return True, patt
    for patt in DEFAULT_PATTERNS_2D:
        if all(c in ldf.columns for c in patt):
            return False, patt

    raise ValueError(
        "Could not infer column names. Use --cols to map your CSV columns to x1,y1,(z1),x2,y2,(z2)."
    )


def _collect_points_from_file(path: Path, user_map: Dict[str, str] | None):
    df = pd.read_csv(path)
    is3d, cols = _find_columns(df, user_map)
    ldf = _lower_cols(df)

    if is3d:
        x1, y1, z1, x2, y2, z2 = (ldf[c].to_numpy(dtype=float) for c in cols)
        pts = np.vstack([
            np.stack([z1, y1, x1], axis=1),
            np.stack([z2, y2, x2], axis=1),
        ])
    else:
        x1, y1, x2, y2 = (ldf[c].to_numpy(dtype=float) for c in cols)
        pts = np.vstack([
            np.stack([y1, x1], axis=1),
            np.stack([y2, x2], axis=1),
        ])
    return pts, is3d, len(ldf)


def _min_max(pts: np.ndarray):
    mins = np.floor(np.min(pts, axis=0))
    maxs = np.ceil(np.max(pts, axis=0))
    return mins, maxs


def _apply_margin(mins: np.ndarray, maxs: np.ndarray, margin: float):
    if margin <= 0:
        return mins, maxs
    return mins - margin, maxs + margin


def _clamp_to_shape(mins: np.ndarray, maxs: np.ndarray, shape: Optional[Sequence[int]], to_int: bool):
    if shape is None:
        return (np.floor(mins).astype(int), np.ceil(maxs).astype(int)) if to_int else (mins, maxs)
    if len(shape) != len(mins):
        raise ValueError(f"Shape length {len(shape)} does not match data dimensionality {len(mins)}")
    mins = np.maximum(mins, 0)
    maxs = np.minimum(maxs, np.array(shape) - 1)
    return (np.floor(mins).astype(int), np.ceil(maxs).astype(int)) if to_int else (mins, maxs)


def _roi_from_min_max(mins: np.ndarray, maxs: np.ndarray):
    sizes = (maxs - mins) + 1
    return mins, sizes


def _physical(mins: np.ndarray, sizes: np.ndarray, voxel_size: Optional[Sequence[float]]):
    if voxel_size is None:
        return None
    v = np.asarray(voxel_size, dtype=float)
    if len(v) != len(mins):
        raise ValueError("Voxel size dimensionality does not match data")
    origin = mins * v
    size = sizes * v
    return origin.tolist(), size.tolist()


def compute_roi(csv_paths, margin=0.0, shape=None, voxel_size=None, to_int=False, cols_map=None):
    all_pts = []
    is3d_final = None
    rows_total = 0

    for p in csv_paths:
        pts, is3d, nrows = _collect_points_from_file(Path(p), cols_map)
        if is3d_final is None:
            is3d_final = is3d
        elif is3d_final != is3d:
            raise ValueError("Mixed 2D and 3D CSVs are not supported")
        all_pts.append(pts)
        rows_total += nrows

    if not all_pts:
        raise ValueError("No points loaded")

    pts_all = np.vstack(all_pts)
    mins, maxs = _min_max(pts_all)
    mins, maxs = _apply_margin(mins, maxs, margin)
    mins, maxs = _clamp_to_shape(mins, maxs, shape, to_int)
    origin, sizes = _roi_from_min_max(mins, maxs)

    origin_list = origin.astype(int).tolist() if to_int else origin.tolist()
    sizes_list = sizes.astype(int).tolist() if to_int else sizes.tolist()

    phys = _physical(origin, sizes, voxel_size)

    return {
        "kind": "3d" if is3d_final else "2d",
        "mins": origin_list,
        "maxs": maxs.astype(int).tolist() if to_int else maxs.tolist(),
        "roi_index": origin_list + sizes_list,
        "roi_physical": None if phys is None else list(phys[0]) + list(phys[1]),
        "points_count": int(pts_all.shape[0]),
        "files": [str(Path(p)) for p in csv_paths],
    }


def parse_cols_map(items):
    mapping = {}
    for it in items:
        if "=" not in it:
            raise argparse.ArgumentTypeError("--cols entries must be in canonical=actual form")
        k, v = it.split("=", 1)
        mapping[k.strip()] = v.strip()
    return mapping


def build_argparser():
    p = argparse.ArgumentParser(description="Compute minimal ROI from line coordinate CSVs")
    p.add_argument("csv", nargs="+", help="Input CSV paths")
    p.add_argument("--margin", type=float, default=0.0, help="Margin to add around ROI")
    p.add_argument("--shape", type=int, nargs="+", help="Volume shape dims")
    p.add_argument("--voxel-size", type=float, nargs="+", help="Voxel size per dim")
    p.add_argument("--int", action="store_true", help="Round ROI to ints")
    p.add_argument("--out", type=str, help="Output JSON path")
    p.add_argument("--cols", nargs="+", help="Column mapping entries like x1=X_start")
    return p


def main(argv=None):
    ap = build_argparser()
    args = ap.parse_args(argv)

    cols_map = parse_cols_map(args.cols) if args.cols else None

    result = compute_roi(
        csv_paths=[Path(p) for p in args.csv],
        margin=args.margin,
        shape=args.shape,
        voxel_size=args.voxel_size,
        to_int=bool(args.__dict__["int"]),
        cols_map=cols_map,
    )

    js = json.dumps(result, indent=2)
    if args.out:
        Path(args.out).write_text(js)
    else:
        print(js)


if __name__ == "__main__":
    main()
