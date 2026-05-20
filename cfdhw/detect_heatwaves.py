"""
Detect heatwaves using 90th percentile thresholds with minimum 3-day duration.
Uses the joint Tmax+Tmin criterion (both must exceed their respective 90th percentile).

Two detection modes (controlled by --raw flag):

  Default (smoothed): threshold and detection based on 5-day rolling means of
  Tmax and Tmin. Metrics (amplitude, severity) also use smoothed values.

  Raw (--raw): threshold and detection based on raw daily Tmax and Tmin.
  Metrics (amplitude, severity) also use raw values.

  In both modes, intensity is always computed from raw (tmax + tmin) / 2.

Outputs per-event metrics: duration, intensity, amplitude, severity.

Usage:

# Smoothed detection (default — primary threshold only)
datalad run \
    -m "detect heatwaves" \
    -i derivatives/precip-tmax-tmin-evapo_Peru-masked_1981-2015.nc \
    -o derivatives/heatwaves/heatwave_threshold.nc \
    -o derivatives/heatwaves/heatwave_mask.nc \
    -o derivatives/heatwaves/events_metrics.pkl \
    "python code/cfdhw/detect_heatwaves.py {inputs} {outputs}"

# With all 4 threshold variants (daily/pentad × all/warm months)
datalad run \
    -m "detect heatwaves (all threshold variants)" \
    -i derivatives/precip-tmax-tmin-evapo_Peru-masked_1981-2015.nc \
    -o derivatives/heatwaves/heatwave_threshold.nc \
    -o derivatives/heatwaves/heatwave_mask.nc \
    -o derivatives/heatwaves/events_metrics.pkl \
    -o derivatives/heatwaves/alternative-thresholds \
    "python code/cfdhw/detect_heatwaves.py --alternative-thresholds {inputs} {outputs}"

# Raw detection (for comparison)
datalad run \
    -m "detect heatwaves (raw)" \
    -i derivatives/precip-tmax-tmin-evapo_Peru-masked_1981-2015.nc \
    -o derivatives/heatwaves/raw/heatwave_threshold.nc \
    -o derivatives/heatwaves/raw/heatwave_mask.nc \
    -o derivatives/heatwaves/raw/events_metrics.pkl \
    "python code/cfdhw/detect_heatwaves.py --raw {inputs} {outputs}"
"""

import argparse
import os

import numpy as np
import pandas as pd
import xarray as xr
from joblib import Parallel, delayed
from joblib_progress import joblib_progress

from cfdhw.constants import *

INDEX_COLS = ["lat", "lon", "start_date", "peak_date", "end_date"]


# ---------------------------------------------------------------------------
# Pure-numpy helpers
# ---------------------------------------------------------------------------

def rolling_mean_5d(arr):
    """Centered 5-day rolling mean along axis 0. NaN at first/last 2 positions.

    Uses cumulative sums for O(n) performance regardless of window size.
    NaN pixels (all-NaN in time) propagate correctly via cumsum.
    """
    cumsum = np.cumsum(arr, axis=0)
    padded = np.concatenate(
        [np.zeros((1,) + arr.shape[1:], dtype=arr.dtype), cumsum], axis=0
    )
    out = np.full_like(arr, np.nan)
    out[2:-2] = (padded[5:] - padded[:-5]) / 5.0
    return out


def exceedance_bool(tmax, th_tmax, tmin, th_tmin):
    """Boolean exceedance array: 1.0 where exceeded, 0.0 where not, NaN where invalid."""
    valid = ~np.isnan(tmax) & ~np.isnan(tmin)
    exceed = (tmax > th_tmax) & (tmin > th_tmin)
    return np.where(valid, exceed.astype(np.float32), np.nan).astype(np.float32)


def detect_heatwave_1d(bool_1d):
    """Apply >=3-day consecutive duration filter to a boolean time series.

    Parameters
    ----------
    bool_1d : ndarray of float
        1.0 where threshold exceeded, 0.0 where not, NaN where invalid.

    Returns
    -------
    mask : ndarray of float32
        1.0 for heatwave days, 0.0 otherwise, NaN for invalid pixels.
    """
    n = len(bool_1d)

    if np.all(np.isnan(bool_1d)):
        return np.full(n, np.nan, dtype=np.float32)

    valid = (~np.isnan(bool_1d)) & (bool_1d > 0.5)
    mask = np.zeros(n, dtype=np.float32)

    dur = 0
    for i in range(n):
        if valid[i]:
            dur += 1
        else:
            if dur >= 3:
                mask[i - dur : i] = 1.0
            dur = 0
    if dur >= 3:
        mask[n - dur :] = 1.0

    return mask


def collect_events_1d(mask_1d, tmax_1d):
    """Extract event start/end/peak indices from a binary heatwave mask.

    Returns
    -------
    events : dict
        Keys: start_idxs, end_idxs, peak_idxs (lists of int).
        Empty dict if no events found.
    """
    if np.nansum(mask_1d) == 0:
        return {}

    diff = np.diff(mask_1d, prepend=0.0, append=0.0)
    starts = np.where(diff == 1.0)[0]
    ends = np.where(diff == -1.0)[0] - 1  # last day of event

    peak_idxs = []
    for s, e in zip(starts, ends):
        peak_idxs.append(s + int(np.nanargmax(tmax_1d[s : e + 1])))

    return {
        "start_idxs": starts.tolist(),
        "end_idxs": ends.tolist(),
        "peak_idxs": peak_idxs,
    }


def process_pixel(bool_1d, tmax_1d):
    """Detect heatwaves and collect events for one pixel."""
    mask = detect_heatwave_1d(bool_1d)
    events = collect_events_1d(mask, tmax_1d)
    return mask, events


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Detect heatwaves using 90th-percentile thresholds."
    )
    parser.add_argument(
        "inputs", nargs=1,
        help="-i prec-tmax-tmin-evapo_Peru-masked_1981-2015.nc",
    )
    parser.add_argument(
        "outputs", nargs="+",
        help="-o threshold.nc -o mask.nc -o events_metrics.pkl "
             "[-o alternative-thresholds/]",
    )
    parser.add_argument(
        "--alternative-thresholds", action="store_true",
        help="Also compute the 3 alternative threshold variants (1d_all, 1d_warm, 5d_warm).",
    )
    parser.add_argument(
        "--raw", action="store_true",
        help=(
            "Use raw daily Tmax/Tmin for threshold, detection, and metrics "
            "instead of 5-day rolling means. Automatically skips alternative "
            "thresholds (which are smoothed-only)."
        ),
    )
    args = parser.parse_args()

    path_data = args.inputs[0]
    path_heatwave_threshold = args.outputs[0]
    path_heatwave_mask = args.outputs[1]
    path_events_metrics = args.outputs[2]
    use_raw = args.raw
    compute_alt = args.alternative_thresholds and not use_raw
    threshold_dir = args.outputs[3] if compute_alt else None

    if threshold_dir is not None:
        os.makedirs(threshold_dir, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. Load data into numpy (float32 to save memory)
    # ------------------------------------------------------------------
    print("Loading data ...")
    ds = xr.open_dataset(path_data)
    tmax = ds["tmax"].values.astype(np.float32)  # (time, lat, lon)
    tmin = ds["tmin"].values.astype(np.float32)
    time_vals = ds.time.values
    lats = ds.lat.values
    lons = ds.lon.values
    n_time, n_lat, n_lon = tmax.shape

    print(f"  Shape: {n_time} days x {n_lat} lat x {n_lon} lon")

    # Time masks
    ref_mask = (time_vals >= np.datetime64(ref_begin)) & (
        time_vals <= np.datetime64(ref_end)
    )
    months = pd.DatetimeIndex(time_vals).month
    warm_mask = np.isin(months, warm_months)
    ref_warm_mask = ref_mask & warm_mask

    # ------------------------------------------------------------------
    # 2. Rolling 5-day means (vectorised cumsum, not dask)
    # ------------------------------------------------------------------
    print("Computing 5-day rolling means ...")
    tmax_5d = rolling_mean_5d(tmax)
    tmin_5d = rolling_mean_5d(tmin)

    # Select arrays for threshold computation and detection based on --raw flag
    if use_raw:
        print("Mode: RAW — using raw daily Tmax/Tmin for threshold and detection.")
        tmax_det = tmax
        tmin_det = tmin
    else:
        print("Mode: SMOOTHED — using 5-day rolling means for threshold and detection.")
        tmax_det = tmax_5d
        tmin_det = tmin_5d

    # ------------------------------------------------------------------
    # 3. 90th-percentile thresholds (4 variants)
    # ------------------------------------------------------------------
    print("Computing thresholds ...")
    if use_raw:
        # Raw mode: single primary variant using raw values
        th_tmax = {"primary": np.nanquantile(tmax_det[ref_mask], 0.9, axis=0)}
        th_tmin = {"primary": np.nanquantile(tmin_det[ref_mask], 0.9, axis=0)}
        variants = ["primary"]
    elif not compute_alt:
        th_tmax = {"5d_all": np.nanquantile(tmax_det[ref_mask], 0.9, axis=0)}
        th_tmin = {"5d_all": np.nanquantile(tmin_det[ref_mask], 0.9, axis=0)}
        variants = ["5d_all"]
    else:
        th_tmax = {
            "1d_all":  np.nanquantile(tmax[ref_mask], 0.9, axis=0),
            "5d_all":  np.nanquantile(tmax_5d[ref_mask], 0.9, axis=0),
            "1d_warm": np.nanquantile(tmax[ref_warm_mask], 0.9, axis=0),
            "5d_warm": np.nanquantile(tmax_5d[ref_warm_mask], 0.9, axis=0),
        }
        th_tmin = {
            "1d_all":  np.nanquantile(tmin[ref_mask], 0.9, axis=0),
            "5d_all":  np.nanquantile(tmin_5d[ref_mask], 0.9, axis=0),
            "1d_warm": np.nanquantile(tmin[ref_warm_mask], 0.9, axis=0),
            "5d_warm": np.nanquantile(tmin_5d[ref_warm_mask], 0.9, axis=0),
        }
        variants = ["1d_all", "1d_warm", "5d_all", "5d_warm"]

    # Map variant -> full-period temperature array for detection
    if use_raw:
        tmax_for = {"primary": tmax_det}
        tmin_for = {"primary": tmin_det}
    else:
        tmax_for = {"1d_all": tmax, "1d_warm": tmax, "5d_all": tmax_5d, "5d_warm": tmax_5d}
        tmin_for = {"1d_all": tmin, "1d_warm": tmin, "5d_all": tmin_5d, "5d_warm": tmin_5d}

    mask_filenames = {
        "1d_all":  "hw_mask_th_1d_all.nc",
        "1d_warm": "hw_mask_th_1d_warm.nc",
        "5d_all":  "hw_mask_th_5d_all.nc",
        "5d_warm": "hw_mask_th_5d_warm.nc",
    }
    threshold_labels = {
        "1d_all":  "threshold_1d_all",
        "1d_warm": "threshold_1d_warm",
        "5d_all":  "threshold_5d_all",
        "5d_warm": "threshold_5d_warm",
    }

    # ------------------------------------------------------------------
    # 4. Per-variant detection (sequential to limit memory)
    # ------------------------------------------------------------------
    primary_mask_3d = None
    primary_events = None

    for v in variants:
        is_primary = v in ("5d_all", "primary")

        # Compute boolean exceedance for this variant
        print(f"Detecting heatwaves for {v} ...")
        exc = exceedance_bool(
            tmax_for[v], th_tmax[v], tmin_for[v], th_tmin[v],
        )

        # Per-pixel detection with joblib (like detect_flash_drought.py)
        n_pixels = n_lat * n_lon
        if is_primary:
            with joblib_progress(f"  {v} (primary)", total=n_pixels):
                results = Parallel(n_jobs=-1)(
                    delayed(process_pixel)(
                        exc[:, ilat, ilon], tmax[:, ilat, ilon]
                    )
                    for ilat in range(n_lat)
                    for ilon in range(n_lon)
                )
            masks = [r[0] for r in results]
            primary_events = [r[1] for r in results]
        else:
            with joblib_progress(f"  {v}", total=n_pixels):
                masks = Parallel(n_jobs=-1)(
                    delayed(detect_heatwave_1d)(exc[:, ilat, ilon])
                    for ilat in range(n_lat)
                    for ilon in range(n_lon)
                )

        del exc

        # Reshape to 3D and save
        mask_3d = np.array(masks, dtype=np.float32).reshape(n_lat, n_lon, n_time)
        del masks

        if compute_alt:
            hw_da = xr.DataArray(
                mask_3d,
                coords=[lats, lons, time_vals],
                dims=["lat", "lon", "time"],
                name="heatwave",
            ).transpose("time", "lat", "lon")
            hw_da.to_netcdf(f"{threshold_dir}/{mask_filenames[v]}")

            # Save threshold map
            th_ds = xr.Dataset(
                {"tmax": (["lat", "lon"], th_tmax[v].astype(np.float32)),
                 "tmin": (["lat", "lon"], th_tmin[v].astype(np.float32))},
                coords={"lat": lats, "lon": lons},
            )
            th_ds.to_netcdf(f"{threshold_dir}/{threshold_labels[v]}")

        if is_primary:
            primary_mask_3d = mask_3d
        else:
            del mask_3d

    # ------------------------------------------------------------------
    # 5. Save primary mask and threshold
    # ------------------------------------------------------------------
    primary_key = "primary" if use_raw else "5d_all"
    mode_label = "raw" if use_raw else "5d_all"
    print(f"Saving primary mask ({mode_label}) ...")
    primary_da = xr.DataArray(
        primary_mask_3d,
        coords=[lats, lons, time_vals],
        dims=["lat", "lon", "time"],
        name="heatwave",
    ).transpose("time", "lat", "lon")
    primary_da.to_netcdf(path_heatwave_mask)

    th_primary = xr.Dataset(
        {"tmax": (["lat", "lon"], th_tmax[primary_key].astype(np.float32)),
         "tmin": (["lat", "lon"], th_tmin[primary_key].astype(np.float32))},
        coords={"lat": lats, "lon": lons},
    )
    th_primary.to_netcdf(path_heatwave_threshold)

    # ------------------------------------------------------------------
    # 6. Build events DataFrame with metrics
    # ------------------------------------------------------------------
    print("Building events with metrics ...")
    th_primary_tmax = th_tmax[primary_key]  # (lat, lon) — already in memory
    th_primary_tmin = th_tmin[primary_key]  # (lat, lon) — already in memory

    records = []
    for idx in range(n_lat * n_lon):
        events = primary_events[idx]
        if not events:
            continue
        ilat, ilon = divmod(idx, n_lon)
        lat, lon = float(lats[ilat]), float(lons[ilon])
        th_px_tmax = float(th_primary_tmax[ilat, ilon])
        th_px_tmin = float(th_primary_tmin[ilat, ilon])

        for j in range(len(events["start_idxs"])):
            si = events["start_idxs"][j]
            ei = events["end_idxs"][j]
            pi = events["peak_idxs"][j]

            # Raw tmax/tmin: always used for intensity (physical temperature)
            tmax_ev     = tmax[si : ei + 1, ilat, ilon]
            tmin_ev     = tmin[si : ei + 1, ilat, ilon]

            # Amplitude and severity use the same array as detection/threshold
            # to guarantee consistency (no negative severity).
            # --raw: tmax_det == tmax  |  smoothed: tmax_det == tmax_5d
            tmax_det_ev = tmax_det[si : ei + 1, ilat, ilon]
            tmin_det_ev = tmin_det[si : ei + 1, ilat, ilon]

            records.append({
                "lat": lat,
                "lon": lon,
                "start_date": pd.Timestamp(time_vals[si]),
                "peak_date": pd.Timestamp(time_vals[pi]),
                "end_date": pd.Timestamp(time_vals[ei]),
                "duration": ei - si + 1,
                "intensity": float(np.nanmean((tmax_det_ev - th_px_tmax))),
                "amplitude": float(np.nanmax(tmax_det_ev)) - th_px_tmax,
                "severity":  float(np.nansum(tmax_det_ev - th_px_tmax)),
            })

    df = pd.DataFrame(records)
    df = df.set_index(INDEX_COLS).sort_index()
    print(f"Saving events_metrics.pkl ({len(df)} events) ...")
    df.to_pickle(path_events_metrics)
    print("Done.")


if __name__ == "__main__":
    main()
