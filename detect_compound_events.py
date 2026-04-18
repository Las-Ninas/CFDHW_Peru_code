"""
Detect compound flash-drought + heatwave (CFDHW) events by intersecting
the FD and HW boolean masks, then computing per-event overlap metrics
(duration, amplitude, severity) and co-occurrence statistics (hazard ratio,
compound ratio).

Per-event metrics include individual FD/HW amplitudes and severities, plus
a joint compound severity following Alizadeh et al. (2023,
doi:10.1029/2023GL105453):

    cp_severity = sum( -SPEI-5d × normalized_tmax_5d )

where normalized_tmax_5d = (tmax_5d - p25) / (p75 - p25), with p25/p75
computed from tmax_5d over the reference period (1981–2010). The sum is
taken over all days in the compound event overlap window.

Usage:

datalad run \
    -m "detect compound events" \
    -i derivatives/precip-tmax-tmin-evapo_Peru-masked_1981-2015.nc \
    -i derivatives/flash_droughts/spei5.nc \
    -i derivatives/flash_droughts/flash_drought_mask.nc \
    -i derivatives/flash_droughts/flash_drought_threshold.nc \
    -i derivatives/flash_droughts/events_metrics.pkl \
    -i derivatives/heatwaves/heatwave_mask.nc \
    -i derivatives/heatwaves/heatwave_threshold.nc \
    -i derivatives/heatwaves/events_metrics.pkl \
    -o derivatives/compound_events/compound_events_mask.nc \
    -o derivatives/compound_events/events_metrics.pkl \
    -o derivatives/compound_events/hazard_ratio.nc \
    -o derivatives/compound_events/compound_ratio.nc \
    "python code/detect_compound_events.py {inputs} {outputs}"
"""

import argparse
import os

import numpy as np
import pandas as pd
import xarray as xr
from joblib import Parallel, delayed
from joblib_progress import joblib_progress

from constants import ref_begin, ref_end
from detect_heatwaves import rolling_mean_5d


# ---------------------------------------------------------------------------
# Per-pixel helpers
# ---------------------------------------------------------------------------

def _compound_severity(spei5, tmax_5d, tmax_5d_p25, tmax_5d_p75):
    """Compound severity over the overlap window (daily sum).

    cp_severity = sum( -spei5 * normalized_tmax )

    where normalized_tmax = (tmax_5d - p25) / (p75 - p25),
    with p25/p75 estimated from tmax_5d over the reference period.
    """
    iqr = tmax_5d_p75 - tmax_5d_p25
    if iqr == 0:
        return np.nan
    norm_tmax = (tmax_5d - tmax_5d_p25) / iqr
    return float(np.nansum(-spei5 * norm_tmax))


def find_compound_events_pixel(
    lat, lon, tmax_1d, tmax_5d_1d, spei5_1d, fd_mask_1d,
    hw_threshold, fd_threshold, tmax_5d_p25, tmax_5d_p75,
    fd_events_pixel, hw_events_pixel, time,
):
    """Find all overlapping FD-HW event pairs for a single pixel.

    Returns a list of dicts with overlap window, amplitudes, individual
    severities (fd_severity, hw_severity), and compound severity
    (cp_severity = sum of daily -SPEI-5d × normalized_tmax_5d).
    """
    if len(fd_events_pixel) == 0 or len(hw_events_pixel) == 0:
        return []

    fd_idx = fd_events_pixel.index.to_frame(index=False)
    hw_idx = hw_events_pixel.index.to_frame(index=False)

    fd_s = fd_idx["start_date"].values.astype("datetime64[ns]")
    fd_e = fd_idx["end_date"].values.astype("datetime64[ns]")
    hw_s = hw_idx["start_date"].values.astype("datetime64[ns]")
    hw_e = hw_idx["end_date"].values.astype("datetime64[ns]")

    # Broadcasting: (n_fd, 1) vs (1, n_hw) -> (n_fd, n_hw)
    ov_s = np.maximum(fd_s[:, None], hw_s[None, :])
    ov_e = np.minimum(fd_e[:, None], hw_e[None, :])
    valid = ov_s <= ov_e

    fi, hi = np.where(valid)
    if len(fi) == 0:
        return []

    records = []
    for k in range(len(fi)):
        s, e = ov_s[fi[k], hi[k]], ov_e[fi[k], hi[k]]
        i0 = np.searchsorted(time, s)
        i1 = np.searchsorted(time, e, side="right")
        fd_on = fd_mask_1d[i0:i1] == 1
        spei_ov    = spei5_1d[i0:i1][fd_on]
        tmax_5d_ov = tmax_5d_1d[i0:i1][fd_on]
        if len(spei_ov) == 0:
            continue
        # hw_amplitude and hw_severity use tmax_5d_ov (5-day rolling mean),
        # NOT raw tmax_ov. hw_threshold is the 90th percentile of tmax_5d,
        # so both must be on the same scale to guarantee non-negative values.
        # See CLAUDE.md § Methodological Decisions for full rationale.
        records.append({
            "lat": lat,
            "lon": lon,
            "fd_start":         pd.Timestamp(fd_s[fi[k]]),
            "fd_end":           pd.Timestamp(fd_e[fi[k]]),
            "hw_start":         pd.Timestamp(hw_s[hi[k]]),
            "hw_end":           pd.Timestamp(hw_e[hi[k]]),
            "start_date":       pd.Timestamp(s),
            "end_date":         pd.Timestamp(e),
            "duration":         int((e - s) / np.timedelta64(1, "D")) + 1,
            "fd_amplitude":     float((spei_ov - fd_threshold).min()),
            "fd_severity":      float((spei_ov - fd_threshold).sum()),
            "hw_amplitude":     float((tmax_5d_ov - hw_threshold).max()),
            "hw_severity":      float((tmax_5d_ov - hw_threshold).sum()),
            "cp_severity":      float(_compound_severity(
                                    spei5_1d[i0:i1], tmax_5d_1d[i0:i1],
                                    tmax_5d_p25, tmax_5d_p75)),
        })
    return records


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Detect compound flash-drought + heatwave events."
    )
    parser.add_argument(
        "inputs", nargs="+",
        help="-i data.nc -i spei5.nc -i fd_mask.nc -i fd_threshold.nc "
             "-i fd_events.pkl -i hw_mask.nc -i hw_threshold.nc -i hw_events.pkl",
    )
    parser.add_argument(
        "outputs", nargs=4,
        help="-o mask.nc -o events_metrics.pkl -o hazard_ratio.nc -o compound_ratio.nc",
    )
    args = parser.parse_args()

    # Parse inputs by content
    path_data = next(p for p in args.inputs if "precip-tmax" in p or "evapo" in p)
    path_spei = next(p for p in args.inputs if "spei" in p)
    path_fd_mask = next(p for p in args.inputs if "flash_drought_mask" in p)
    path_fd_threshold = next(p for p in args.inputs if "flash_drought_threshold" in p)
    path_fd_events = next(p for p in args.inputs if "flash_droughts" in p and p.endswith(".pkl"))
    path_hw_mask = next(p for p in args.inputs if "heatwave_mask" in p)
    path_hw_threshold = next(p for p in args.inputs if "heatwave_threshold" in p)
    path_hw_events = next(p for p in args.inputs if "heatwaves" in p and p.endswith(".pkl"))

    path_compound_mask = args.outputs[0]
    path_events_metrics = args.outputs[1]
    path_hr = args.outputs[2]
    path_cr = args.outputs[3]

    os.makedirs(os.path.dirname(path_compound_mask), exist_ok=True)

    # ------------------------------------------------------------------
    # 1. Load data
    # ------------------------------------------------------------------
    print("Loading data ...")
    tmax = xr.open_dataset(path_data)["tmax"]
    spei5 = xr.open_dataarray(path_spei)
    hw_mask = xr.open_dataarray(path_hw_mask)
    fd_mask = xr.open_dataarray(path_fd_mask)
    fd_metrics = pd.read_pickle(path_fd_events)
    hw_metrics = pd.read_pickle(path_hw_events)
    hw_threshold = xr.open_dataset(path_hw_threshold)["tmax"]
    fd_threshold = xr.open_dataset(path_fd_threshold)["spei5_p40"]

    time = tmax.time.values

    # ------------------------------------------------------------------
    # 2. Compound mask: FD AND HW
    # ------------------------------------------------------------------
    print("Computing compound mask (FD AND HW) ...")
    hw_mask, fd_mask = xr.align(hw_mask, fd_mask, join="inner")
    invalid = hw_mask.isnull() | fd_mask.isnull()
    compound_mask = ((hw_mask == 1) & (fd_mask == 1)).astype(float).where(~invalid)
    compound_mask.name = "compound_event"
    compound_mask.to_netcdf(path_compound_mask)
    print(f"  Saved {path_compound_mask}")

    # ------------------------------------------------------------------
    # 3. Per-pixel compound event detection
    # ------------------------------------------------------------------
    print("Finding compound events per pixel ...")
    common_pixels = pd.merge(
        fd_metrics.reset_index()[["lat", "lon"]].drop_duplicates(),
        hw_metrics.reset_index()[["lat", "lon"]].drop_duplicates(),
        on=["lat", "lon"],
    )
    lats = common_pixels["lat"].values
    lons = common_pixels["lon"].values

    tmax_np = tmax.values.astype(np.float32)  # (time, lat, lon)
    tmax_5d_np = rolling_mean_5d(tmax_np)     # (time, lat, lon) — 5-day rolling mean
    spei5_np = spei5.values                   # (time, lat, lon)
    fdmask_np = fd_mask.values               # (time, lat, lon)
    hwthresh_np = hw_threshold.values        # (lat, lon)
    fdthresh_np = fd_threshold.values        # (lat, lon)

    # 25th/75th percentiles of tmax_5d over the reference period (for cp_severity)
    ref_mask = (tmax.time >= np.datetime64(ref_begin)) & (tmax.time <= np.datetime64(ref_end))
    tmax_5d_ref = tmax_5d_np[ref_mask.values]
    tmax_5d_p25 = np.nanpercentile(tmax_5d_ref, 25, axis=0)  # (lat, lon)
    tmax_5d_p75 = np.nanpercentile(tmax_5d_ref, 75, axis=0)  # (lat, lon)

    lat_idx = {float(v): i for i, v in enumerate(tmax.lat.values)}
    lon_idx = {float(v): i for i, v in enumerate(tmax.lon.values)}

    fd_by_pixel = {k: v for k, v in fd_metrics.groupby(level=["lat", "lon"])}
    hw_by_pixel = {k: v for k, v in hw_metrics.groupby(level=["lat", "lon"])}

    with joblib_progress("Detecting compound events ...", total=len(lats)):
        results = Parallel(n_jobs=-1, prefer="threads", batch_size=64)(
            delayed(find_compound_events_pixel)(
                lats[i], lons[i],
                tmax_np[:, lat_idx[lats[i]], lon_idx[lons[i]]],
                tmax_5d_np[:, lat_idx[lats[i]], lon_idx[lons[i]]],
                spei5_np[:, lat_idx[lats[i]], lon_idx[lons[i]]],
                fdmask_np[:, lat_idx[lats[i]], lon_idx[lons[i]]],
                float(hwthresh_np[lat_idx[lats[i]], lon_idx[lons[i]]]),
                float(fdthresh_np[lat_idx[lats[i]], lon_idx[lons[i]]]),
                float(tmax_5d_p25[lat_idx[lats[i]], lon_idx[lons[i]]]),
                float(tmax_5d_p75[lat_idx[lats[i]], lon_idx[lons[i]]]),
                fd_by_pixel[(lats[i], lons[i])],
                hw_by_pixel[(lats[i], lons[i])],
                time,
            )
            for i in range(len(lats))
        )

    records = [r for pixel_records in results for r in pixel_records]
    df = pd.DataFrame(records)
    if not df.empty:
        df = df.set_index(["lat", "lon", "start_date", "end_date"]).sort_index()
    df.to_pickle(path_events_metrics)
    print(f"  Saved {len(df):,} compound events to {path_events_metrics}")

    # ------------------------------------------------------------------
    # 4. Hazard Ratio and Compound Ratio
    # ------------------------------------------------------------------
    print("Computing hazard ratio and compound ratio ...")
    n_time = len(fd_mask.time)

    p_fd = (fd_mask == 1).sum(dim="time") / n_time
    p_hw = (hw_mask == 1).sum(dim="time") / n_time
    p_ce = (compound_mask == 1).sum(dim="time") / n_time

    denom = p_fd * p_hw
    hr = xr.where(denom > 0, p_ce / denom, np.nan)
    hr.name = "hazard_ratio"
    hr.to_netcdf(path_hr)

    n_fd = (fd_mask == 1).sum(dim="time")
    n_hw = (hw_mask == 1).sum(dim="time")
    n_ce = (compound_mask == 1).sum(dim="time")
    n_union = n_fd + n_hw - n_ce
    cr = xr.where(n_union > 0, n_ce / n_union, np.nan)
    cr.name = "compound_ratio"
    cr.to_netcdf(path_cr)

    print(f"  HR — mean: {float(hr.mean()):.2f}, max: {float(hr.max()):.2f}")
    print(f"  CR — mean: {float(cr.mean()):.4f}, max: {float(cr.max()):.4f}")
    print("Done.")


if __name__ == "__main__":
    main()
