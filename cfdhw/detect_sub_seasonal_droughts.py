"""
Detect sub-seasonal droughts from SPEI-5d using a threshold-based run theory approach
(Zhang et al., 2023; doi:10.1016/j.jhydrol.2023.129105).

Criteria
--------
(a) Threshold    : SPEI-5d < -0.84 (~20th percentile), consistent with flash drought threshold.
(b) Min duration : 10 days — reduced from 15d to capture short sub-seasonal events;
                   consistent with the effective below-threshold duration of flash droughts
                   (FD 15d minimum includes ~5d onset above threshold).
(c) Max duration : 90 days (sub-seasonal scale; longer events are filtered as climatological
                   dry conditions, particularly relevant for arid coastal / altiplano regions
                   of Peru).
(d) Gap tolerance: up to 3 consecutive days above threshold allowed within an event
                   (sub-pentad noise; consistent with flash drought detection).

Usage:

datalad run \\
    -m "detect sub-seasonal droughts" \\
    -i derivatives/flash_droughts/spei5.nc \\
    -o derivatives/sub_seasonal_droughts/sub_seasonal_drought_mask.nc \\
    -o derivatives/sub_seasonal_droughts/events_metrics.pkl \\
    "python code/cfdhw/detect_sub_seasonal_droughts.py {inputs} {outputs}"
"""

import argparse
import os

import numpy as np
import pandas as pd
import xarray as xr
from joblib import Parallel, delayed
from joblib_progress import joblib_progress

THRESHOLD     = -0.84   # SPEI-5d ~ 20th percentile
MIN_DURATION  = 10      # days — reduced from 15d to capture short sub-seasonal events
MAX_DURATION  = 90      # days — filters climatological aridity
GAP_TOLERANCE = 3       # consecutive days above threshold allowed within an event

INDEX_COLS = ["lat", "lon", "start_date", "peak_date", "end_date"]


def sub_seasonal_droughts_1d(
    spei: np.ndarray,
    threshold: float = THRESHOLD,
    min_duration: int = MIN_DURATION,
    max_duration: int = MAX_DURATION,
    gap_tolerance: int = GAP_TOLERANCE,
):
    """
    Detect sub-seasonal drought events for a single pixel.

    Criteria
    --------
    (a) SPEI < threshold to enter drought; SPEI >= threshold (after gap_tolerance) to exit.
    (b) Duration >= min_duration days.
    (c) Duration <= max_duration days.
    (d) Up to gap_tolerance consecutive days above threshold allowed within an event.

    Parameters
    ----------
    spei : np.ndarray
        1-D SPEI-5d values for one pixel.

    Returns
    -------
    events : dict
        Keys: start_idxs, end_idxs, peak_idxs, duration.
        Empty dict if no events found.
    mask : np.ndarray
        Binary mask (1.0 = sub-seasonal drought day, 0.0 = not).
    """
    n = len(spei)
    mask = np.zeros(n, dtype=float)

    if np.all(np.isnan(spei)):
        return {}, mask

    below = spei < threshold

    # Find crossing points: transitions from >= threshold to < threshold
    crossings = [i for i in range(1, n) if below[i] and not below[i - 1]]
    # Include series start if already below threshold
    if not np.isnan(spei[0]) and below[0]:
        crossings.insert(0, 0)

    start_idxs, end_idxs, peak_idxs, durations = [], [], [], []
    consumed_up_to = -1

    for cross_idx in crossings:
        if cross_idx <= consumed_up_to:
            continue

        start_idx = cross_idx

        # Find end: last day below threshold, allowing up to gap_tolerance days above
        end_idx = cross_idx
        gap = 0
        for k in range(cross_idx + 1, n):
            if below[k]:
                end_idx = k
                gap = 0
            else:
                gap += 1
                if gap > gap_tolerance:
                    break

        consumed_up_to = end_idx
        duration = end_idx - start_idx + 1

        # Criteria (b) and (c)
        if duration < min_duration or duration > max_duration:
            continue

        # Find peak (minimum SPEI within event)
        event_spei = spei[start_idx:end_idx + 1]
        peak_rel = np.nanargmin(event_spei)
        peak_idx = start_idx + peak_rel

        start_idxs.append(start_idx)
        end_idxs.append(end_idx)
        peak_idxs.append(peak_idx)
        durations.append(duration)
        mask[start_idx:end_idx + 1] = 1.0

    events = {}
    if start_idxs:
        events['start_idxs'] = start_idxs
        events['end_idxs'] = end_idxs
        events['peak_idxs'] = peak_idxs
        events['duration'] = durations

    return events, mask


def main():
    parser = argparse.ArgumentParser(
        description="Detect sub-seasonal droughts from SPEI-5d."
    )
    parser.add_argument('inputs', nargs=1, help='-i spei5.nc')
    parser.add_argument('outputs', nargs=2,
                        help='-o mask.nc -o events_metrics.pkl')
    args = parser.parse_args()

    path_spei   = args.inputs[0]
    path_mask   = args.outputs[0]
    path_events = args.outputs[1]

    # ------------------------------------------------------------------
    # 1. Load SPEI
    # ------------------------------------------------------------------
    print(f"Loading SPEI from {path_spei} ...")
    spei = xr.open_dataarray(path_spei)
    lats      = spei.lat.values
    lons      = spei.lon.values
    time_vals = spei.time.values
    n_lat, n_lon = len(lats), len(lons)

    if spei.dims != ("lat", "lon", "time"):
        spei = spei.transpose("lat", "lon", "time")
    spei_np = spei.values  # (lat, lon, time)
    n_time  = spei_np.shape[2]

    # ------------------------------------------------------------------
    # 2. Detect events per pixel
    # ------------------------------------------------------------------
    print("Detecting sub-seasonal drought events per pixel ...")
    print(f"  threshold={THRESHOLD}, min_duration={MIN_DURATION}d, "
          f"max_duration={MAX_DURATION}d, gap_tolerance={GAP_TOLERANCE}d")

    with joblib_progress("Detecting sub-seasonal droughts...", total=n_lat * n_lon):
        results = Parallel(n_jobs=-1)(
            delayed(sub_seasonal_droughts_1d)(spei_np[ilat, ilon, :])
            for ilat in range(n_lat)
            for ilon in range(n_lon)
        )

    # ------------------------------------------------------------------
    # 3. Build and save boolean mask
    # ------------------------------------------------------------------
    print("Building sub-seasonal drought mask ...")
    events_list = [r[0] for r in results]
    mask_list   = [r[1] for r in results]

    mask_3d = np.array(mask_list).reshape(n_lat, n_lon, n_time)
    invalid = np.all(np.isnan(spei_np), axis=2)
    mask_3d[invalid] = np.nan

    sd_mask = xr.DataArray(
        mask_3d,
        coords=[spei.lat, spei.lon, spei.time],
        dims=['lat', 'lon', 'time'],
        name='sub_seasonal_drought',
    ).transpose('time', 'lat', 'lon')

    print(f"Saving mask to {path_mask} ...")
    os.makedirs(os.path.dirname(path_mask), exist_ok=True)
    sd_mask.to_netcdf(path_mask)

    # ------------------------------------------------------------------
    # 4. Build events DataFrame with metrics
    # ------------------------------------------------------------------
    print("Building events with metrics ...")

    coordinates = [(ilat, ilon) for ilat in range(n_lat) for ilon in range(n_lon)]
    records = []

    for (ilat, ilon), events in zip(coordinates, events_list):
        if not events:
            continue
        lat = float(lats[ilat])
        lon = float(lons[ilon])

        for j in range(len(events['start_idxs'])):
            si = events['start_idxs'][j]
            ei = events['end_idxs'][j]
            pi = events['peak_idxs'][j]

            spei_ev = spei_np[ilat, ilon, si:ei + 1]

            records.append({
                'lat':        lat,
                'lon':        lon,
                'start_date': pd.Timestamp(time_vals[si]),
                'peak_date':  pd.Timestamp(time_vals[pi]),
                'end_date':   pd.Timestamp(time_vals[ei]),
                'duration':   ei - si + 1,
                'intensity':  float(np.nanmean(spei_ev)),
                'amplitude':  float(abs(np.nanmin(spei_ev) - THRESHOLD)),
                'severity':   float(np.nansum(spei_ev - THRESHOLD)),
            })

    df = pd.DataFrame(records)
    df = df.set_index(INDEX_COLS).sort_index()

    print(f"Saving events_metrics.pkl ({len(df)} events) ...")
    df.to_pickle(path_events)

    print(f"Done. Found {len(df)} sub-seasonal drought events.")


if __name__ == "__main__":
    main()
