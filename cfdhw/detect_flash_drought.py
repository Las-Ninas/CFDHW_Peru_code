"""
Detect flash droughts from pentad-SPEI percentile-based criteria
(Fu & Wang, 2022; doi:10.1029/2022JD037152).

Outputs per-event metrics: duration, intensity, amplitude, severity.

Usage:

datalad run \
          -m "detect flash droughts" \
          -i derivatives/flash_droughts/spei5.nc \
          -o derivatives/flash_droughts/flash_drought_threshold.nc \
          -o derivatives/flash_droughts/flash_drought_mask.nc \
          -o derivatives/flash_droughts/events_metrics.pkl \
          "python code/cfdhw/detect_flash_drought.py {inputs} {outputs}"

"""

import argparse
import os

import numpy as np
import pandas as pd
from scipy.stats import norm
import xarray as xr
from joblib import Parallel, delayed
from joblib_progress import joblib_progress

MAX_DURATION  = 90  # days — filters climatological aridity in arid regions of Peru
GAP_TOLERANCE = 3   # consecutive days above 20th pctl allowed within an event
MIN_DAYS_BELOW20 = 5  # minimum days ≤20th pctl within the event (one pentad)

INDEX_COLS = ["lat", "lon", "start_date", "peak_date", "end_date"]


def flash_droughts_1d(pctl):
    """
    Detect flash drought events for a single pixel following
    Fu & Wang (2022, doi:10.1029/2022JD037152).

    Criteria
    --------
    (a) Pentad-SPEI percentile drops from >=40th to <=20th.
        The backward walk from a <=20 crossing to the >=40 onset must not
        pass through any other <=20 values; if it does, the crossing is
        disqualified (prevents a later crossing from inheriting an onset
        that belongs to an earlier, separate below-threshold phase).
    (b) From start to peak, no more than one 5-day window with
        decline rate < 5 pctl pts.
    (c) Mean pentad-SPEI percentile of the event <= 30th.
    (d) Event ends at the pentad *before* recovery to >=20th;
        minimum duration of 3 pentads (15 days).
        Gap tolerance of 3 consecutive days above 20th pctl allowed within
        the below-threshold phase (sub-pentad noise).
    (e) Maximum duration of 90 days — events longer than one season
        are filtered as climatological dry conditions, particularly
        relevant for arid coastal / altiplano regions of Peru.
    (f) At least 5 days (one pentad) with percentile ≤20th within the
        event. Prevents accepting events where the signal barely dips
        below threshold.

    Parameters
    ----------
    pctl : numpy.ndarray
        1-D SPEI percentile values for one pixel.

    Returns
    -------
    events : dict
        Keys: start_idxs, end_idxs, peak_idxs, duration, min_percentile.
        Empty dict if no events found.
    mask : numpy.ndarray
        Binary mask (1.0 = flash drought day, 0.0 = not).
    """
    n = len(pctl)
    mask = np.zeros(n, dtype=float)

    # all-NaN pixel
    if np.all(np.isnan(pctl)):
        return {}, mask

    start_idxs = []
    end_idxs = []
    durations = []
    min_percentiles = []
    peak_idxs = []

    # 1. find crossings: transitions from >20 to <=20
    below20 = pctl <= 20
    crossings = []
    for i in range(1, n):
        if below20[i] and not below20[i - 1]:
            crossings.append(i)

    consumed_up_to = -1  # track end of last accepted event to skip overlaps
    for cross_idx in crossings:
        if cross_idx <= consumed_up_to:
            continue

        # 2. walk backwards to find last value >= 40
        start_idx = None
        for k in range(cross_idx - 1, -1, -1):
            if pctl[k] >= 40:
                start_idx = k + 1  # day after the >= 40 value
                break
            if pctl[k] <= 20:
                break  # another below-threshold phase in between — disqualify
        if start_idx is None or start_idx <= consumed_up_to:
            continue

        # 3. find end_date: last consecutive day <= 20 from crossing.
        #    Allow gaps of up to 4 consecutive days above 20th pctl
        #    (sub-pentad noise that Fu & Wang's 5-day data would not resolve).
        end_idx = cross_idx
        gap = 0
        for k in range(cross_idx + 1, n):
            if pctl[k] <= 20:
                end_idx = k
                gap = 0
            else:
                gap += 1
                if gap > GAP_TOLERANCE:
                    break

        # 4. find peak (minimum SPEI percentile) within event
        event_pctl = pctl[start_idx:end_idx + 1]
        peak_rel = np.nanargmin(event_pctl)
        peak_idx = start_idx + peak_rel

        # criterion (b): from start to peak, sample every 5 days
        # and check that the decline rate per pentad is >= 5 pctl pts.
        # If the last window is shorter than 5 days, scale the
        # threshold proportionally (e.g. 3 days -> 3 pctl pts).
        # At most one window is allowed with insufficient decline.
        pentad_points = list(range(start_idx, peak_idx + 1, 5))
        if pentad_points[-1] != peak_idx:
            pentad_points.append(peak_idx)
        pentad_vals = pctl[pentad_points]
        pentad_changes = np.diff(pentad_vals)
        window_days = np.diff(pentad_points)
        # 5 pctl pts per 5 days = 1 pctl pt per day
        thresholds = window_days.astype(float)
        num_slow = np.sum(pentad_changes > -thresholds)
        if num_slow > 1:
            continue

        # criterion (d): duration >= 3 pentads (15 days with daily data)
        # criterion (e): duration <= 90 days (filters climatological aridity)
        duration = end_idx - start_idx + 1
        if duration < 15 or duration > MAX_DURATION:
            continue

        # criterion (f): at least one pentad (5 days) spent ≤20th pctl
        if np.sum(event_pctl <= 20) < MIN_DAYS_BELOW20:
            continue

        # criterion (c): mean percentile <= 30
        if np.nanmean(event_pctl) > 30:
            continue

        start_idxs.append(start_idx)
        end_idxs.append(end_idx)
        durations.append(duration)
        min_percentiles.append(event_pctl[peak_rel])
        peak_idxs.append(peak_idx)
        mask[start_idx:end_idx + 1] = 1.0
        consumed_up_to = end_idx

    events = {}
    if start_idxs:
        events['start_idxs'] = start_idxs
        events['end_idxs'] = end_idxs
        events['peak_idxs'] = peak_idxs
        events['duration'] = durations
        events['min_percentile'] = min_percentiles

    return events, mask


def main():
    parser = argparse.ArgumentParser(
        description="Detect flash droughts from SPEI-5."
    )
    parser.add_argument('inputs', nargs=1,
                        help='-i spei5.nc')
    parser.add_argument('outputs', nargs=3,
                        help='-o threshold.nc -o mask.nc -o events_metrics.pkl')
    args = parser.parse_args()

    path_spei = args.inputs[0]
    path_fd_threshold = args.outputs[0]
    path_fd_mask = args.outputs[1]
    path_events_metrics = args.outputs[2]

    # ------------------------------------------------------------------
    # 1. Load SPEI
    # ------------------------------------------------------------------
    print(f"Loading SPEI from {path_spei} ...")
    spei = xr.open_dataarray(path_spei)
    lats = spei.lat.values
    lons = spei.lon.values
    time_vals = spei.time.values
    n_lat, n_lon = len(lats), len(lons)

    # Ensure (lat, lon, time) for percentile computation (matching original)
    if spei.dims != ("lat", "lon", "time"):
        spei = spei.transpose("lat", "lon", "time")
    spei_np = spei.values  # (lat, lon, time)

    # ------------------------------------------------------------------
    # 2. Map SPEI to percentiles and detect events
    # ------------------------------------------------------------------
    print("Converting SPEI to percentiles ...")
    spei_percentiles = norm.cdf(spei_np) * 100
    n_time = spei_percentiles.shape[2]

    print("Detecting flash drought events per pixel ...")
    with joblib_progress("Detecting flash droughts...",
                         total=n_lat * n_lon):
        results = Parallel(n_jobs=-1)(
            delayed(flash_droughts_1d)(spei_percentiles[ilat, ilon, :])
            for ilat in range(n_lat) for ilon in range(n_lon)
        )

    # ------------------------------------------------------------------
    # 3. Build and save boolean mask
    # ------------------------------------------------------------------
    print("Building flash drought mask ...")
    events_list = [r[0] for r in results]
    mask_list = [r[1] for r in results]

    mask_3d = np.array(mask_list).reshape(n_lat, n_lon, n_time)
    invalid = np.all(np.isnan(spei_percentiles), axis=2)
    mask_3d[invalid] = np.nan
    fd_mask = xr.DataArray(
        mask_3d,
        coords=[spei.lat, spei.lon, spei.time],
        dims=['lat', 'lon', 'time'],
        name='flash_drought'
    ).transpose('time', 'lat', 'lon')

    print(f"Saving flash drought mask to {path_fd_mask} ...")
    os.makedirs(os.path.dirname(path_fd_mask), exist_ok=True)
    fd_mask.to_netcdf(path_fd_mask)

    # ------------------------------------------------------------------
    # 4. Build events DataFrame with metrics
    # ------------------------------------------------------------------
    print("Building events with metrics ...")

    # Thresholds: 20th and 40th percentile of SPEI per pixel
    th20 = np.nanquantile(spei_np, 0.20, axis=2)  # (lat, lon)
    th40 = np.nanquantile(spei_np, 0.40, axis=2)  # (lat, lon)

    print(f"Saving threshold to {path_fd_threshold} ...")
    th_ds = xr.Dataset(
        {
            "spei5_p20": (["lat", "lon"], th20.astype(np.float32)),
            "spei5_p40": (["lat", "lon"], th40.astype(np.float32)),
        },
        coords={"lat": lats, "lon": lons},
    )
    th_ds.to_netcdf(path_fd_threshold)

    coordinates = [(ilat, ilon) for ilat in range(n_lat) for ilon in range(n_lon)]

    records = []
    for (ilat, ilon), events in zip(coordinates, events_list):
        if not events:
            continue
        lat, lon = float(lats[ilat]), float(lons[ilon])
        th40_px = float(th40[ilat, ilon])

        for j in range(len(events['start_idxs'])):
            si = events['start_idxs'][j]
            ei = events['end_idxs'][j]
            pi = events['peak_idxs'][j]

            spei_ev = spei_np[ilat, ilon, si : ei + 1]

            records.append({
                'lat': lat,
                'lon': lon,
                'start_date': pd.Timestamp(time_vals[si]),
                'peak_date': pd.Timestamp(time_vals[pi]),
                'end_date': pd.Timestamp(time_vals[ei]),
                'duration': ei - si + 1,
                'intensity': float(np.nanmean(spei_ev - th40_px)),
                'amplitude': float(np.nanmin(spei_ev) - th40_px),
                'severity': float(np.nansum(spei_ev - th40_px)),
            })

    df = pd.DataFrame(records)
    df = df.set_index(INDEX_COLS).sort_index()

    print(f"Saving events_metrics.pkl ({len(df)} events) ...")
    df.to_pickle(path_events_metrics)

    print(f"Done. Found {len(df)} flash drought events.")


if __name__ == "__main__":
    main()
