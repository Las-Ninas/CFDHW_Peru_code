"""
Detect flash droughts from pentad-SPEI percentile-based criteria
(Fu & Wang, 2022; doi:10.1029/2022JD037152).

Usage:

datalad run \
          -m "detect flash droughts" \
          -i derivatives/flash_droughts/spei5.nc \
          -o derivatives/flash_droughts/flash_drought_mask.nc \
          -o derivatives/flash_droughts/events_dataframe.pkl \
          "python code/detect_flash_drought.py {inputs} {outputs}"

"""

import argparse
import os

import numpy as np
import pandas as pd
from scipy.stats import norm
import spei as si
import xarray as xr
from joblib import Parallel, delayed
from joblib_progress import joblib_progress


def flash_droughts_1d(pctl):
    """
    Detect flash drought events for a single pixel following
    Fu & Wang (2022, doi:10.1029/2022JD037152).

    Criteria
    --------
    (a) Pentad-SPEI percentile drops from >=40th to <=20th.
    (b) From start to peak, no more than one 5-day window with
        decline rate < 5 pctl pts.
    (c) Mean pentad-SPEI percentile of the event <= 30th.
    (d) Event ends at the pentad *before* recovery to >=20th;
        minimum duration of 3 pentads (15 days).

    Parameters
    ----------
    pctl : numpy.ndarray
        1-D SPEI percentile values for one pixel.

    Returns
    -------
    events : dict
        Keys: start_dates, end_dates, duration, min_percentile,
        peak_dates. Empty dict if no events found.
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
                if gap > 4:
                    break

        # 4. find peak (minimum SPEI percentile) within event
        event_pctl = pctl[start_idx:end_idx + 1]
        peak_rel = np.nanargmin(event_pctl)
        peak_idx = start_idx + peak_rel

        # criterion (b): from start to peak, sample every 5 days
        # and check that the decline rate per pentad is >= 5 pctl pts.
        # If the last window is shorter than 5 days, scale the
        # threshold proportionally (e.g. 3 days → 3 pctl pts).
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
        duration = end_idx - start_idx + 1
        if duration < 15:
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
                        help='-i spei_5_updated.nc')
    parser.add_argument('outputs', nargs=2,
                        help=' -o flash_drought_mask.nc -o events_dataframe.pkl')
    args = parser.parse_args()

    # inputs
    path_spei = args.inputs[0]

    # outputs
    path_fd_mask = args.outputs[0]
    path_events_dataframe = args.outputs[1]

    # 1. COMPUTE OR LOAD SPEI-5
    print(f"Loading existing SPEI from {path_spei} ...")
    spei = xr.open_dataarray(path_spei)

    # 2. DETECT FLASH DROUGHT EVENTS
    print("Detecting flash drought events per pixel ...")
    lats = spei.lat.values
    lons = spei.lon.values

    # 3. MAP SPEI-5 VALUES TO PERCENTILE
    # spei has dims (lat, lon, time)
    spei_percentiles = norm.cdf(spei.values) * 100
    n_time = spei_percentiles.shape[2]

    with joblib_progress("Detecting flash droughts...",
                         total=len(lats) * len(lons)):
        results = Parallel(n_jobs=-1)(
            delayed(flash_droughts_1d)(spei_percentiles[ilat, ilon, :])
            for ilat in range(len(lats)) for ilon in range(len(lons))
        )

    # 4. BUILD BOOLEAN MASK
    print("Building flash drought mask ...")
    events_list = [r[0] for r in results]
    mask_list = [r[1] for r in results]

    time_vals = spei.time.values
    mask_3d = np.array(mask_list).reshape(len(lats), len(lons), n_time)
    # Set invalid (all-NaN SPEI) pixels to NaN instead of 0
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

    # 5. BUILD EVENTS DATAFRAME
    print("Building events dataframe ...")
    coordinates = [(lat, lon) for lat in lats for lon in lons]
    fd_events = {
        coordinates[i]: events_list[i]
        for i in range(len(coordinates))
        if events_list[i]
    }

    records = []
    for (lat, lon), events in fd_events.items():
        for j in range(len(events['start_idxs'])):
            records.append({
                'lat': float(lat),
                'lon': float(lon),
                'start_date': pd.Timestamp(time_vals[events['start_idxs'][j]]),
                'peak_date': pd.Timestamp(time_vals[events['peak_idxs'][j]]),
                'end_date': pd.Timestamp(time_vals[events['end_idxs'][j]]),
            })

    df_events = pd.DataFrame(records)

    print(f"Saving events dataframe to {path_events_dataframe} ...")
    df_events.to_pickle(path_events_dataframe)

    print(f"Done. Found {len(df_events)} flash drought events "
          f"across {len(fd_events)} pixels.")


if __name__ == "__main__":
    main()
