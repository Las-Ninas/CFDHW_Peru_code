"""
Detect flash droughts from SPEI-5 percentile-based criteria
(Ford & Labosier, 2017). Computes SPEI-5 from precip minus evapo,
then identifies events per pixel. Skips SPEI recomputation if
spei_5.nc already exists (override with --recompute-spei).

Usage:

datalad run \
    -m "detect flash droughts" \
    -i derivatives/precip-tmax-tmin-evapo_Peru-masked_1981-2015.nc \
    -o derivatives/flash_droughts/spei_5_updated.nc \
    -o derivatives/flash_droughts/flash_drought_mask.nc \
    -o derivatives/flash_droughts/events_dataframe.pkl \
    "python code/detect_flash_drought.py {inputs} {outputs}"
"""

import argparse
import os

import numpy as np
import pandas as pd
import scipy.stats as sps
import spei as si
import xarray as xr
from joblib import Parallel, delayed
from joblib_progress import joblib_progress


def xr_spei(pe_1d, time, timescale=5):
    """Compute SPEI for a single pixel time series."""
    pe_1d = np.asarray(pe_1d, dtype=np.float64)

    valid = np.isfinite(pe_1d)
    if valid.sum() < max(24, timescale * 3):
        return np.full(pe_1d.shape[0], np.nan, dtype=np.float64)

    s = pd.Series(pe_1d, index=pd.DatetimeIndex(time))

    # rolling accumulation pre-check
    acc = s.rolling(timescale).sum()
    acc_valid = acc.dropna()
    if acc_valid.size < 12:
        return np.full(pe_1d.shape[0], np.nan, dtype=np.float64)

    # variance check — avoid distribution-fit failures
    if np.nanstd(acc_valid.values) < 1e-6:
        return np.full(pe_1d.shape[0], np.nan, dtype=np.float64)

    # clip extremes to avoid SciPy overflow
    acc = acc.clip(-1e6, 1e6)

    try:
        out = si.spei(s, timescale=timescale)
        out = np.asarray(out, dtype=np.float64)

        # length guard
        if out.shape[0] != pe_1d.shape[0]:
            res = np.full(pe_1d.shape[0], np.nan, dtype=np.float64)
            res[-out.shape[0]:] = out
            return res

        return out

    except Exception:
        return np.full(pe_1d.shape[0], np.nan, dtype=np.float64)


def flash_droughts_1d(spei_da):
    """
    Detect flash drought events for a single pixel.

    Parameters
    ----------
    spei_da : xarray.DataArray
        1-D SPEI time series for one pixel.

    Returns
    -------
    events : dict
        Keys: start_dates, end_dates, duration, min_percentile, peak_dates.
        Empty dict if no events found.
    mask : numpy.ndarray
        Binary mask (1.0 = flash drought day, 0.0 = not).
    """
    n = spei_da.sizes["time"]
    mask = np.zeros(n, dtype=float)

    # all-NaN pixel
    if spei_da.isnull().all():
        return {}, mask

    spei_percentiles = spei_da.rank(dim="time", pct=True) * 100
    decline_rate = spei_percentiles.diff(dim="time")

    start_dates = []
    end_dates = []
    durations = []
    min_percentiles = []
    peak_dates = []

    in_event = False
    start_idx = None
    num_small_declines = 0

    time_vals = spei_percentiles.time.values

    for i in range(1, n):
        current_p = spei_percentiles.isel(time=i).item()
        prev_p = spei_percentiles.isel(time=i - 1).item()
        drate = decline_rate.isel(time=i - 1).item()

        # detect event start (criterion a)
        if not in_event:
            if prev_p >= 40 and current_p <= 20:
                in_event = True
                start_idx = i - 1
                num_small_declines = 0
            continue

        # track decline rates inside event (criterion b)
        if drate > -5:
            num_small_declines += 1

        if num_small_declines > 1:
            in_event = False
            continue

        # event termination (criterion d)
        if current_p >= 20:
            end_idx = i
            event_pctl = spei_percentiles.isel(time=slice(start_idx, end_idx + 1))

            # must last at least 3 time steps and mean <= 30th (criterion c)
            if event_pctl.sizes["time"] >= 3 and event_pctl.mean().item() <= 30:
                start_dates.append(time_vals[start_idx])
                end_dates.append(time_vals[end_idx])
                durations.append(event_pctl.sizes["time"])
                min_percentiles.append(event_pctl.min().item())

                # peak_date = time of minimum SPEI percentile during event
                peak_idx = int(event_pctl.argmin().values)
                peak_dates.append(event_pctl.time.values[peak_idx])

                mask[start_idx:end_idx + 1] = 1.0

            in_event = False

    events = {}
    if start_dates:
        events['start_dates'] = start_dates
        events['end_dates'] = end_dates
        events['duration'] = durations
        events['min_percentile'] = min_percentiles
        events['peak_dates'] = peak_dates

    return events, mask


def main():
    parser = argparse.ArgumentParser(
        description="Detect flash droughts from SPEI-5."
    )
    parser.add_argument('inputs', nargs=2,
                        help='-i precip-tmax-tmin-evapo_Peru-masked_1981-2015.nc -i spei_5_updated.nc')
    parser.add_argument('outputs', nargs=2,
                        help=' -o flash_drought_mask.nc -o events_dataframe.pkl')
    # parser.add_argument('--recompute-spei', action='store_true',
    #                     help='Force recomputation of SPEI even if spei_5.nc exists')
    args = parser.parse_args()

    # inputs
    path_data = args.inputs[0]

    # outputs
    path_spei = args.inputs[1]
    path_fd_mask = args.outputs[0]
    path_events_dataframe = args.outputs[1]

    # 1. COMPUTE OR LOAD SPEI-5
    # if os.path.exists(path_spei) and not args.recompute_spei:
    print(f"Loading existing SPEI from {path_spei} ...")
    spei = xr.open_dataarray(path_spei)
    # else:
    #     print("Loading dataset ...")
    #     ds = xr.open_dataset(path_data)
    #     pe = ds['precip'] - ds['evapo']
    #     pe = pe.where(pe.notnull())
    #
    #     print("Computing SPEI-5 (this may take a while) ...")
    #     pe_chunked = pe.chunk({"time": -1, "lat": 5, "lon": 5})
    #
    #     spei = xr.apply_ufunc(
    #         xr_spei,
    #         pe_chunked,
    #         pe_chunked["time"],
    #         input_core_dims=[["time"], ["time"]],
    #         output_core_dims=[["time"]],
    #         vectorize=True,
    #         dask="parallelized",
    #         output_dtypes=[np.float64],
    #     )
    #
    #     print(f"Saving SPEI to {path_spei} ...")
    #     os.makedirs(os.path.dirname(path_spei), exist_ok=True)
    #     spei = spei.compute()
    #     spei.name = "spei"
    #     spei.to_netcdf(path_spei)

    # 2. DETECT FLASH DROUGHT EVENTS
    print("Detecting flash drought events per pixel ...")
    lats = spei.lat.values
    lons = spei.lon.values

    with joblib_progress("Detecting flash droughts...",
                         total=len(lats) * len(lons)):
        results = Parallel(n_jobs=-1)(
            delayed(flash_droughts_1d)(spei.sel(lat=lat, lon=lon))
            for lat in lats for lon in lons
        )

    # 3. BUILD BOOLEAN MASK
    print("Building flash drought mask ...")
    events_list = [r[0] for r in results]
    mask_list = [r[1] for r in results]

    mask_3d = np.array(mask_list).reshape(len(lats), len(lons), len(spei.time))
    fd_mask = xr.DataArray(
        mask_3d,
        coords=[spei.lat, spei.lon, spei.time],
        dims=['lat', 'lon', 'time'],
        name='flash_drought'
    )

    print(f"Saving flash drought mask to {path_fd_mask} ...")
    os.makedirs(os.path.dirname(path_fd_mask), exist_ok=True)
    fd_mask.to_netcdf(path_fd_mask)

    # 4. BUILD EVENTS DATAFRAME
    print("Building events dataframe ...")
    coordinates = [(lat, lon) for lat in lats for lon in lons]
    fd_events = {
        coordinates[i]: events_list[i]
        for i in range(len(coordinates))
        if events_list[i]
    }

    records = []
    for (lat, lon), events in fd_events.items():
        for j in range(len(events['start_dates'])):
            records.append({
                'lat': float(lat),
                'lon': float(lon),
                'start_date': pd.Timestamp(events['start_dates'][j]),
                'peak_date': pd.Timestamp(events['peak_dates'][j]),
                'end_date': pd.Timestamp(events['end_dates'][j]),
            })

    df_events = pd.DataFrame(records)

    print(f"Saving events dataframe to {path_events_dataframe} ...")
    df_events.to_pickle(path_events_dataframe)

    print(f"Done. Found {len(df_events)} flash drought events "
          f"across {len(fd_events)} pixels.")


if __name__ == "__main__":
    main()
