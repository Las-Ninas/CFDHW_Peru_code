"""
Compute SPEI-5 from precipitation and evapotranspiration.

Selects the best-fitting distribution per pixel from 5 candidates
(fisk, gamma, lognorm, pearson3, norm) via KS test, then computes
SPEI using the spei library with daily fitting and a 31-day window.

Usage:

datalad run \
    -m "compute SPEI-5" \
    -i derivatives/precip-tmax-tmin-evapo_Peru-masked_1981-2015.nc \
    -o derivatives/flash_droughts/spei5.nc \
    "python code/cfdhw/compute_spei.py {inputs} {outputs}"
"""

import argparse
import warnings

import numpy as np
import pandas as pd
import scipy.stats as sps
from scipy.stats import kstest

def _suppress_scipy_log_warnings():
    warnings.filterwarnings("ignore", message="invalid value encountered in log",
                            category=RuntimeWarning, module=r"scipy\.stats")

_suppress_scipy_log_warnings()  # main process
import xarray as xr
import spei as si
from joblib import Parallel, delayed
from joblib_progress import joblib_progress

CANDIDATE_DISTS = [
    sps.fisk,
    sps.gamma,
    sps.lognorm,
    sps.pearson3,
    sps.norm,
]


def best_dist_for_pixel(
    series_accum: pd.Series,
    timescale: int = 5,
) -> sps.rv_continuous:
    series_clean = series_accum.dropna()
    if len(series_clean) < 365:
        return sps.fisk
    best_dist = sps.fisk
    best_pvalue = -1
    for dist in CANDIDATE_DISTS:
        try:
            pvalues = []
            for day_of_year in range(1, 366, timescale):
                mask = (
                    (series_clean.index.dayofyear >= day_of_year - 15) &
                    (series_clean.index.dayofyear <= day_of_year + 15)
                )
                group = series_clean[mask]
                if len(group) < 10:
                    continue
                params = dist.fit(group)
                _, p_value = kstest(group, dist.name, args=params)
                pvalues.append(p_value)
            if not pvalues:
                continue
            mean_pvalue = np.mean(pvalues)
            if mean_pvalue > best_pvalue:
                best_pvalue = mean_pvalue
                best_dist = dist
        except Exception:
            continue
    return best_dist


def compute_spei_pixel(
    data: np.ndarray,
    time_index: pd.DatetimeIndex,
    timescale: int = 5,
    fit_window: int = 31,
) -> np.ndarray:
    """Compute SPEI for a single pixel."""
    _suppress_scipy_log_warnings()  # in worker process
    n = len(data)

    series = pd.Series(data.astype(float), index=time_index)

    if series.isna().all():
        return np.full(n, np.nan, dtype=np.float32)

    series_accum = series.rolling(window=timescale, min_periods=timescale).sum()
    best_dist = best_dist_for_pixel(series_accum, timescale=timescale)

    try:
        result = si.spei(
            series=series,
            dist=best_dist,
            timescale=timescale,
            fit_freq="D",
            fit_window=fit_window,
        )
        out = result.values.astype(np.float32)

        if out.shape[0] == n:
            return out

        # NaN-pad to enforce output length == n
        padded = np.full(n, np.nan, dtype=np.float32)
        if out.shape[0] > n:
            padded[:] = out[:n]
        else:
            padded[n - out.shape[0]:] = out
        return padded

    except Exception:
        return np.full(n, np.nan, dtype=np.float32)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compute SPEI using pentad.")
    parser.add_argument('inputs', nargs=1)
    parser.add_argument('outputs', nargs=1)
    args = parser.parse_args()

    ds = xr.open_dataset(args.inputs[0])
    pe = ds.precip - ds.evapo

    # Load into memory as numpy — no dask needed
    pe_np = pe.values  # (time, lat, lon)
    time_index = pd.DatetimeIndex(ds.time.values)
    lats = ds.lat.values
    lons = ds.lon.values
    n_time, n_lat, n_lon = pe_np.shape
    n_pixels = n_lat * n_lon

    print(f"Shape: {n_time} days x {n_lat} lat x {n_lon} lon ({n_pixels} pixels)")
    print("Computing SPEI-5 per pixel ...")

    with joblib_progress("SPEI-5", total=n_pixels):
        results = Parallel(n_jobs=-1)(
            delayed(compute_spei_pixel)(
                pe_np[:, ilat, ilon], time_index,
                timescale=5, fit_window=31,
            )
            for ilat in range(n_lat)
            for ilon in range(n_lon)
        )

    # Reshape to 3D and build DataArray
    spei_3d = np.array(results, dtype=np.float32).reshape(n_lat, n_lon, n_time)

    n_failed = np.sum(np.all(np.isnan(spei_3d), axis=2) & ~np.all(np.isnan(pe_np.transpose(1, 2, 0)), axis=2))
    if n_failed > 0:
        print(f"Warning: {n_failed} non-empty pixels returned all-NaN (fitting failed)")

    spei_da = xr.DataArray(
        spei_3d,
        coords=[lats, lons, ds.time.values],
        dims=["lat", "lon", "time"],
        name="spei5",
    ).transpose("time", "lat", "lon")

    print(f"Saving to {args.outputs[0]} ...")
    spei_da.to_netcdf(args.outputs[0])
    print("Done!")
