import argparse
import numpy as np
import pandas as pd
import scipy.stats as sps
from scipy.stats import kstest
import xarray as xr
import spei as si
from dask.distributed import Client
from dask.diagnostics import ProgressBar

# Candidate distributions
CANDIDATE_DISTS = [
    sps.fisk,       # Log-logistic (standard for SPEI)
    sps.gamma,      # Gamma
    sps.lognorm,    # Log-normal
    sps.pearson3,   # Pearson III
    sps.norm,       # Normal
]

# Real time index from the pe DataArray
TIME_INDEX = pd.date_range(start="1981-01-01", periods=12783, freq="D")


def best_dist_for_pixel(
    series_accum: pd.Series,
    timescale: int = 5,
) -> sps.rv_continuous:
    """
    Selects the best-fitting distribution for a single pixel time series
    based on mean KS p-value across day-of-year groups.

    Parameters
    ----------
    series_accum : pd.Series
        1D accumulated (rolling sum) daily P - ETP series for one pixel.
    timescale : int
        Accumulation window in days, used as step for day-of-year grouping.

    Returns
    -------
    best_dist : scipy.stats.rv_continuous
        Best-fitting distribution for this pixel.
    """
    series_clean = series_accum.dropna()

    # Not enough data to fit → fallback to default
    if len(series_clean) < 365:
        return sps.fisk

    best_dist = sps.fisk
    best_pvalue = -1

    for dist in CANDIDATE_DISTS:
        try:
            pvalues = []

            # Evaluate fit per day-of-year group using ±15 day window
            # This respects seasonality across all years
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
    """
    Computes SPEI for a single pixel time series using the best-fitting
    distribution selected via KS test per day-of-year group.

    Parameters
    ----------
    data : np.ndarray
        1D array of daily P - ETP values for one pixel.
    time_index : pd.DatetimeIndex
        Real datetime index corresponding to the data.
    timescale : int
        Accumulation window in days (e.g. 5 for SPEI-5).
    fit_window : int
        Window size for day-of-year fitting in the spei library.

    Returns
    -------
    np.ndarray
        1D array of SPEI values, same length as input.
    """
    series = pd.Series(data.astype(float), index=time_index)

    # Skip pixels that are entirely NaN (e.g. ocean or masked areas)
    if series.isna().all():
        return np.full(len(data), np.nan, dtype=np.float32)

    # Accumulate series for distribution selection
    series_accum = series.rolling(window=timescale, min_periods=timescale).sum()

    # Select best distribution for this pixel
    best_dist = best_dist_for_pixel(series_accum, timescale=timescale)

    try:
        # Compute SPEI using the original spei library with real time index
        result = si.spei(
            series=series,
            dist=best_dist,
            timescale=timescale,
            fit_freq="D",
            fit_window=fit_window,
        )
        return result.values.astype(np.float32)

    except Exception:
        return np.full(len(data), np.nan, dtype=np.float32)


def create_local_client() -> Client:
    """
    Creates a local Dask client optimized for a laptop with
    16 GB RAM and 6-8 cores.
    """
    client = Client(
        n_workers=4,
        threads_per_worker=2,
        memory_limit="3GB",
        local_directory="~/tmp",
    )
    print(client)
    print(f"\nDask Dashboard: {client.dashboard_link}")
    return client


def compute_spei_dask_local(
    pe: xr.DataArray,
    timescale: int = 5,
    fit_window: int = 31,
) -> xr.DataArray:
    """
    Computes SPEI-5 over a 3D DataArray (time, lat, lon) on a local
    laptop using Dask. Applies pixel-wise fitting with best distribution
    selection based on KS test per day-of-year group.

    Parameters
    ----------
    pe : xr.DataArray
        DataArray of shape (time, lat, lon) with daily P - ETP values.
        Must have a 'time' dimension with real datetime coordinates.
    timescale : int
        Accumulation window in days.
    fit_window : int
        Window for day-of-year fitting in the spei library.

    Returns
    -------
    xr.DataArray
        SPEI DataArray with same shape as input.
    """
    # Extract real time index from DataArray
    time_index = pd.DatetimeIndex(pe.time.values)

    # Rechunk: full time series per pixel, small spatial chunks (~5MB per chunk)
    pe_rechunked = pe.chunk({"time": -1, "lat": 10, "lon": 10})

    result = xr.apply_ufunc(
        compute_spei_pixel,
        pe_rechunked,
        input_core_dims=[["time"]],
        output_core_dims=[["time"]],
        vectorize=True,
        dask="parallelized",
        output_dtypes=[np.float32],
        kwargs={
            "time_index": time_index,   # real dates from DataArray
            "timescale": timescale,
            "fit_window": fit_window,
        },
    )

    return result


# --- Main execution ---
if __name__ == "__main__":

    # Step 0 -- parse inputs and outputs
    parser = argparse.ArgumentParser(description="Compute SPEI using pentad.")
    parser.add_argument('inputs', nargs=1, help="precip-tmax-tmin-evapo_Peru-masked_1981-2015.nc")
    parser.add_argument('outputs', nargs=1, help="spei_5.nc")
    args = parser.parse_args()

    # Load datset and compute the difference between precip and evapo
    ds = xr.open_dataset(args.inputs[0])
    pe = ds.precip - ds.evapo
    pe = pe.where(pe.notnull())

    # Step 1 — Start local Dask client
    client = create_local_client()

    # Step 2 — Build SPEI-5 computation graph (lazy)
    spei5 = compute_spei_dask_local(
        pe=pe,
        timescale=5,
        fit_window=31,
    )

    # Step 3 — Trigger computation with progress bar
    print("\nComputing SPEI-5, this may take 30min - 2hrs on a local laptop...")
    with ProgressBar():
        spei5_computed = spei5.compute()

    # Step 4 — Close client
    client.close()
    print("\nDone!")
    print(spei5_computed)

    # Step 5 - Save to netCDF
    spei5_computed.to_netcdf(args.outputs[0])