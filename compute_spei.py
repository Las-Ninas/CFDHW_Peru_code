import argparse
import warnings
import numpy as np
import pandas as pd
import scipy.stats as sps
from scipy.stats import kstest

warnings.filterwarnings("ignore", message="invalid value encountered in log",
                        category=RuntimeWarning, module=r"scipy\.stats")
import xarray as xr
import spei as si
from dask.distributed import Client, progress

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


_TIME_INDEX_CACHE = {}

def compute_spei_pixel(
    data: np.ndarray,
    time_start: str,        # e.g. "1981-01-01"
    n_periods: int,         # e.g. 12783
    timescale: int = 5,
    fit_window: int = 31,
) -> np.ndarray:
    """Reconstruct time index inside the worker — avoids serializing it."""
    n = len(data)

    # Build once per worker, reuse for all pixels in the chunk
    cache_key = (time_start, n_periods)
    if cache_key not in _TIME_INDEX_CACHE:
        _TIME_INDEX_CACHE[cache_key] = pd.date_range(start=time_start, periods=n_periods, freq="D")
    time_index = _TIME_INDEX_CACHE[cache_key]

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


def create_local_client() -> Client:
    """
    Local Dask client tuned for a 16 GB / 6-8 core laptop.
    - 4 workers × 2 threads = 8 parallel tasks
    - memory_limit per worker = 3 GB (total ~12 GB used)
    """
    client = Client(
        n_workers=4,
        threads_per_worker=2,
        memory_limit="3GB",
        local_directory="/tmp/dask-spei",  # faster than ~/tmp on most systems
    )
    print(client)
    print(f"Dask Dashboard: {client.dashboard_link}\n")
    return client


def compute_spei_dask_local(
    pe: xr.DataArray,
    timescale: int = 5,
    fit_window: int = 31,
) -> xr.DataArray:
    n_time = pe.sizes["time"]
    time_start = str(pe.time.values[0])[:10]  # "YYYY-MM-DD" string — tiny!

    # Larger chunks = fewer tasks = less scheduler overhead
    # 20×20 spatial chunks at full time depth
    pe_rechunked = pe.chunk({"time": -1, "lat": 20, "lon": 20})

    result = xr.apply_ufunc(
        compute_spei_pixel,
        pe_rechunked,
        input_core_dims=[["time"]],
        output_core_dims=[["time"]],
        vectorize=True,
        dask="parallelized",
        output_dtypes=[np.float32],
        dask_gufunc_kwargs={"output_sizes": {"time": n_time}},
        kwargs={
            "time_start": time_start,   # ← tiny string, not full DatetimeIndex
            "n_periods": n_time,        # ← single int
            "timescale": timescale,
            "fit_window": fit_window,
        },
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compute SPEI using pentad.")
    parser.add_argument('inputs', nargs=1)
    parser.add_argument('outputs', nargs=1)
    args = parser.parse_args()

    ds = xr.open_dataset(args.inputs[0], chunks={"time": -1, "lat": 20, "lon": 20})
    try:
        pe = ds.precip - ds.evapo
    except AttributeError:
        pe = ds.pcp -ds.eo
    pe = pe.where(pe.notnull())

    client = create_local_client()

    spei5 = compute_spei_dask_local(pe=pe, timescale=5, fit_window=31)

    print("Computing SPEI-5, this may take 30min–2hrs on a local laptop...")
    future = client.compute(spei5)
    progress(future)
    spei5_computed = future.result()

    client.close()

    print("\nDone!")
    print(spei5_computed)
    spei5_computed.name = "spei5"
    spei5_computed.transpose('time', 'lat', 'lon').to_netcdf(args.outputs[0])
