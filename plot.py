"""Plotting utilities for visual verification of pipeline outputs."""

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
import xarray as xr


def plot_regridding_comparison(
    original: dict[str, xr.DataArray],
    regridded: dict[str, xr.DataArray],
    time: str = "1981-01-01",
    savefig: str | None = None,
):
    """Plot original vs regridded fields side by side.

    Usage::

        import xarray as xr
        from plot import plot_regridding_comparison

        precip = xr.open_dataset("derivatives/regridded/precip_1981-2015.nc")
        tmax_orig = xr.open_dataset("sourcedata/Temperature/tmax_daily_1981_2020_010.nc")
        tmax_regr = xr.open_dataset("derivatives/regridded/tmax_1981-2015.nc")

        plot_regridding_comparison(
            original={"tmax": tmax_orig.tmax, "precip": precip.pcp},
            regridded={"tmax": tmax_regr.tmax, "precip": precip.pcp},
            time="1981-01-01",
            savefig="results/regridding.png",
        )

    Parameters
    ----------
    original : dict
        Mapping of variable name to original-grid DataArray.
    regridded : dict
        Mapping of variable name to regridded DataArray (same keys).
    time : str
        Time slice to plot.
    savefig : str, optional
        Path to save figure.
    """
    names = list(original.keys())
    n = len(names)
    fig, axes = plt.subplots(2, n, figsize=(4 * n, 7))
    if n == 1:
        axes = axes[:, None]

    for j, name in enumerate(names):
        orig_slice = original[name].sel(time=time)
        regr_slice = regridded[name].sel(time=time)
        vmin = float(orig_slice.min())
        vmax = float(orig_slice.max())

        orig_slice.plot(ax=axes[0, j])
        regr_slice.plot(ax=axes[1, j], vmin=vmin, vmax=vmax)
        axes[0, j].set_title(f"{name} (original)")
        axes[1, j].set_title(f"{name} (regridded)")

    for ax in axes.ravel():
        ax.set_aspect("equal")

    fig.suptitle("Before / after regridding", y=1.03)
    fig.tight_layout()
    if savefig:
        Path(savefig).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(savefig, bbox_inches="tight", dpi=300)
    return fig


def plot_pipeline_comparison(
    original: dict[str, xr.DataArray],
    regridded: dict[str, xr.DataArray],
    combined: xr.Dataset,
    combined_var_names: dict[str, str] | None = None,
    time: str = "1981-01-01",
    savefig: str | None = None,
):
    """Plot original, regridded, and final combined/clipped fields.

    Usage::

        import xarray as xr
        from plot import plot_pipeline_comparison

        tmax_orig = xr.open_dataset("sourcedata/Temperature/tmax_daily_1981_2020_010.nc")
        evapo_orig = xr.open_dataset("sourcedata/Evapotranspiration/eo_daily_1981.nc")
        tmax_regr = xr.open_dataset("derivatives/regridded/tmax_1981-2015.nc")
        evapo_regr = xr.open_dataset("derivatives/regridded/evapo_1981-2015.nc")
        combined = xr.open_dataset("derivatives/precip-tmax-tmin-evapo_Peru-masked_1981-2015.nc")

        plot_pipeline_comparison(
            original={"tmax": tmax_orig.tmax, "evapo": evapo_orig.eo},
            regridded={"tmax": tmax_regr.tmax, "evapo": evapo_regr.eo},
            combined=combined,
            combined_var_names={"tmax": "tmax", "evapo": "evapo"},
            time="1981-01-01",
            savefig="results/prepare_dataset.png",
        )

    Parameters
    ----------
    original : dict
        Mapping of variable name to original-grid DataArray.
    regridded : dict
        Mapping of variable name to regridded DataArray (same keys).
    combined : xr.Dataset
        The combined and clipped dataset.
    combined_var_names : dict, optional
        Mapping from *original* keys to variable names in *combined*.
        Defaults to identity (same name in combined as in original).
    time : str
        Time slice to plot.
    savefig : str, optional
        Path to save figure.
    """
    names = list(original.keys())
    n = len(names)
    if combined_var_names is None:
        combined_var_names = {k: k for k in names}

    fig, axes = plt.subplots(3, n, figsize=(4 * n, 8))
    if n == 1:
        axes = axes[:, None]

    for j, name in enumerate(names):
        orig_slice = original[name].sel(time=time)
        regr_slice = regridded[name].sel(time=time)
        comb_slice = combined[combined_var_names[name]].sel(time=time)
        vmin = float(orig_slice.min())
        vmax = float(orig_slice.max())

        orig_slice.plot(ax=axes[0, j])
        regr_slice.plot(ax=axes[1, j], vmin=vmin, vmax=vmax)
        comb_slice.plot(ax=axes[2, j], vmin=vmin, vmax=vmax)
        axes[0, j].set_title(f"{name} (original)")
        axes[1, j].set_title(f"{name} (regridded)")
        axes[2, j].set_title(f"{name} (clipped)")

    for ax in axes.ravel():
        ax.set_aspect("equal")

    fig.suptitle("Prepare datasets: regrid & clip", y=1.03)
    fig.tight_layout()
    if savefig:
        Path(savefig).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(savefig, bbox_inches="tight", dpi=300)
    return fig


def plot_most_extreme_event(
    start_date,
    cp_metrics: pd.DataFrame,
    hw_mask: xr.DataArray,
    fd_mask: xr.DataArray,
    cp_mask: xr.DataArray,
    peru_shp=None,
    savefig: str | None = None,
):
    """Plot spatial maps of masks and severity for a compound event on a given day.

    Parameters
    ----------
    start_date : pd.Timestamp or datetime-like
        Day to visualise (events overlapping this day are selected).
    cp_metrics : pd.DataFrame
        Compound event metrics with MultiIndex (lat, lon, start_date, end_date).
    hw_mask, fd_mask, cp_mask : xr.DataArray
        Boolean event masks with a ``time`` dimension.
    peru_shp : GeoDataFrame, optional
        Peru boundary shapefile for overlay.
    savefig : str, optional
        Path to save figure.
    """
    from constants import cmap_hw, cmap_fd, cmap_cp

    cp = cp_metrics.reset_index()
    event_mask = (cp.start_date < start_date) & (cp.end_date > start_date)
    candidate_event_metrics = cp[event_mask].set_index(["lat", "lon"])
    ds = xr.Dataset.from_dataframe(candidate_event_metrics).sortby(["lat", "lon"])

    # reindex onto the full grid to prevent pcolormesh extrapolation artifacts
    ds = ds.reindex(lat=hw_mask.lat, lon=hw_mask.lon)

    fig, axes = plt.subplots(2, 3, figsize=(12, 8))

    hw_mask.sel(time=start_date).plot(ax=axes[0, 0])
    fd_mask.sel(time=start_date).plot(ax=axes[0, 1])
    cp_mask.sel(time=start_date).plot(ax=axes[0, 2])
    axes[0, 0].set_title("Location experiencing a heatwave")
    axes[0, 1].set_title("Location experiencing a flash drought")
    axes[0, 2].set_title("Location experiencing a compound event")

    ds.hw_severity.plot(ax=axes[1, 0], cmap=cmap_hw, center=False)
    ds.fd_severity.plot(ax=axes[1, 1], cmap=cmap_fd)
    ds.cp_severity.plot(ax=axes[1, 2], cmap=cmap_cp)
    axes[1, 0].set_title("Heatwave severity of a compound event")
    axes[1, 1].set_title("Flash drought severity of a compound event")
    axes[1, 2].set_title("Compound event severity")

    for ax in axes.flatten():
        if peru_shp is not None:
            peru_shp.boundary.plot(ax=ax, color="black", linewidth=1)
        ax.axis("equal")

    plt.suptitle(f"Compound event around {pd.Timestamp(start_date).date()}", y=1)
    plt.tight_layout()
    if savefig:
        Path(savefig).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(savefig, bbox_inches="tight", dpi=300)
    plt.show()


def _shade_events(ax, time, mask, color, label, alpha=0.15):
    """Shade contiguous True/1 periods in *mask* on *ax*."""
    in_event = False
    labeled = False
    for i, val in enumerate(mask):
        if val == 1 and not in_event:
            start_i = i
            in_event = True
        elif val != 1 and in_event:
            ax.axvspan(
                time[start_i], time[i - 1],
                color=color, alpha=alpha,
                label=label if not labeled else None,
            )
            labeled = True
            in_event = False
    if in_event:
        ax.axvspan(
            time[start_i], time[-1],
            color=color, alpha=alpha,
            label=label if not labeled else None,
        )


def plot_compound_event_timeseries(
    lat: float,
    lon: float,
    start_date: str,
    end_date: str,
    pad_days: int = 15,
    savefig: str | None = None,
):
    """Plot tmax/tmin and SPEI-5d at a single pixel around a compound event.

    Parameters
    ----------
    lat, lon : float
        Pixel coordinates (must be on the 0.1° grid).
    start_date, end_date : str
        Compound event overlap window (e.g. "2007-02-04", "2007-02-09").
    pad_days : int
        Days of context to show before/after the event window.
    savefig : str, optional
        Path to save figure.
    """
    start = pd.Timestamp(start_date)
    end = pd.Timestamp(end_date)
    pad = pd.Timedelta(days=pad_days)
    t0, t1 = start - pad, end + pad

    # load data for this pixel and time window
    ds = xr.open_dataset(
        "../derivatives/precip-tmax-tmin-evapo_Peru-masked_1981-2015.nc"
    )
    pixel = ds.sel(lat=lat, lon=lon, method="nearest").sel(time=slice(t0, t1))
    tmax = pixel.tmax
    tmin = pixel.tmin

    spei = xr.open_dataset("../derivatives/flash_droughts/spei5.nc")
    spei_pixel = spei.spei5.sel(lat=lat, lon=lon, method="nearest").sel(
        time=slice(t0, t1)
    )

    hw_th = xr.open_dataset("../derivatives/heatwaves/heatwave_threshold.nc")
    tmax_th = float(hw_th.tmax.sel(lat=lat, lon=lon, method="nearest"))
    tmin_th = float(hw_th.tmin.sel(lat=lat, lon=lon, method="nearest"))

    fd_th = xr.open_dataset("../derivatives/flash_droughts/flash_drought_threshold.nc")
    spei_th_p20 = float(fd_th.spei5_p20.sel(lat=lat, lon=lon, method="nearest"))
    spei_th_p40 = float(fd_th.spei5_p40.sel(lat=lat, lon=lon, method="nearest"))

    hw_mask = xr.open_dataset("../derivatives/heatwaves/heatwave_mask.nc")
    hw_pixel = hw_mask.heatwave.sel(lat=lat, lon=lon, method="nearest").sel(
        time=slice(t0, t1)
    )
    fd_mask = xr.open_dataset("../derivatives/flash_droughts/flash_drought_mask.nc")
    fd_pixel = fd_mask.flash_drought.sel(lat=lat, lon=lon, method="nearest").sel(
        time=slice(t0, t1)
    )
    cp_mask = xr.open_dataarray("../derivatives/compound_events/compound_events_mask.nc")
    cp_pixel = cp_mask.sel(lat=lat, lon=lon, method="nearest").sel(
        time=slice(t0, t1)
    )

    time = pixel.time.values

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)

    # -- event shading: heatwave on temp panel, flash drought on SPEI panel --
    _shade_events(ax1, time, hw_pixel.values, color="#E74C3C", label="heatwave")
    _shade_events(ax2, time, fd_pixel.values, color="#8E44AD", label="flash drought")
    for ax in (ax1, ax2):
        _shade_events(ax, time, cp_pixel.values, color="#2ECC71", alpha=0.25, label="compound")

    # -- top panel: temperatures --
    tmax_5d = tmax.rolling(time=5, center=True).mean()
    tmin_5d = tmin.rolling(time=5, center=True).mean()
    ax1.plot(time, tmax.values, color="#E74C3C", alpha=0.3, lw=0.8)
    ax1.plot(time, tmin.values, color="#3498DB", alpha=0.3, lw=0.8)
    ax1.plot(time, tmax_5d.values, color="#E74C3C", label="tmax (5d)")
    ax1.plot(time, tmin_5d.values, color="#3498DB", label="tmin (5d)")
    ax1.axhline(tmax_th, color="#E74C3C", ls="--", lw=0.8, label=f"tmax 90th ({tmax_th:.1f}°C)")
    ax1.axhline(tmin_th, color="#3498DB", ls="--", lw=0.8, label=f"tmin 90th ({tmin_th:.1f}°C)")
    ax1.set_ylabel("Temperature (°C)")
    ax1.legend(loc="upper right", fontsize=8)

    # -- bottom panel: SPEI-5d --
    ax2.plot(time, spei_pixel.values, color="#2C3E50", label="SPEI-5d")
    ax2.axhline(spei_th_p40, color="#D4AC0D", ls="--", lw=0.8, label=f"40th pctl ({spei_th_p40:.2f})")
    ax2.axhline(spei_th_p20, color="#8E44AD", ls="--", lw=0.8, label=f"20th pctl ({spei_th_p20:.2f})")
    ax2.axhline(0, color="grey", ls="-", lw=0.5)
    ax2.set_ylabel("SPEI-5d")
    ax2.set_xlabel("Date")
    ax2.legend(loc="upper right", fontsize=8)
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax2.xaxis.set_major_locator(mdates.WeekdayLocator(interval=1))
    fig.autofmt_xdate(rotation=30)

    fig.suptitle(
        f"Compound event at ({lat:.2f}, {lon:.2f}): {start.date()} – {end.date()}",
    )
    fig.tight_layout()
    if savefig:
        Path(savefig).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(savefig, bbox_inches="tight", dpi=300)