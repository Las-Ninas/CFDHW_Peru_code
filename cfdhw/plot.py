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
        from cfdhw.plot import plot_regridding_comparison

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
        from cfdhw.plot import plot_pipeline_comparison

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
    hw_metrics: pd.DataFrame,
    fd_metrics: pd.DataFrame,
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
    hw_metrics, fd_metrics : pd.DataFrame
        Full heatwave / flash drought event metrics with MultiIndex
        (lat, lon, start_date, peak_date, end_date).
    hw_mask, fd_mask, cp_mask : xr.DataArray
        Boolean event masks with a ``time`` dimension.
    peru_shp : GeoDataFrame, optional
        Peru boundary shapefile for overlay.
    savefig : str, optional
        Path to save figure.
    """
    from cfdhw.constants import cmap_hw, cmap_fd, cmap_cp

    target = pd.Timestamp(start_date)

    # all HW events overlapping the target date, at any pixel
    hw = hw_metrics.reset_index()
    hw_active = hw[(hw.start_date <= target) & (hw.end_date >= target)]
    hw_ds = (xr.Dataset.from_dataframe(hw_active.set_index(["lat", "lon"]))
             .sortby(["lat", "lon"])
             .reindex(lat=hw_mask.lat, lon=hw_mask.lon))

    # all FD events overlapping the target date, at any pixel
    fd = fd_metrics.reset_index()
    fd_active = fd[(fd.start_date <= target) & (fd.end_date >= target)]
    fd_ds = (xr.Dataset.from_dataframe(fd_active.set_index(["lat", "lon"]))
             .sortby(["lat", "lon"])
             .reindex(lat=hw_mask.lat, lon=hw_mask.lon))

    # compound events overlapping the target date
    cp = cp_metrics.reset_index()
    cp_active = cp[(cp.start_date <= target) & (cp.end_date >= target)]
    cp_ds = (xr.Dataset.from_dataframe(cp_active.set_index(["lat", "lon"]))
             .sortby(["lat", "lon"])
             .reindex(lat=hw_mask.lat, lon=hw_mask.lon))

    fig, axes = plt.subplots(2, 3, figsize=(12, 8))

    hw_mask.sel(time=start_date).plot(ax=axes[0, 0], cmap='Grays')
    fd_mask.sel(time=start_date).plot(ax=axes[0, 1], cmap='Grays')
    cp_mask.sel(time=start_date).plot(ax=axes[0, 2], cmap='Grays')
    axes[0, 0].set_title("Location experiencing a heatwave")
    axes[0, 1].set_title("Location experiencing a flash drought")
    axes[0, 2].set_title("Location experiencing a compound event")

    hw_ds.severity.plot(ax=axes[1, 0], cmap=cmap_hw, center=False)
    fd_ds.severity.plot(ax=axes[1, 1], cmap=cmap_fd)
    cp_ds.cp_severity.plot(ax=axes[1, 2], cmap=cmap_cp)
    axes[1, 0].set_title("Heatwave severity")
    axes[1, 1].set_title("Flash drought severity")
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


def _shade_events(ax, time, mask, color, label, alpha=0.15, hatch=None):
    """Shade contiguous True/1 periods in *mask* on *ax*."""
    in_event = False
    labeled = False
    kwargs = dict(alpha=alpha, label=None)
    if hatch:
        kwargs.update(facecolor="none", edgecolor=color, hatch=hatch)
    else:
        kwargs.update(color=color)
    for i, val in enumerate(mask):
        if val == 1 and not in_event:
            start_i = i
            in_event = True
        elif val != 1 and in_event:
            kwargs["label"] = label if not labeled else None
            ax.axvspan(time[start_i], time[i - 1], **kwargs)
            labeled = True
            in_event = False
    if in_event:
        kwargs["label"] = label if not labeled else None
        ax.axvspan(time[start_i], time[-1], **kwargs)


def plot_compound_event_timeseries(
    event: pd.Series,
    ds: xr.Dataset,
    spei: xr.Dataset,
    hw_threshold: xr.Dataset,
    fd_threshold: xr.Dataset,
    hw_mask: xr.DataArray,
    fd_mask: xr.DataArray,
    cp_mask: xr.DataArray,
    pad_days: int = 15,
    savefig: str | None = None,
):
    """Plot tmax/tmin and SPEI-5d at a single pixel around a compound event.

    Parameters
    ----------
    event : pd.Series
        A single row from ``cp_metrics`` (via ``.iloc[i]`` or ``.loc[...]``).
        Must contain ``lat``, ``lon`` (as columns or index levels) and date
        columns ``fd_start``, ``fd_end``, ``hw_start``, ``hw_end``.
    ds : xr.Dataset
        Combined dataset with ``tmax`` and ``tmin`` variables.
    spei : xr.Dataset
        SPEI dataset with ``spei5`` variable.
    hw_threshold : xr.Dataset
        Heatwave threshold dataset with ``tmax`` and ``tmin`` variables.
    fd_threshold : xr.Dataset
        Flash drought threshold dataset with ``spei5_p20`` and ``spei5_p40``.
    hw_mask, fd_mask, cp_mask : xr.DataArray
        Boolean event masks with a ``time`` dimension.
    pad_days : int
        Days of context to show before/after the event window.
    savefig : str, optional
        Path to save figure.
    """
    lat = event.lat if hasattr(event, 'lat') else event.name[0]
    lon = event.lon if hasattr(event, 'lon') else event.name[1]
    cp_start = pd.Timestamp(event.start_date)
    cp_end = pd.Timestamp(event.end_date)
    dates = [event.fd_start, event.fd_end, event.hw_start, event.hw_end]
    start = pd.Timestamp(min(dates))
    end = pd.Timestamp(max(dates))
    pad = pd.Timedelta(days=pad_days)
    t0, t1 = start - pad, end + pad

    # select pixel and time window
    pixel = ds.sel(lat=lat, lon=lon, method="nearest").sel(time=slice(t0, t1))
    tmax = pixel.tmax
    tmin = pixel.tmin

    spei_pixel = spei.spei5.sel(lat=lat, lon=lon, method="nearest").sel(
        time=slice(t0, t1)
    )

    tmax_th = float(hw_threshold.tmax.sel(lat=lat, lon=lon, method="nearest"))
    tmin_th = float(hw_threshold.tmin.sel(lat=lat, lon=lon, method="nearest"))

    spei_th_p20 = float(fd_threshold.spei5_p20.sel(lat=lat, lon=lon, method="nearest"))
    spei_th_p40 = float(fd_threshold.spei5_p40.sel(lat=lat, lon=lon, method="nearest"))

    hw_pixel = hw_mask.sel(lat=lat, lon=lon, method="nearest").sel(
        time=slice(t0, t1)
    )
    fd_pixel = fd_mask.sel(lat=lat, lon=lon, method="nearest").sel(
        time=slice(t0, t1)
    )
    cp_pixel = cp_mask.sel(lat=lat, lon=lon, method="nearest").sel(
        time=slice(t0, t1)
    )

    time = pixel.time.values

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6), sharex=True)

    # -- event shading: heatwave on temp panel, flash drought on SPEI panel --
    from cfdhw.constants import color_hw, color_fd, color_cp
    plt.rcParams['hatch.linewidth'] = 2.0

    _shade_events(ax1, time, hw_pixel.values, color=color_hw, alpha=0.3, label="heatwave")
    _shade_events(ax2, time, fd_pixel.values, color=color_fd, alpha=0.3, label="flash drought")
    for ax in (ax1, ax2):
        _shade_events(ax, time, cp_pixel.values, color=color_cp, alpha=0.4, label="compound", hatch="///")

    # -- top panel: temperatures --
    tmax_5d = tmax.rolling(time=5, center=True).mean()
    tmin_5d = tmin.rolling(time=5, center=True).mean()
    ax1.plot(time, tmax.values, color="black", alpha=0.3, lw=0.8)
    ax1.plot(time, tmin.values, color="black", alpha=0.3, lw=0.8, ls="--")
    ax1.plot(time, tmax_5d.values, color="black", label=r"$T_{\max}$ (5d)")
    ax1.plot(time, tmin_5d.values, color="black", ls="--", label=r"$T_{\min}$ (5d)")
    ax1.axhline(tmax_th, color="black", ls=":", lw=0.8, label=rf"$T_{{\max}}$ 90th ({tmax_th:.1f}°C)")
    ax1.axhline(tmin_th, color="black", ls="-.", lw=0.8, label=rf"$T_{{\min}}$ 90th ({tmin_th:.1f}°C)")
    ax1.set_ylabel("Temperature (°C)")
    ax1.legend(loc="right", fontsize=8)

    # -- bottom panel: SPEI-5d --
    ax2.plot(time, spei_pixel.values, color="#2C3E50", label="SPEI-5d")
    ax2.axhline(spei_th_p40, color="black", ls=":", lw=0.8, label=f"40th pctl ({spei_th_p40:.2f})")
    ax2.axhline(spei_th_p20, color="black", ls="-.", lw=0.8, label=f"20th pctl ({spei_th_p20:.2f})")
    ax2.axhline(0, color="grey", ls="-", lw=0.5)
    ax2.set_ylabel("SPEI-5d")
    ax2.set_xlabel("Date")
    ax2.legend(loc="upper right", fontsize=8)
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax2.xaxis.set_major_locator(mdates.WeekdayLocator(interval=1))
    fig.autofmt_xdate(rotation=30)

    fig.suptitle(
        f"Compound event at ({lat:.2f}, {lon:.2f}): {cp_start.date()} – {cp_end.date()}",
    )
    fig.tight_layout()
    if savefig:
        Path(savefig).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(savefig, bbox_inches="tight", dpi=300)


def plot_severity_timeseries(
    hw_metrics: pd.DataFrame,
    fd_metrics: pd.DataFrame,
    cp_metrics: pd.DataFrame,
    title: str = "Maximum yearly severity of extreme events over Peru (1981–2015)",
    savefig: str | None = None,
):
    """Plot max yearly severity for heatwaves, flash droughts, and compound events.

    Parameters
    ----------
    hw_metrics, fd_metrics, cp_metrics : pd.DataFrame
        Event metrics DataFrames with a ``year`` index level and a
        ``severity`` (hw/fd) or ``cp_severity`` (cp) column.
    title : str
        Figure title.
    savefig : str, optional
        Path to save figure.
    """
    from cfdhw.constants import color_hw, color_fd, color_cp

    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(8, 6), sharex=True)

    ax1.plot(fd_metrics.groupby('year').max().severity, marker='o', markersize=4,
             color=color_fd, linewidth=1.5)
    ax2.plot(hw_metrics.groupby('year').max().severity, marker='o', markersize=4,
             color=color_hw, linewidth=1.5)
    ax3.plot(cp_metrics.groupby('year').max().cp_severity, marker='o', markersize=4,
             color=color_cp, linewidth=1.5)

    ax1.invert_yaxis()

    ax1.set_title('Flash drought', fontsize=11, loc='left')
    ax2.set_title('Heatwave', fontsize=11, loc='left')
    ax3.set_title('Compound event', fontsize=11, loc='left')

    for ax in (ax1, ax2, ax3):
        ax.set_ylabel('Severity')
        ax.grid(axis='both', alpha=0.5, linewidth=0.5)
        ax.tick_params(axis='both', which='both', length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)

    ax3.set_xlabel('Year')
    fig.suptitle(title, fontsize=13, y=1)
    plt.tight_layout()
    if savefig:
        Path(savefig).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(savefig, bbox_inches="tight", dpi=300)
    plt.show()