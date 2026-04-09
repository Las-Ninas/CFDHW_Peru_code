"""Plotting utilities for visual verification of pipeline outputs."""

from pathlib import Path
import matplotlib.pyplot as plt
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
