"""Compose panels (a) detection, (b) severity, (c) spatial metrics into one figure.

Usage:

datalad containers-run \
    -n cfdhw \
    -m "compose micropublication figure" \
    -i derivatives/precip-tmax-tmin-evapo_Peru-masked_1981-2015.nc \
    -i derivatives/flash_droughts/spei5.nc \
    -i derivatives/flash_droughts/flash_drought_mask.nc \
    -i derivatives/flash_droughts/flash_drought_threshold.nc \
    -i derivatives/flash_droughts/events_metrics.pkl \
    -i derivatives/heatwaves/heatwave_mask.nc \
    -i derivatives/heatwaves/heatwave_threshold.nc \
    -i derivatives/heatwaves/events_metrics.pkl \
    -i derivatives/compound_events/compound_events_mask.nc \
    -i derivatives/compound_events/events_metrics.pkl \
    -i "sourcedata/shapefiles/limite_peru/limite_peru.*" \
    -i "sourcedata/shapefiles/vertientes/Vertientes.*" \
    -o results/mp_figure/composite_figure.png \
    -o results/mp_figure/composite_figure.svg \
    -o results/mp_figure/composite_figure.pdf \
    "python code/cfdhw/compose_figure.py {inputs} results/mp_figure/composite_figure"
"""

import argparse
import os
from pathlib import Path

import geopandas as gpd
import matplotlib.dates as mdates
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
import xarray as xr

from cfdhw.constants import (
    cmap_cp,
    cmap_fd_r,
    cmap_hw,
    color_cp,
    color_fd,
    color_hw,
    n_years,
)
from cfdhw.plot import _shade_events

# ---------------------------------------------------------------------------
# Publication style
# ---------------------------------------------------------------------------
plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans"],
        "font.size": 8,
        "axes.titlesize": 9,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 6.5,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "hatch.linewidth": 1.5,
    }
)


# ---------------------------------------------------------------------------
# Helper: add year index to metrics
# ---------------------------------------------------------------------------
def add_start_year(df):
    df = df.copy()
    start_year = df.index.get_level_values("start_date").year
    df.set_index(start_year, append=True, inplace=True)
    df.index = df.index.set_names("year", level=-1)
    return df


# ---------------------------------------------------------------------------
# Helper: compute per-pixel metrics
# ---------------------------------------------------------------------------
def compute_metrics(df_events, n_years):
    df = df_events.copy().reset_index()
    if "year" not in df.columns:
        df["year"] = df["start_date"].dt.year
    df_n = (
        df.groupby(["lat", "lon", "year"])
        .size()
        .reset_index(name="n_events")
        .set_index(["lat", "lon", "year"])
    )
    metrics = df.groupby(["lat", "lon"]).mean(numeric_only=True)
    metrics["frequency"] = df_n.groupby(["lat", "lon"]).sum() / n_years
    metrics["n_events"] = df_n.groupby(["lat", "lon"]).sum()
    return xr.Dataset.from_dataframe(metrics)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Compose the micropublication composite figure."
    )
    parser.add_argument(
        "inputs", nargs="+",
        help="Input files: data.nc spei5.nc fd_mask.nc fd_threshold.nc "
             "fd_events.pkl hw_mask.nc hw_threshold.nc hw_events.pkl "
             "cp_mask.nc cp_events.pkl limite_peru.* Vertientes.*",
    )
    parser.add_argument(
        "output", nargs=1,
        help="Output figure path without extension (saves .png, .svg, .pdf)",
    )
    args = parser.parse_args()

    # Parse inputs by content
    path_data = next(p for p in args.inputs if "precip-tmax" in p or "evapo" in p)
    path_spei = next(p for p in args.inputs if "spei" in p)
    path_fd_mask = next(p for p in args.inputs if "flash_drought_mask" in p)
    path_fd_threshold = next(p for p in args.inputs if "flash_drought_threshold" in p)
    path_fd_events = next(p for p in args.inputs if "flash_droughts" in p and p.endswith(".pkl"))
    path_hw_mask = next(p for p in args.inputs if "heatwave_mask" in p)
    path_hw_threshold = next(p for p in args.inputs if "heatwave_threshold" in p)
    path_hw_events = next(p for p in args.inputs if "heatwaves" in p and p.endswith(".pkl"))
    path_cp_mask = next(p for p in args.inputs if "compound_events_mask" in p)
    path_cp_events = next(p for p in args.inputs if "compound_events" in p and p.endswith(".pkl"))
    path_peru_shp = next(p for p in args.inputs if "limite_peru" in p and p.endswith(".shp"))
    path_vertientes_shp = next(p for p in args.inputs if "Vertientes" in p and p.endswith(".shp"))

    out = Path(args.output[0])
    os.makedirs(out.parent, exist_ok=True)

    # ------------------------------------------------------------------
    # Load data
    # ------------------------------------------------------------------
    print("Loading data ...")
    peru_shp = gpd.read_file(path_peru_shp).to_crs(epsg=4326)
    vertientes_shp = gpd.read_file(path_vertientes_shp).to_crs(epsg=4326)

    hw_metrics = add_start_year(pd.read_pickle(path_hw_events))
    fd_metrics = add_start_year(pd.read_pickle(path_fd_events))
    cp_metrics = add_start_year(pd.read_pickle(path_cp_events))

    hw_mask = xr.load_dataarray(path_hw_mask)
    fd_mask = xr.load_dataarray(path_fd_mask)
    cp_mask = xr.load_dataarray(path_cp_mask)

    ds_combined = xr.open_dataset(path_data)
    spei = xr.open_dataset(path_spei)
    hw_threshold = xr.open_dataset(path_hw_threshold)
    fd_threshold = xr.open_dataset(path_fd_threshold)

    metrics_hw = compute_metrics(hw_metrics, n_years)
    metrics_fd = compute_metrics(fd_metrics, n_years)
    metrics_cp = compute_metrics(cp_metrics, n_years)

    # ------------------------------------------------------------------
    # Select compound event for panel (a)
    # ------------------------------------------------------------------
    cp_1998 = cp_metrics.xs(1998, level="year")
    candidate = cp_1998.reset_index().loc[cp_1998.cp_severity.argmax()]

    # ------------------------------------------------------------------
    # Figure layout
    # ------------------------------------------------------------------
    print("Composing figure ...")
    fig = plt.figure(figsize=(7.2, 10.8))

    gs_top = gridspec.GridSpec(
        1, 2, figure=fig, left=0.10, right=0.97, top=0.97, bottom=0.70,
        wspace=0.30,
    )
    gs_bot = gridspec.GridSpec(
        3, 3, figure=fig, left=0.10, right=0.97, top=0.63, bottom=0.03,
        wspace=0.05, hspace=0.12,
    )

    # =====================  PANEL (a): Detection timeseries  =====================
    gs_a = gs_top[0, 0].subgridspec(2, 1, hspace=0.15)
    ax_a1 = fig.add_subplot(gs_a[0])
    ax_a2 = fig.add_subplot(gs_a[1], sharex=ax_a1)

    event = candidate
    lat = event.lat if hasattr(event, "lat") else event.name[0]
    lon = event.lon if hasattr(event, "lon") else event.name[1]
    cp_start = pd.Timestamp(event.start_date)
    cp_end = pd.Timestamp(event.end_date)
    dates = [event.fd_start, event.fd_end, event.hw_start, event.hw_end]
    pad = pd.Timedelta(days=15)
    t0, t1 = pd.Timestamp(min(dates)) - pad, pd.Timestamp(max(dates)) + pad

    pixel = ds_combined.sel(lat=lat, lon=lon, method="nearest").sel(time=slice(t0, t1))
    tmax, tmin = pixel.tmax, pixel.tmin
    spei_pixel = spei.spei5.sel(lat=lat, lon=lon, method="nearest").sel(time=slice(t0, t1))
    tmax_th = float(hw_threshold.tmax.sel(lat=lat, lon=lon, method="nearest"))
    tmin_th = float(hw_threshold.tmin.sel(lat=lat, lon=lon, method="nearest"))
    spei_p20 = float(fd_threshold.spei5_p20.sel(lat=lat, lon=lon, method="nearest"))
    spei_p40 = float(fd_threshold.spei5_p40.sel(lat=lat, lon=lon, method="nearest"))
    hw_px = hw_mask.sel(lat=lat, lon=lon, method="nearest").sel(time=slice(t0, t1))
    fd_px = fd_mask.sel(lat=lat, lon=lon, method="nearest").sel(time=slice(t0, t1))
    cp_px = cp_mask.sel(lat=lat, lon=lon, method="nearest").sel(time=slice(t0, t1))
    time_a = pixel.time.values

    # Shading (no labels — combined legend placed outside axes)
    _shade_events(ax_a1, time_a, hw_px.values, color=color_hw, alpha=0.3, label=None)
    _shade_events(ax_a2, time_a, fd_px.values, color=color_fd, alpha=0.3, label=None)
    for ax in (ax_a1, ax_a2):
        _shade_events(ax, time_a, cp_px.values, color=color_cp, alpha=0.4, label=None, hatch="///")

    # Temperature lines
    tmax_5d = tmax.rolling(time=5, center=True).mean()
    tmin_5d = tmin.rolling(time=5, center=True).mean()
    ax_a1.plot(time_a, tmax.values, color="black", alpha=0.25, lw=0.6)
    ax_a1.plot(time_a, tmin.values, color="black", alpha=0.25, lw=0.6, ls="--")
    ax_a1.plot(time_a, tmax_5d.values, color="black", lw=1, label=r"$T_{\max}$ (5d)")
    ax_a1.plot(time_a, tmin_5d.values, color="black", lw=1, ls="--", label=r"$T_{\min}$ (5d)")
    ax_a1.axhline(tmax_th, color="black", ls=":", lw=0.7, label=r"$T_{\max}$ p90")
    ax_a1.axhline(tmin_th, color="black", ls="-.", lw=0.7, label=r"$T_{\min}$ p90")
    ax_a1.set_ylabel("Temperature (\u00b0C)")
    ax_a1.legend(loc="center left", fontsize=5.5, ncol=1, framealpha=0.85)
    ax_a1.spines["top"].set_visible(False)
    ax_a1.spines["right"].set_visible(False)
    plt.setp(ax_a1.get_xticklabels(), visible=False)

    # Pentad-SPEI lines
    ax_a2.plot(time_a, spei_pixel.values, color="#2C3E50", lw=1, label="Pentad-SPEI")
    ax_a2.axhline(spei_p40, color="black", ls=":", lw=0.7, label="p40")
    ax_a2.axhline(spei_p20, color="black", ls="-.", lw=0.7, label="p20")
    ax_a2.axhline(0, color="grey", ls="-", lw=0.4)
    ax_a2.set_ylabel("Pentad-SPEI")
    ax_a2.spines["top"].set_visible(False)
    ax_a2.spines["right"].set_visible(False)
    ax_a2.legend(loc="lower left", fontsize=5.5, ncol=1, framealpha=0.85)

    # Date axis with year
    ax_a2.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax_a2.xaxis.set_major_locator(mdates.WeekdayLocator(interval=2))
    ax_a2.set_xlabel("1998", fontsize=7)
    for label in ax_a2.get_xticklabels():
        label.set_rotation(30)
        label.set_ha("right")

    # Shading legend — placed between the two axes, horizontally centered
    shading_handles = [
        Patch(facecolor=color_hw, alpha=0.3, label="Heatwave"),
        Patch(facecolor=color_fd, alpha=0.3, label="Flash drought"),
        Patch(facecolor=color_cp, alpha=0.4, edgecolor=color_cp,
              hatch="///", label="Compound"),
    ]

    # =====================  PANEL (b): Severity timeseries  =====================
    gs_b = gs_top[0, 1].subgridspec(3, 1, hspace=0.25)
    ax_b1 = fig.add_subplot(gs_b[0])
    ax_b2 = fig.add_subplot(gs_b[1], sharex=ax_b1)
    ax_b3 = fig.add_subplot(gs_b[2], sharex=ax_b1)

    ax_b1.plot(
        hw_metrics.groupby("year").max().severity,
        marker="o", markersize=3, color=color_hw, linewidth=1, label="Heatwaves",
    )
    ax_b2.plot(
        fd_metrics.groupby("year").max().severity,
        marker="o", markersize=3, color=color_fd, linewidth=1, label="Flash droughts",
    )
    ax_b3.plot(
        cp_metrics.groupby("year").max().cp_severity,
        marker="o", markersize=3, color=color_cp, linewidth=1, label="Compound events",
    )
    ax_b2.invert_yaxis()

    for ax in (ax_b1, ax_b2, ax_b3):
        ax.set_ylabel("Max. severity", fontsize=7)
        ax.grid(axis="both", alpha=0.4, linewidth=0.4)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(loc="upper right" if ax != ax_b2 else "lower right", fontsize=6, framealpha=0.85)
    plt.setp(ax_b1.get_xticklabels(), visible=False)
    plt.setp(ax_b2.get_xticklabels(), visible=False)
    ax_b3.set_xlabel("Year")

    # =====================  PANEL (c): Spatial metrics  =====================
    datasets = [
        ("Heatwaves", metrics_hw, cmap_hw),
        ("Flash droughts", metrics_fd, cmap_fd_r),
        ("Compound events", metrics_cp, cmap_cp),
    ]
    variables = [
        ("n_events", "No. events", "Events"),
        ("frequency", "Frequency", "Events yr$^{-1}$"),
        ("duration", "Mean duration", "Days"),
    ]

    map_axes = {}
    for i, (name, ds, cmap) in enumerate(datasets):
        for j, (var, title, cbar_label) in enumerate(variables):
            ax = fig.add_subplot(gs_bot[i, j])
            map_axes[(i, j)] = ax
            da = ds[var]
            im = da.plot(ax=ax, cmap=cmap, add_colorbar=False)
            peru_shp.boundary.plot(ax=ax, color="black", linewidth=0.5)
            vertientes_shp.boundary.plot(ax=ax, color="black", linewidth=0.3, linestyle="--")
            ax.set_aspect("equal")

            # Left column: row name annotation; others: hide y labels
            if j == 0:
                ax.set_ylabel("")
            else:
                ax.set_ylabel("")
                ax.set_yticklabels([])

            # Column titles on top row only
            if i == 0:
                ax.set_title(title, fontsize=8, fontweight="bold")
            else:
                ax.set_title("")

            # x tick labels on bottom row only
            if i < 2:
                ax.set_xticklabels([])
                ax.set_xlabel("")
            else:
                ax.set_xlabel("Longitude (\u00b0)", fontsize=7)

            ax.tick_params(labelsize=6)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

            # Colorbar
            cb = fig.colorbar(im, ax=ax, shrink=0.75, pad=0.02)
            cb.set_label(cbar_label, fontsize=6)
            cb.ax.tick_params(labelsize=5.5)

    # ------------------------------------------------------------------
    # Deferred labels that depend on axes positions (need canvas draw first)
    # ------------------------------------------------------------------
    fig.canvas.draw()

    # Panel labels
    fig.text(0.01, 0.985, "(a)", fontsize=11, fontweight="bold", va="top")
    fig.text(0.52, 0.985, "(b)", fontsize=11, fontweight="bold", va="top")
    fig.text(0.01, 0.635, "(c)", fontsize=11, fontweight="bold", va="top")

    # Panel (a) shading legend — centered between ax_a1 and ax_a2
    pos_a1 = ax_a1.get_position()
    pos_a2 = ax_a2.get_position()
    fig.legend(
        handles=shading_handles, loc="center",
        bbox_to_anchor=(pos_a1.x0 + pos_a1.width / 2,
                        (pos_a1.y0 + pos_a2.y1) / 2),
        ncol=3, fontsize=6, frameon=True, framealpha=0.9,
        edgecolor="0.8", handlelength=1.2,
    )

    # Panel (c): "Latitude" label per row + row name labels on left margin
    for i, name in enumerate(["Heatwaves", "Flash droughts", "Compound events"]):
        pos = map_axes[(i, 0)].get_position()
        # Latitude label (next to ticks, with padding)
        fig.text(
            pos.x0 - 0.055,
            pos.y0 + pos.height / 2,
            "Latitude (\u00b0)", fontsize=7, va="center", ha="center", rotation=90,
        )
        # Row name (outermost)
        fig.text(
            pos.x0 - 0.095,
            pos.y0 + pos.height / 2,
            name, fontsize=7.5, fontweight="bold", va="center", ha="center",
            rotation=90,
        )

    # ------------------------------------------------------------------
    # Save
    # ------------------------------------------------------------------
    fig.savefig(f"{out}.png", bbox_inches="tight", dpi=300)
    fig.savefig(f"{out}.svg", bbox_inches="tight")
    fig.savefig(f"{out}.pdf", bbox_inches="tight")
    print(f"Saved {out}.{{png,svg,pdf}}")
    plt.close(fig)


if __name__ == "__main__":
    main()
