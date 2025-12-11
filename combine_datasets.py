"""
This script will load the following datasets, select common time periods, regrid, clip, and save the resulting dataset
to disk:
- precipitation
- max and min air temperature
- evapotranspiration

Uses Dask chunking for memory-efficient processing.
"""

import xarray as xr
import xesmf as xe
import matplotlib.pyplot as plt
import sys
import argparse
import dask

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Combine and regrid precip, air temp and evapo datasets.")
    parser.add_argument('inputs', nargs='+', help="-i RAIN4PE*.nc -i tmax*.nc -i tmin*.nc -i eo*.nc")
    parser.add_argument('outputs', nargs=2, help="-o regridded_1981-2015.nc")
    args = parser.parse_args()
    path_precip = args.inputs[0]
    path_tmax = args.inputs[1]
    path_tmin = args.inputs[2]
    path_evapo = args.inputs[2:]
    path_combined = args.outputs[0]
    path_figure = args.outputs[1]


    # Configure Dask for your 28GB system
    dask.config.set(**{
        'array.chunk-size': '128MiB',
        'scheduler': 'threads',  # Use threads within container
    })

    # Load without specifying chunks first
    precip = xr.open_dataset(path_precip)
    tmax = xr.open_dataset(path_tmax)
    tmin = xr.open_dataset(path_tmin)
    evapo = xr.open_mfdataset(path_evapo, combine='by_coords')

    # Then rechunk to desired size
    chunk_dict = {'time': 90}

    precip = precip.chunk(chunk_dict)
    tmax = tmax.chunk(chunk_dict)
    tmin = tmin.chunk(chunk_dict)
    evapo = evapo.chunk(chunk_dict)

    # select the target time period
    print("Selecting time period 1981-2015...")
    tmax = tmax.sel(time=slice("1981-01-01", "2015-12-31"))
    tmin = tmin.sel(time=slice("1981-01-01", "2015-12-31"))

    # rename coords name for regridding
    precip = precip.rename({'Latitude': 'lat', 'Longitude': 'lon'})
    tmax = tmax.rename({'latitude': 'lat', 'longitude': 'lon'})
    tmin = tmin.rename({'latitude': 'lat', 'longitude': 'lon'})
    evapo = evapo.rename({'latitude': 'lat', 'longitude': 'lon'})

    # define masks for each dataset to get rid of the dark stripes after regridding
    print("Creating notnull masks for regridding ...")
    precip = precip.assign(mask=precip.pcp.notnull().all(dim="time"))
    tmax = tmax.assign(mask=tmax.tmax.notnull().all(dim="time"))
    tmin = tmin.assign(mask=tmin.tmin.notnull().all(dim="time"))
    evapo = evapo.assign(mask=evapo.eo.notnull().all(dim="time"))

    # precip is the most sensitive to regridding, so map tmax and evapo onto precip
    # Extract JUST the coordinate information
    precip_grid = xr.Dataset({'lat': (['lat'], precip.lat.values), 'lon': (['lon'], precip.lon.values)})
    tmax_grid = xr.Dataset({'lat': (['lat'], tmax.lat.values), 'lon': (['lon'], tmax.lon.values)})
    tmin_grid = xr.Dataset({'lat': (['lat'], tmin.lat.values), 'lon': (['lon'], tmin.lon.values)})
    evapo_grid = xr.Dataset({'lat': (['lat'], evapo.lat.values), 'lon': (['lon'], evapo.lon.values)})

    print("Creating weight files...")
    tmax_regridder = xe.Regridder(tmax_grid, precip_grid, method="bilinear")
    tmin_regridder = xe.Regridder(tmin_grid, precip_grid, method="bilinear")
    evapo_regridder = xe.Regridder(evapo_grid, precip_grid, method="bilinear")

    # Regrid with chunked processing
    print("Regridding with memory management...")

    # Save one time slice for plotting
    evapo_plot = evapo.eo.isel(time=0).compute()
    tmax_plot = tmax.tmax.isel(time=0).compute()
    tmin_plot = tmin.tmin.isel(time=0).compute()
    precip_plot = precip.pcp.isel(time=0).compute()

    print("1. Regridding tmax...")
    tmax_regridded = tmax_regridder(tmax).compute()
    del tmax  # Free memory
    print("   ✓ Done")

    print("2. Regridding tmin...")
    tmin_regridded = tmin_regridder(tmin).compute()
    del tmin
    print("   ✓ Done")

    print("3. Regridding evapo...")
    evapo_regridded = evapo_regridder(evapo).compute()
    del evapo
    print("   ✓ Done")

    # verify
    print("Verifying coordinates...")
    if precip.lat.equals(tmax_regridded.lat) and precip.lon.equals(evapo_regridded.lon):
        print("✓ The coordinates agree after regridding!")
    else:
        sys.exit("✗ Oops, the coordinates don't agree after regridding!")

    # assemble into a new dataset
    print("Combining datasets...")
    combined = xr.Dataset({
        "tmax": tmax_regridded.tmax,
        "tmin": tmin_regridded.tmin,
        "eo": evapo_regridded.eo,
        "pcp": precip.pcp
    },
    chunks=chunk_dict)

    # drop all non-overlapping spatial coords with chunked computation
    print("Clipping to overlapping region...")
    mask_3d = combined.to_array().notnull().all("variable")
    mask_spatial = mask_3d.all("time").compute()
    combined_clipped = combined.where(mask_spatial, drop=True)

    # plot and save the result
    print("Creating visualization...")
    fig, axes = plt.subplots(3, 4, figsize=(10,10))
    for ax in axes.ravel():
        ax.axis('equal')

    # plot on original grid
    evapo_plot.plot(ax=axes[0, 0])
    tmax_plot.plot(ax=axes[0, 1])
    tmin_plot.plot(ax=axes[0, 2])
    precip_plot.plot(ax=axes[0, 3])

    # calculate the min and max of the original data
    vmin_evapo, vmax_evapo = evapo_plot.min(), evapo_plot.max()
    vmin_tmax, vmax_tmax = tmax_plot.min(), tmax_plot.max()
    vmin_tmin, vmax_tmin = tmin_plot.min(), tmin_plot.max()
    vmin_precip, vmax_precip = precip_plot.min(), precip_plot.max()

    # plot after regridding
    evapo_regridded.eo.isel(time=0).compute().plot(ax=axes[1, 0], vmin=vmin_evapo, vmax=vmax_evapo)
    tmax_regridded.tmax.isel(time=0).compute().plot(ax=axes[1, 1], vmin=vmin_tmax, vmax=vmax_tmax)
    tmin_regridded.tmin.isel(time=0).compute().plot(ax=axes[1, 2], vmin=vmin_tmin, vmax=vmax_tmin)
    precip.pcp.isel(time=0).compute().plot(ax=axes[1, 3], vmin=vmin_precip, vmax=vmax_precip)

    # plot after clipping
    combined_clipped.eo.isel(time=0).compute().plot(ax=axes[2, 0], vmin=vmin_evapo, vmax=vmax_evapo)
    combined_clipped.tmax.isel(time=0).compute().plot(ax=axes[2, 1], vmin=vmin_tmax, vmax=vmax_tmax)
    combined_clipped.tmin.isel(time=0).compute().plot(ax=axes[2, 2], vmin=vmin_tmin, vmax=vmax_tmin)
    combined_clipped.pcp.isel(time=0).compute().plot(ax=axes[2, 3], vmin=vmin_precip, vmax=vmax_precip)

    plt.tight_layout()
    plt.suptitle('Prepare datasets: regrid & clip', y=1.03)
    plt.savefig(path_figure, bbox_inches='tight', dpi=300)

    # save to disk
    print("Saving to disk as netCDF...")
    combined_clipped.to_netcdf(path_combined)

    print(f"✓ Successfully saved to {path_combined}")
    print(f"✓ Figure saved to {path_figure}")