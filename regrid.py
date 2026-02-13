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
from pathlib import Path
import argparse
import dask
from constants import *

def main():
    parser = argparse.ArgumentParser(description="Regrid one dataset onto another.")
    parser.add_argument('inputs', nargs='*', help="-i tmax*.nc (/ tmin*.nc / eo*.nc) -i RAIN4PE*.nc")
    parser.add_argument('outputs', nargs=1, help="-o regridded/")
    args = parser.parse_args()
    path_ds_in = args.inputs[1:] # ds to be regridded onto the target
    path_ds_out = Path(args.inputs[0]) # target grid
    output_dir = Path(args.outputs[0]) # where to save result

    # Load input ds, it might be one .nc or multiple (evapo)
    if len(path_ds_in)==1:
        ds_in = xr.open_dataset(path_ds_in[0])
        fname_in = Path(path_ds_in[0]).name
    else:
        ds_in = xr.open_mfdataset(path_ds_in, combine='by_coords')
        f1 = Path(path_ds_in[0]).name
        f2 = Path(path_ds_in[-1]).name
        fname_in = f"{f1.rsplit('_', 2)[0]}_{f1.split('_')[-2]}-{f2.split('_')[-2]}_{f1.split('_')[-1]}"

    # Load output ds, only 1 .nc expected
    ds_out = xr.open_dataset(path_ds_out)
    fname_out = path_ds_out.name

    # select the target time period
    print(f"Selecting time period {period_begin} - {period_end} ...")
    ds_in = ds_in.sel(time=slice(period_begin, period_end))
    ds_out = ds_out.sel(time=slice(period_begin, period_end))

    # rename coords name for regridding
    try:
        ds_in = ds_in.rename({'latitude': 'lat', 'longitude': 'lon'})
    except ValueError:
        ds_in = ds_in.rename({'Latitude': 'lat', 'Longitude': 'lon'})

    try:
        ds_out = ds_out.rename({'latitude': 'lat', 'longitude': 'lon'})
    except ValueError:
        ds_out = ds_out.rename({'Latitude': 'lat', 'Longitude': 'lon'})

    # define masks for each dataset to get rid of the dark stripes after regridding
    print("Creating notnull masks for regridding ...")
    var_in = list(ds_in.data_vars.keys())[0]
    ds_in = ds_in.assign(mask=ds_in[var_in].notnull().all(dim="time"))
    var_out = list(ds_out.data_vars.keys())[0]
    ds_out = ds_out.assign(mask=ds_out[var_out].notnull().all(dim="time"))

    # precip is the most sensitive to regridding, so map tmax and evapo onto precip
    # Extract JUST the coordinate information
    grid_in = xr.Dataset({'lat': (['lat'], ds_in.lat.values), 'lon': (['lon'], ds_in.lon.values)})
    grid_out = xr.Dataset({'lat': (['lat'], ds_out.lat.values), 'lon': (['lon'], ds_out.lon.values)})

    print("Creating weight files...")
    regridder = xe.Regridder(grid_in, grid_out, method="bilinear")

    print("Regridding ...")
    regridded = regridder(ds_in)

    # verify
    if ds_out.lat.equals(regridded.lat) and ds_out.lon.equals(regridded.lon):
    else:
        sys.exit("✗ Oops, the coordinates don't agree after regridding!")

    # save to disk
    print("Saving to disk as netCDF...")
    output_dir.mkdir(parents=True, exist_ok=True)
    regridded.to_netcdf(output_dir / fname_in)
    ds_out.to_netcdf(output_dir / fname_out)

if __name__ == "__main__":
    main()