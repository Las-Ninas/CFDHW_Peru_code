"""
Regrid temperature and evapotranspiration data onto RAIN4PE data using the package xESMF.
A dedicated Singularity container with the name 'regridder' is available and can be used with DataLad.

Run the following commands after each other:

datalad containers-run \
    -n regridder \
    -m "regrid tmax onto RAIN4PE" \
    -i sourcedata/Precipitation/RAIN4PE_daily_0.1d_1981_2015_v1.0.nc \
    -i sourcedata/Temperature/tmax_daily_1981_2020_010.nc \
    -o derivatives/regridded/precip_Peru-masked_1981-2015.nc \
    -o derivatives/regridded/tmax_Peru-masked_1981-2015.nc \
    "python code/regrid.py {inputs} {outputs}"

datalad containers-run \
    -n regridder \
    -m "regrid tmin onto RAIN4PE" \
    -i sourcedata/Precipitation/RAIN4PE_daily_0.1d_1981_2015_v1.0.nc \
    -i sourcedata/Temperature/tmin_daily_1981_2020_010.nc \
    -o derivatives/regridded/precip_Peru-masked_1981-2015.nc \
    -o derivatives/regridded/tmin__Peru-masked_1981-2015.nc \
    "python code/regrid.py {inputs} {outputs}"

datalad containers-run \
    -n regridder \
    -m "regrid tmin onto RAIN4PE" \
    -i sourcedata/Precipitation/RAIN4PE_daily_0.1d_1981_2015_v1.0.nc \
    -i "sourcedata/Evapotranspiration/eo_daily_*.nc" \
    -o derivatives/regridded/precip_Peru-masked_1981-2015.nc \
    -o derivatives/regridded/evapo_Peru-masked_1981-2015.nc \
    "python code/regrid.py {inputs} {outputs}"
"""

import xarray as xr
import xesmf as xe
import sys
from pathlib import Path
import argparse
from constants import *

def main():
    parser = argparse.ArgumentParser(description="Regrid one dataset onto another.")
    parser.add_argument('inputs', nargs='*', help="-i RAIN4PE*.nc -i tmax*.nc (/ tmin*.nc / eo*.nc)")
    parser.add_argument('outputs', nargs=2, help="-o regridded/precip.nc -o regridded/ds.nc")
    args = parser.parse_args()
    path_ds_out = Path(args.inputs[0]) # target grid
    path_ds_in = args.inputs[1:] # ds to be regridded onto the target
    path_ds_out_regridded = Path(args.outputs[0]) # where to save result
    path_ds_in_regridded = Path(args.outputs[1]) # where to save result

    # Load input ds, it might be one .nc or multiple (evapo)
    if len(path_ds_in)==1:
        ds_in = xr.open_dataset(path_ds_in[0])
    else:
        ds_in = xr.open_mfdataset(path_ds_in, combine='by_coords')

    # Load output ds, only 1 .nc expected
    ds_out = xr.open_dataset(path_ds_out)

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
    # Extract coordinate information but PRESERVE METADATA
    grid_in = xr.Dataset({
        'lat': (['lat'], ds_in.lat.data),
        'lon': (['lon'], ds_in.lon.data)
    })
    grid_out = xr.Dataset({
        'lat': (['lat'], ds_out.lat.data),
        'lon': (['lon'], ds_out.lon.data)
    })

    # Add back the coordinate attributes, important for masking with shape file
    for coord_name in ['lat', 'lon']:
        if coord_name in ds_in.coords:
            grid_in[coord_name].attrs = ds_in[coord_name].attrs
        if coord_name in ds_out.coords:
            grid_out[coord_name].attrs = ds_out[coord_name].attrs

    print("Creating weight files...")
    regridder = xe.Regridder(grid_in, grid_out, method="bilinear")

    print("Regridding ...")
    regridded = regridder(ds_in)

    # verify
    if not(ds_out.lat.equals(regridded.lat) and ds_out.lon.equals(regridded.lon)):
        sys.exit("✗ Oops, the coordinates don't agree after regridding!")

    # save to disk
    print("Saving to disk as netCDF...")
    path_ds_in_regridded.parent.mkdir(parents=True, exist_ok=True)
    path_ds_out_regridded.parent.mkdir(parents=True, exist_ok=True)
    regridded.to_netcdf(path_ds_in_regridded)
    ds_out.to_netcdf(path_ds_out_regridded)

if __name__ == "__main__":
    main()