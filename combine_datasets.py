"""
This script will load the following datasets, select common time periods, regrid, clip, and save the resulting dataset
to disk:
- precipitation
- max and min air temperature
- evapotranspiration

Uses Dask chunking for memory-efficient processing.
"""

import xarray as xr
import argparse

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Combine and regrid precip, air temp and evapo datasets.")
    parser.add_argument('inputs', nargs=4, help="-i RAIN4PE*.nc -i tmax*.nc -i tmin*.nc -i eo*.nc")
    parser.add_argument('outputs', nargs=1, help="-o regridded_1981-2015.nc")
    args = parser.parse_args()
    path_precip = args.inputs[0]
    path_tmax = args.inputs[1]
    path_tmin = args.inputs[2]
    path_evapo = args.inputs[3]
    path_combined = args.outputs[0]

    # Load without specifying chunks first
    precip = xr.open_dataset(path_precip)
    tmax = xr.open_dataset(path_tmax)
    tmin = xr.open_dataset(path_tmin)
    evapo = xr.open_dataset(path_evapo)

    print("Combining datasets...")
    combined = xr.Dataset({
        "tmax": tmax.tmax,
        "tmin": tmin.tmin,
        "evapo": evapo.eo,
        "precip": precip.pcp
    })

    # drop all non-overlapping spatial coords with chunked computation
    print("Clipping to overlapping region...")
    mask_3d = combined.to_array().notnull().all("variable")
    mask_spatial = mask_3d.all("time").compute()
    combined_clipped = combined.where(mask_spatial, drop=True)

    # save to disk
    print("Saving to disk as netCDF...")
    combined_clipped.to_netcdf(path_combined)