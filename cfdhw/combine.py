"""
Combine all regridded datasets, and mask to Peru using a shapefile.

Usage:

datalad run \
    -m "combine all regridded datasets and mask with shapefile of Peru" \
    -i "derivatives/regridded/*.nc" \
    -i "sourcedata/shapefiles/PER_adm/PER_adm0.*" \
    -o derivatives/precip-tmax-tmin-evapo_Peru-masked_1981-2015.nc \
    "python code/cfdhw/combine.py {inputs} {outputs}"
"""

import xarray as xr
import argparse
from cfdhw.shape import mask_roi

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Combine and regrid precip, air temp and evapo datasets.")
    parser.add_argument('inputs', nargs='*', help="-i RAIN4PE*.nc -i tmax*.nc -i tmin*.nc -i eo*.nc")
    parser.add_argument('outputs', nargs=1, help="-o regridded_1981-2015.nc")
    args = parser.parse_args()
    path_precip = next((path for path in args.inputs if 'precip' in path))
    path_tmax = next((path for path in args.inputs if 'tmax' in path))
    path_tmin = next((path for path in args.inputs if 'tmin' in path))
    path_evapo = next((path for path in args.inputs if 'evapo' in path))
    shape_file = next((path for path in args.inputs if '.sh' in path))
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
    combined = combined.where(mask_spatial, drop=True)

    # use shapefile to mask Peru
    print("Masking with shape file of Peru ...")
    combined = mask_roi(combined, shape_file)

    # save to disk
    print("Saving to disk as netCDF...")
    combined.to_netcdf(path_combined)