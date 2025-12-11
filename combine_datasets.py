"""
This script will load the following datasets, select common time periods, regrid, clip, and save the resulting dataset
to disk:
- precipitation
- max and min air temperature
- evapotranspiration

Use datalad to record the provenance for full reproducibility:
1. You need to create a dedicated conda environment from the environment.yaml
2. Activate the environment
3. Run the following command in the bash

datalad containers-run -m "Combine and regrid precip, tmax, tmin and evapo datasets." \
    -n regridder \
    -i "data/*/RAIN4PE*.nc" \
    -i "data/*/tmax*.nc" \
    -i "data/*/tmin*.nc" \
    -i "data/*/eo*.nc" \
    -o "data/pcp_tmax_tmin_eo_Peru_1981-2015.nc" \
    -o "figures/combine_datasets.png" \
    "python code/combine_datasets.py {inputs} {outputs}"
"""

import xarray as xr
import xesmf as xe
import matplotlib.pyplot as plt
import sys
import argparse

parser = argparse.ArgumentParser(description="Combine and regrid precip, tmax and evapo datasets.")
parser.add_argument('inputs', nargs='+', help="-i RAIN4PE*.nc -i tmax*.nc -i tmin*.nc -i eo*.nc")
parser.add_argument('outputs', nargs=2, help="-o regridded_1981-2015.nc")
args = parser.parse_args()
path_precip = args.inputs[0]
path_tmax = args.inputs[1]
path_tmin = args.inputs[2]
path_evapo = args.inputs[2:]
path_combined = args.outputs[0]
path_figure = args.outputs[1]

# load all datasets
precip = xr.open_dataset(path_precip)
tmax = xr.open_dataset(path_tmax)
tmin = xr.open_dataset(path_tmin)
evapo = xr.open_mfdataset(path_evapo)
# precip = xr.open_dataset('../data/Precipitation/RAIN4PE_daily_0.1d_1981_2015_v1.0.nc')
# tmax = xr.open_dataset('../data/Temperature/tmax_daily_1981_2020_010.nc')
# tmin = xr.open_dataset('../data/Temperature/tmin_daily_1981_2020_010.nc')
# evapo = xr.open_mfdataset('../data/Evapotranspiration/eo_daily_*.nc')

# select the target time period
tmax = tmax.sel(time=slice("1981-01-01", "2015-12-31"))
tmin = tmin.sel(time=slice("1981-01-01", "2015-12-31"))

# rename coords name for regridding
precip = precip.rename({'Latitude': 'lat', 'Longitude': 'lon'})
tmax = tmax.rename({'latitude': 'lat', 'longitude': 'lon'})
tmin = tmin.rename({'latitude': 'lat', 'longitude': 'lon'})
evapo = evapo.rename({'latitude': 'lat', 'longitude': 'lon'})

# define masks for each dataset to get rid of the dark stripes after regridding
precip = precip.assign(mask=precip.pcp.notnull().all(dim="time"))
tmax = tmax.assign(mask=tmax.tmax.notnull().all(dim="time"))
tmin = tmin.assign(mask=tmin.tmin.notnull().all(dim="time"))
evapo = evapo.assign(mask=evapo.eo.notnull().all(dim="time"))

# precip is the most sensitive to regridding, so map tmax and evapo onto precip
print("Creating weight files ...")
tmax_regridder = xe.Regridder(tmax, precip, method="bilinear")
tmin_regridder = xe.Regridder(tmin, precip, method="bilinear")
evapo_regridder = xe.Regridder(evapo, precip, method="bilinear")

# regrid on precip
print("Regridding tmax, tmin and evapo on preci ...")
tmax_regridded = tmax_regridder(tmax)
tmin_regridded = tmin_regridder(tmin)
evapo_regridded = evapo_regridder(evapo)

# verify
if precip.lat.equals(tmax_regridded.lat) & precip.lon.equals(evapo_regridded.lon):
    print("The coordinates agree after regridding!")
else:
    sys.exit("Oops, the coordinates don't agree after regridding!")

# assemble into a new dataset
combined = xr.Dataset({"tmax":tmax_regridded.tmax, "tmin":tmin_regridded.tmin, "eo":evapo_regridded.eo, "pcp":precip.pcp})

# drop all non-overlapping spatial coords
mask_3d = combined.to_array().notnull().all("variable")
mask_spatial = mask_3d.all("time").compute()
combined_clipped = combined.where(mask_spatial, drop=True)

# plot and save the result
fig, axes = plt.subplots(3, 4, figsize=(10,10))
for ax in axes.ravel():
    ax.axis('equal')

# plot on original grid
evapo.eo.sel(time="1981-01-01").plot(ax=axes[0,0])
tmax.tmax.sel(time="1981-01-01").plot(ax=axes[0,1])
tmin.tmin.sel(time="1981-01-01").plot(ax=axes[0,2])
precip.pcp.sel(time="1981-01-01").plot(ax=axes[0,3])

# calculate the min and max of the original data
vmin_evapo, vmax_evapo = float(evapo.eo.sel(time="1981-01-01").min().compute()), float(evapo.eo.sel(time="1981-01-01").max().compute())
vmin_tmax, vmax_tmax = tmax.tmax.sel(time="1981-01-01").min(), tmax.tmax.sel(time="1981-01-01").max()
vmin_tmin, vmax_tmin = tmin.tmin.sel(time="1981-01-01").min(), tmin.tmin.sel(time="1981-01-01").max()
vmin_precip, vmax_precip = precip.pcp.sel(time="1981-01-01").min(), precip.pcp.sel(time="1981-01-01").max()

# plot after regridding
evapo_regridded.eo.sel(time="1981-01-01").plot(ax=axes[1,0], vmin=vmin_evapo, vmax=vmax_evapo)
tmax_regridded.tmax.sel(time="1981-01-01").plot(ax=axes[1,1], vmin=vmin_tmax, vmax=vmax_tmax)
tmin_regridded.tmin.sel(time="1981-01-01").plot(ax=axes[1,2], vmin=vmin_tmin, vmax=vmax_tmin)
precip.pcp.sel(time="1981-01-01").plot(ax=axes[1,3], vmin=vmin_precip, vmax=vmax_precip)

# plot after clipping
combined_clipped.eo.sel(time="1981-01-01").plot(ax=axes[2,0], vmin=vmin_evapo, vmax=vmax_evapo)
combined_clipped.tmax.sel(time="1981-01-01").plot(ax=axes[2,1], vmin=vmin_tmax, vmax=vmax_tmax)
combined_clipped.tmin.sel(time="1981-01-01").plot(ax=axes[2,2], vmin=vmin_tmin, vmax=vmax_tmin)
combined_clipped.pcp.sel(time="1981-01-01").plot(ax=axes[2,3], vmin=vmin_precip, vmax=vmax_precip)

plt.tight_layout()
plt.suptitle('Prepare datasets: regrid & clip', y=1.03)
plt.savefig(path_figure, bbox_inches='tight', dpi=300)

# save to disk
print("Saving to disk as netCDF ...")
combined_clipped.to_netcdf(path_combined)
