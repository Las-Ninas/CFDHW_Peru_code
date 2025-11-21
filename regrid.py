"""
This script will load the following datasets, select common time periods, regrid, clip, and save the resulting dataset
to disk:
- precipitation
- max air temperature
- evapotranspiration

Use datalad to record the provenance for full reproducibility:
1. You need to create a dedicated conda environment from the environment.yaml
2. Activate the environment
3. Run the following command in the bash

datalad run -m "Combine and regrid precip, tmax and evapo datasets." \
    -i "data/*/RAIN4PE*.nc" \
    -i "data/*/tmax*.nc" \
    -i "data/*/eo*.nc" \
    -o "data/regridded_1981-2015.nc" \
    -o "data/gridding.png"
    -o "data/clipping.png"
    "python regrid.py {inputs} {outputs}"
"""

import xarray as xr
import xesmf as xe
import matplotlib.pyplot as plt
import sys
import argparse

parser = argparse.ArgumentParser(description="Combine and regrid precip, tmax and evapo datasets.")
parser.add_argument('inputs', nargs=+, help='-i RAIN4PE*.nc -i tmax*.nc -i eo*.nc)
parser.add_argument('outputs', nargs=1, help="-o regridded_1981-2015.nc")
args = parser.parse_args()
path_precip = args.inputs[0]
path_tmax = args.inputs[1]
path_evapo = args.inputs[2:]
path_output = args.outputs[0]

# load all datasets
precip = xr.open_dataset(path_precip)
tmax = xr.open_dataset(path_tmax)
evapo = xr.open_mfdataset(path_evapo)

# select the target time period
tmax = tmax.sel(time=slice("1981-01-01", "2015-12-31"))

# rename coords name for regridding
precip = precip.rename({'Latitude': 'lat', 'Longitude': 'lon'})
tmax = tmax.rename({'latitude': 'lat', 'longitude': 'lon'})
evapo = evapo.rename({'latitude': 'lat', 'longitude': 'lon'})

# precip is the most sensitive to regridding, so map tmax and evapo onto precip
# create weight files using bilinear method
print("Creating weight files ...")
tmax_regridder = xe.Regridder(tmax, precip, method="bilinear")
evapo_regridder = xe.Regridder(evapo, precip, method="bilinear")

# regrid on tmax
print("Regridding tmax and evapo on preci ...")
tmax_regridded = tmax_regridder(tmax)
evapo_regridded = evapo_regridder(evapo)

# verify
if precip.lat.equals(tmax_regridded.lat) & precip.lon.equals(evapo_regridded.lon):
    print("The coordinates agree after regridding!")
else:
    sys.exit("Oops, the coordinates don't agree after regridding!")

# assemble into a new dataset
data = xr.Dataset(
    {
        "tmax": tmax_regridded.tmax,
        "precip": precip.pcp,
        "evapo": evapo_regridded.eo,
    }
)

fig, axes = plt.subplots(2, 3, figsize=(12,7))
# plot on original grid
evapo.sel(time="1981-01-01").eo.plot(ax=axes[0,0])
tmax.sel(time="1981-01-01").tmax.plot(ax=axes[0,1])
precip.sel(time="1981-01-01").pcp.plot(ax=axes[0,2])
# calculate min and max for plotting
vmin_evapo, vmax_evapo = float(evapo.sel(time="1981-01-01").eo.min().compute()), float(evapo.sel(time="1981-01-01").eo.max().compute())
vmin_tmax, vmax_tmax = tmax.sel(time="1981-01-01").tmax.min(), tmax.sel(time="1981-01-01").tmax.max()
vmin_precip, vmax_precip = precip.sel(time="1981-01-01").pcp.min(), precip.sel(time="1981-01-01").pcp.max()
# plot after regridding
data.sel(time="1981-01-01").tmax.plot(ax=axes[1,1], vmin=vmin_tmax, vmax=vmax_tmax)
data.sel(time="1981-01-01").precip.plot(ax=axes[1,2], vmin=vmin_precip, vmax=vmax_precip)
data.sel(time="1981-01-01").evapo.plot(ax=axes[1,0], vmin=vmin_evapo, vmax=vmax_evapo)
# set aspect ratio to the physical ratio
for ax in axes.ravel():
    ax.axis('equal')
plt.tight_layout()
plt.suptitle('After gridding', y=1.03)
# save plot for inspection
plt.savefig('data/gridding.png', bbox_inches='tight', dpi=300)

# clip all datasets to the common spatial region
spatial_mask = (data.tmax.notnull() & data.etp.notnull() & data.precip.notnull())
data_clipped = data.where(spatial_mask, drop=True)

# plot for inspection
fig, axes = plt.subplots(2, 3, figsize=(12,7))
# plot on original grid
evapo.sel(time="1981-01-01").eo.plot(ax=axes[0,0])
tmax.sel(time="1981-01-01").tmax.plot(ax=axes[0,1])
precip.sel(time="1981-01-01").pcp.plot(ax=axes[0,2])
# calculate min and max for plotting
vmin_evapo, vmax_evapo = float(evapo.sel(time="1981-01-01").eo.min().compute()), float(evapo.sel(time="1981-01-01").eo.max().compute())
vmin_tmax, vmax_tmax = tmax.sel(time="1981-01-01").tmax.min(), tmax.sel(time="1981-01-01").tmax.max()
vmin_precip, vmax_precip = precip.sel(time="1981-01-01").pcp.min(), precip.sel(time="1981-01-01").pcp.max()
# plot after regridding
data_clipped.sel(time="1981-01-01").tmax.plot(ax=axes[1,1], vmin=vmin_tmax, vmax=vmax_tmax)
data_clipped.sel(time="1981-01-01").precip.plot(ax=axes[1,2], vmin=vmin_precip, vmax=vmax_precip)
data_clipped.sel(time="1981-01-01").evapo.plot(ax=axes[1,0], vmin=vmin_evapo, vmax=vmax_evapo)
# set aspect ratio to the physical ratio
for ax in axes.ravel():
    ax.axis('equal')
plt.tight_layout()
plt.suptitle('After clipping', y=1.03)
# save plot for inspection
plt.savefig('data/clipping.png', bbox_inches='tight', dpi=300)

# save to disk
print("Saving to disk as netCDF ...")
data_clipped.to_netcdf(path_output)