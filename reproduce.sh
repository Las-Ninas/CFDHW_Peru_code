#!/usr/bin/env bash
# Reproduce the full CFDHW Peru pipeline.
# Run from the superdataset root (not code/).
set -euo pipefail

# ── 1. Regrid tmax, tmin, evapo onto the RAIN4PE 0.1° grid ──────────────

datalad containers-run \
    -n regridder \
    -m "regrid tmax onto RAIN4PE" \
    -i sourcedata/Precipitation/RAIN4PE_daily_0.1d_1981_2015_v1.0.nc \
    -i sourcedata/Temperature/tmax_daily_1981_2020_010.nc \
    -o derivatives/regridded/precip_1981-2015.nc \
    -o derivatives/regridded/tmax_1981-2015.nc \
    "python code/cfdhw/regrid.py {inputs} {outputs}"

datalad containers-run \
    -n regridder \
    -m "regrid tmin onto RAIN4PE" \
    -i sourcedata/Precipitation/RAIN4PE_daily_0.1d_1981_2015_v1.0.nc \
    -i sourcedata/Temperature/tmin_daily_1981_2020_010.nc \
    -o derivatives/regridded/precip_1981-2015.nc \
    -o derivatives/regridded/tmin_1981-2015.nc \
    "python code/cfdhw/regrid.py {inputs} {outputs}"

datalad containers-run \
    -n regridder \
    -m "regrid evapo onto RAIN4PE" \
    -i sourcedata/Precipitation/RAIN4PE_daily_0.1d_1981_2015_v1.0.nc \
    -i "sourcedata/Evapotranspiration/eo_daily_*.nc" \
    -o derivatives/regridded/precip_1981-2015.nc \
    -o derivatives/regridded/evapo_1981-2015.nc \
    "python code/cfdhw/regrid.py {inputs} {outputs}"

# ── 2. Combine regridded datasets and mask to Peru ───────────────────────

datalad containers-run \
    -n cfdhw \
    -m "combine all regridded datasets and mask with shapefile of Peru" \
    -i "derivatives/regridded/*.nc" \
    -i "sourcedata/shapefiles/PER_adm/PER_adm0.*" \
    -o derivatives/precip-tmax-tmin-evapo_Peru-masked_1981-2015.nc \
    "python code/cfdhw/combine.py {inputs} {outputs}"

# ── 3. Compute SPEI-5 ────────────────────────────────────────────────────

datalad containers-run \
    -n cfdhw \
    -m "compute SPEI-5" \
    -i derivatives/precip-tmax-tmin-evapo_Peru-masked_1981-2015.nc \
    -o derivatives/flash_droughts/spei5.nc \
    "python code/cfdhw/compute_spei.py {inputs} {outputs}"

# ── 4. Detect flash droughts ─────────────────────────────────────────────

datalad containers-run \
    -n cfdhw \
    -m "detect flash droughts" \
    -i derivatives/flash_droughts/spei5.nc \
    -o derivatives/flash_droughts/flash_drought_threshold.nc \
    -o derivatives/flash_droughts/flash_drought_mask.nc \
    -o derivatives/flash_droughts/events_metrics.pkl \
    "python code/cfdhw/detect_flash_drought.py {inputs} {outputs}"

# ── 5. Detect heatwaves ──────────────────────────────────────────────────

datalad containers-run \
    -n cfdhw \
    -m "detect heatwaves" \
    -i derivatives/precip-tmax-tmin-evapo_Peru-masked_1981-2015.nc \
    -o derivatives/heatwaves/heatwave_threshold.nc \
    -o derivatives/heatwaves/heatwave_mask.nc \
    -o derivatives/heatwaves/events_metrics.pkl \
    "python code/cfdhw/detect_heatwaves.py {inputs} {outputs}"

# ── 6. Detect compound events ────────────────────────────────────────────

datalad containers-run \
    -n cfdhw \
    -m "detect compound events" \
    -i derivatives/precip-tmax-tmin-evapo_Peru-masked_1981-2015.nc \
    -i derivatives/flash_droughts/spei5.nc \
    -i derivatives/flash_droughts/flash_drought_mask.nc \
    -i derivatives/flash_droughts/flash_drought_threshold.nc \
    -i derivatives/flash_droughts/events_metrics.pkl \
    -i derivatives/heatwaves/heatwave_mask.nc \
    -i derivatives/heatwaves/heatwave_threshold.nc \
    -i derivatives/heatwaves/events_metrics.pkl \
    -o derivatives/compound_events/compound_events_mask.nc \
    -o derivatives/compound_events/events_metrics.pkl \
    "python code/cfdhw/detect_compound_events.py {inputs} {outputs}"

# ── 7. Generate the micropublication figure ────────────────────────────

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
