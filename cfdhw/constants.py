from pathlib import Path

import numpy as np
import xarray as xr

_CODE_DIR = Path(__file__).resolve().parent

# reference period used for computing 90th percentile of tmax/tmin for heatwave detection
ref_begin, ref_end = "1981-01-01", "2010-12-31"

# observation period
period_begin, period_end = "1981-01-01", "2015-12-31"

# years of observation period
start_year, end_year = 1981, 2015 
years = np.arange(start_year, end_year + 1)
n_years = len(years)

# we might want to limit our analyis to warm months only
months = np.arange(1, 13)
warm_months = [9, 10, 11, 12, 1, 2, 3, 4]

# the time axis
#time = 

# standard color maps
cmap_hw = 'YlOrRd'    # heatwave: yellow → orange → red
cmap_fd = 'copper'    # flash drought: copper brown
cmap_fd_r = 'copper_r'
cmap_cp = 'BuPu'      # compound events: light blue → purple

# representative line/shading colors (sampled from cmaps)
color_hw = '#E74C3C'   # red
color_fd = '#9E633F'   # copper brown
color_cp = '#8E44AD'   # purple


# cities in different climatological regions
reference_coordinates = {
    'Tumbes': (-80.5, -7), # north coast
    'Cajamarca': (-6.5, -78.5), # north Andes
    'Lima': (-12, -76.5), # central coast
    'Juliaca': (-16, -70), # South Andes, highest region
    'Iquitos': (-4, -74), # Amazon basin
}

def load_mask_peru():
    """Boolean mask for Peru — load on demand to avoid import-time file dependency."""
    ds = xr.open_dataset(_CODE_DIR / "../../derivatives/precip-tmax-tmin-evapo_Peru-masked_1981-2015.nc")
    mask = ~np.isnan(ds.tmax.isel(time=1000))
    ds.close()
    return mask