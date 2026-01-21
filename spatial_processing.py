from joblib import Parallel, delayed
from joblib_progress import joblib_progress
import xarray as xr
import geopandas as gpd

def mask_roi(da, shape_file):
    """
    This function utilizes the geopandas and rioxarray libraries to create a mask for a given set of shape files,
    and returns the dataarray/dataset after clipping.

    :param da: xarray dataarray or dataset
    :param shape_file: .shp file
    :return masked: xarray dataarray or dataset
    """
    # Step 2: Set CRS (Coordinate Reference System) if not already assigned
    da = da.rio.write_crs("EPSG:4326", inplace=True)  # EPSG:4326 = WGS84 (lat/lon)
    # Step 3: Load the shapefile (Altiplano region, for example)
    gdf = gpd.read_file(shape_file)  # Replace with the path to your shapefile
    # Step 4: Reproject shapefile to match the CRS of the DataArray, if necessary
    gdf = gdf.to_crs(da.rio.crs)
    # Step 5: Apply the spatial mask using rioxarray's clip method
    masked = da.rio.clip(gdf.geometry, gdf.crs, drop=True)
    return masked


def aggregate_over_regions(ds, shapefile, region_col="CODIGO"):
    """
    Aggregate dataset over multiple regions for all data variables, returning dataset with region and time dimensions.
    We might want to extend this function to use other aggregate function than mean later.

    :param ds: xarray dataset (or dataarray)
    :param shapefile: .shp file
    :return region_ds: xarray dataset
    """
    def aggregate_one_region(ds, row, region_id):
        # Extract for polygon
        # region_id = str(row[region_col])  # Convert to string for coordinate
        poly = row.geometry

        # Clip the ds to the polygon
        clipped = ds.rio.clip([poly], ds.rio.crs, drop=False)

        # Calculate mean for all variables over spatial dimensions
        ts = clipped.mean(dim=["lon", "lat"], skipna=True)

        # Add region_id as a coordinate
        ts = ts.expand_dims(region=[region_id])
        return ts

    # Make a copy of the original ds
    ds = ds.copy()

    # Make sure the coordinate is the correct one
    ds = ds.rio.write_crs("EPSG:4326")

    # Read shapefile (climatological regions)
    shp = gpd.read_file(shapefile)

    # Ensure CRS matches NetCDF
    if shp.crs != "EPSG:4326":
        shp = shp.to_crs("EPSG:4326")

    # Get region IDs
    region_ids = shp[region_col].values.tolist()

    # Parallelize over regions
    with joblib_progress("Aggregating over climatological regions ...", total=len(shp)):
        results = Parallel(n_jobs=-1)(delayed(aggregate_one_region)(ds, region, region_ids[i]) for i, region in shp.iterrows())

    # Concatenate results along region dimension
    region_ds = xr.concat(results, dim="region")

    return region_ds