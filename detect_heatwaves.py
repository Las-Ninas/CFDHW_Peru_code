"""
Detect heatwaves from tmax/tmin using 90th percentile thresholds on
5-day moving averages with minimum 3-day duration.

Usage:

datalad run \
    -m "detect heatwaves" \
    -i derivatives/precip-tmax-tmin-evapo_Peru-masked_1981-2015.nc \
    -o derivatives/heatwaves/heatwave_threshold.nc \
    -o derivatives/heatwaves/heatwave_mask.nc \
    -o derivatives/heatwaves/events_dataframe.pkl \
    -o derivatives/heatwaves/alternative-thresholds \
    "python code/detect_heatwaves.py {inputs} {outputs}"
"""

import argparse
import xarray as xr
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from joblib_progress import joblib_progress
from constants import *


def detect_heatwave_1d(timeseries):
    """
    This function returns NaN values for a timeseries that contains only NaN values.
    """
    # Convert to float array to properly handle NaN
    timeseries = np.asarray(timeseries, dtype=float)

    # Check if this entire pixel is invalid (all NaN)
    if np.all(np.isnan(timeseries)):
        return np.full_like(timeseries, np.nan, dtype=float)

    # Create output array initialized with 0.0
    heatwave_mask = np.zeros_like(timeseries, dtype=float)

    # Create boolean mask: True where arr is True AND not NaN
    valid_heatwave_mask = (~np.isnan(timeseries)) & (timeseries > 0.5)

    # Apply the detection criteria
    duration = 0
    for i in range(len(valid_heatwave_mask)):
        if valid_heatwave_mask[i]:
            duration += 1
        else:
            if duration >= 3:
                heatwave_mask[i - duration:i] = 1.0
            duration = 0

    if duration >= 3:
        heatwave_mask[len(valid_heatwave_mask) - duration:] = 1.0

    return heatwave_mask


def detect_heatwave(ds, th):
    """
    This function also return NaN values for invalid coordinates.
    """
    # Create boolean mask properly handling NaN
    tmax_condition = ds['tmax'] > th['tmax']
    tmin_condition = ds['tmin'] > th['tmin']

    # Combine conditions - this will preserve NaN where both are NaN
    hw_bool = xr.full_like(ds['tmax'], np.nan, dtype=float)
    mask_valid = ds['tmax'].notnull() & ds['tmin'].notnull()
    hw_bool = xr.where(
        mask_valid,
        (ds['tmax'] > th['tmax']) & (ds['tmin'] > th['tmin']),
        np.nan
    )

    # Calculated 3d mask
    heatwave_mask = xr.apply_ufunc(
        detect_heatwave_1d,
        hw_bool,
        input_core_dims=[["time"]],
        output_core_dims=[["time"]],
        vectorize=True,
        output_dtypes=[float],
        dask="parallelized",
        dataset_fill_value=np.nan,
        join='exact'
    ).rename('heatwave')

    return heatwave_mask


def collect_events(event_series):
    events = {}
    if event_series.sum()>3:
        start_dates = event_series['time'][1:][event_series.diff(dim='time') == 1]
        end_dates = event_series['time'][1:][event_series.diff(dim='time') == -1]
        if end_dates[0] < start_dates[0]:
            start_dates =  np.append(event_series['time'][0], start_dates)
        if end_dates[-1] < start_dates[-1]:
            end_dates = np.append(end_dates, event_series['time'][-1])
        duration = [int((end_dates[i] - start_dates[i]) / np.timedelta64(1, 'D')) for i in range(len(start_dates))]
        #for t in hw_masks['time']:
        events['start_dates'] = start_dates
        events['end_dates'] = end_dates
        events['duration'] = duration
    return events

def main():
    parser = argparse.ArgumentParser(description="Detect heatwaves using either 5d running average or none, all months or only warm months.")
    parser.add_argument('inputs', nargs=1, help='-i prec-tmax-tmin-evapo_Peru-masked_1981-2015.nc')
    parser.add_argument('outputs', nargs=4, help="-o threshold.nc -o mask.nc -o events_dataframe.pkl -o alternative-thresholds/")
    args = parser.parse_args()

    # inputs
    path_data = args.inputs[0] #"../derivatives/prec-tmax-tmin-evapo_Peru-masked_1981-2015.nc"

    # outputs
    path_heatwave_threshold = args.outputs[0] # '../derivatives/heatwaves/heatwave_threshold.nc'
    path_heatwave_mask = args.outputs[1] # "../derivatives/heatwaves/heatwave_mask.nc"
    path_events_dataframe = args.outputs[2] # "../derivatives/heatwaves/events_dataframe.pkl"
    threshold_dir = args.outputs[3] # "../derivatives/heatwaves/alternative-thresholds"

    # 1. LOAD DATA and mask for Peru
    temp = xr.open_dataset(path_data)
    temp = temp[["tmax","tmin"]]


    # select reference period
    ref = temp.sel(time=slice(ref_begin, ref_end))
    # select warm months inside reference period
    ref_warm = ref.where(ref['time.month'].isin(warm_months), drop=True)

    # 2.a COMPUTE 5-DAY MOVING AVERAGE for reference period
    print("Computing 5-day moving average for the reference period ...")
    ref_chunked = ref.chunk({"time": 1000})  # Process ~1000 time steps at once
    ref_5d_chunked = ref_chunked.rolling(time=5, center=True).mean()
    ref_5d = ref_5d_chunked.compute()

    # 2.b COMPUTE 5-DAY MOVING AVERAGE for total period
    temp_chunked = temp.chunk({"time": 1000})  # Process ~1000 time steps at once
    temp_5d_chunked = temp_chunked.rolling(time=5, center=True).mean()
    temp_5d = temp_5d_chunked.compute()

    #2.c. Select warm months of smoothed temp in ref period
    ref_5d_warm = ref_5d.where(ref_5d['time.month'].isin(warm_months), drop=True)

    # 3. COMPUTE 90th PERCENTILE THRESHOLD (CLIMATOLOGY)
    print("Calculating the thresholds ...")
    # Option A: based on the entire period, daily values
    threshold_1d_all = ref.quantile(0.90, dim="time")

    # Option B: based on the entire period, pentad values
    threshold_5d_all = ref_5d.quantile(0.90, dim="time")

    # Option C: based on warm months only, daily values
    threshold_1d_warm = ref_warm.quantile(0.90, dim="time")

    # Option D: based on warm months only, pentad values
    threshold_5d_warm = ref_5d_warm.quantile(0.90, dim="time")

    # 4. IDENTIFY HEATWAVE DAYS
    print("Computing the boolean masks for each threshold ...")
    thresholds = [threshold_1d_all, threshold_1d_warm, threshold_5d_all, threshold_5d_warm]
    temp_list = [temp, temp, temp_5d, temp_5d]
    labels = ['threshold_1d_all', 'threshold_1d_warm', 'threshold_5d_all', 'threshold_5d_warm']

    hw_masks = []

    for i in range(len(thresholds)):
        print(f"Detecting heatwaves for {labels[i]} ...")
        hw_masks.append(
            detect_heatwave(temp_list[i], thresholds[i])
        )

    # save if needed
    print("Saving the boolean masks to disk ...")
    filenames = ['hw_mask_th_1d_all.nc', 'hw_mask_th_1d_warm.nc', 'hw_mask_th_5d_all.nc', 'hw_mask_th_5d_warm.nc']
    for hw_mask, name in zip(hw_masks, filenames):
        hw_mask.transpose('time', 'lat', 'lon').to_netcdf(f"{threshold_dir}/{name}")

    for th, name in zip(thresholds, labels):
        th.to_netcdf(f"{threshold_dir}/{name}")

    # save the hw_mask_th_5d_all.nc as heatwave_mask.nc as well (that's the winner!)
    print("Saving the boolean mask calculated using 5-day moving average and all months as THE mask ...")
    hw_mask = hw_masks[2].transpose('time', 'lat', 'lon')
    hw_mask.to_netcdf(path_heatwave_mask)
    threshold_5d_all.to_netcdf(path_heatwave_threshold)

    # collecting metadata of heatwaves in a parallelized fashion
    with joblib_progress("Collecting events...", total=len(hw_mask.lat) * len(hw_mask.lon)):
        results = Parallel(n_jobs=-1)(delayed(collect_events)(hw_mask.sel(lat = lat, lon = lon))
                                      for lat in hw_mask['lat'] for lon in hw_mask['lon'])
    coordinates = [(lat, lon) for lat in hw_mask['lat'].values for lon in hw_mask['lon'].values]
    # store only coordinates having values and ignore if there are no values
    hw_events = {coordinates[i]: results[i] for i in range (len(coordinates)) if results[i]!= {}}

    # build events dataframe with peak_date (time of max tmax during each event)
    print("Building events dataframe ...")
    records = []
    for (lat, lon), events in hw_events.items():
        tmax_pixel = temp.tmax.sel(lat=lat, lon=lon, method='nearest')
        for j in range(len(events['start_dates'])):
            sd = events['start_dates'][j]
            ed = events['end_dates'][j]
            tmax_event = tmax_pixel.sel(time=slice(sd, ed))
            peak_date = tmax_event.time[tmax_event.argmax()].values
            records.append({
                'lat': float(lat),
                'lon': float(lon),
                'start_date': pd.Timestamp(sd),
                'peak_date': pd.Timestamp(peak_date),
                'end_date': pd.Timestamp(ed),
            })
    df_events = pd.DataFrame(records)

    # save as pickle
    print("Saving events dataframe ...")
    df_events.to_pickle(path_events_dataframe)

if __name__ == "__main__":
    main()