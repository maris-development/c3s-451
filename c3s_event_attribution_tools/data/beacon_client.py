import beacon_api
import geopandas as gpd
import pandas as pd
import xarray as xr
import os
from datetime import datetime, timedelta
from hashlib import sha256
from typing import Callable
from .variable import Variable
from ..utils import Utils
from ..constants import DEFAULT_CACHE_DIRECTORY, BEACON_CACHE_MIN_AGE_DAYS

# Import iris only on supported platforms
if __import__('sys').platform in ['linux']:
    import iris # type: ignore

class BeaconClient():
    def __init__(self, beacon_cache_url: str, beacon_token: str | None = None, cache_directory: str | None = None) -> None:
        """
        Initialize the BeaconClient with connection details for the Beacon API.

        This constructor sets up the internal beacon client using a specific
        cache URL and an optional authentication token.

        Parameters:
            beacon_cache_url (str):
                The base URL for the Beacon cache service.
            beacon_token (str | None):
                An optional JSON Web Token (JWT) for authenticated access to
                the Beacon API. Default is None.
            cache_directory (str | None):
                Directory for the local file cache of query results.
                Default is ./cache relative to the working directory.
        """
        self.beacon_cache_url = beacon_cache_url
        self.beacon_token = beacon_token
        self.cache_directory = cache_directory if cache_directory else DEFAULT_CACHE_DIRECTORY

        self.beacon_client = beacon_api.Client(
            url=self.beacon_cache_url,
            jwt_token=self.beacon_token
        )

    def _cached_xr(self, key: tuple, time_range: tuple[datetime, datetime], fetch: Callable[[], xr.Dataset]) -> xr.Dataset:
        """
        Return a query result from the local file cache, or run the query and store its result.

        Parameters:
            key (tuple):
                Values that identify the query, such as table, variable, bbox and levels.
            time_range (tuple[datetime, datetime]):
                The (start_date, end_date) of the query.
            fetch (Callable[[], xr.Dataset]):
                Function that runs the query against Beacon.

        Returns:
            xr.Dataset: The query result, loaded into memory.
        """
        min_age = pd.Timestamp.now() - pd.Timedelta(days=BEACON_CACHE_MIN_AGE_DAYS)
        if pd.Timestamp(time_range[1]) > min_age:
            return Utils.repair_time_units(fetch())

        full_key = (self.beacon_cache_url, *key, pd.Timestamp(time_range[0]).isoformat(), pd.Timestamp(time_range[1]).isoformat())
        key_hash = sha256(repr(full_key).encode('utf-8')).hexdigest()
        file_path = os.path.join(self.cache_directory, f"beacon_request_{key_hash}.nc")

        if Utils.is_valid_data_file(file_path):
            Utils.print("Using locally cached data from Beacon.")
            return Utils.repair_time_units(xr.load_dataset(file_path))

        ds = Utils.repair_time_units(fetch())
        if ds.sizes.get('valid_time', 0) == 0:
            return ds

        part_file_path = file_path + ".part"
        try:
            os.makedirs(self.cache_directory, exist_ok=True)
            ds.to_netcdf(part_file_path)
            # Only a complete write gets the cache name; a failed one stays a .part file.
            os.replace(part_file_path, file_path)
        except Exception as e:
            Utils.print(f"Could not store Beacon data in the local cache: {e}")
        return ds

    def fetch_from_era5_daily_single_levels_query(self, bbox: tuple[float,float,float,float], time_range: tuple[datetime,datetime], variable: Variable.ERA5DailySingleLevel) -> beacon_api.JSONQuery:
        """
        Create a query to fetch data from the ERA5 Daily Zarr dataset in Beacon Cache.

        This method constructs a structured JSON query for the Beacon API, selecting 
        spatial and temporal columns alongside the requested variable. It applies 
        spatial filtering via a bounding box and temporal filtering via the 
        provided time range.

        Parameters:
            bbox (tuple[float, float, float, float]):
                Bounding box coordinates as (min_longitude, min_latitude, max_longitude, max_latitude).
            time_range (tuple[datetime, datetime]):
                A tuple containing the (start_date, end_date) for the data query.
            variable (str):
                The variable name to fetch. Available options include: 
                't2m', 't2m_max', 't2m_tmin', and 'total_precipitation'.

        Returns:
            beacon_api.JSONQuery: A configured query object ready to be executed 
            against the Beacon Cache.
        """

        era5_table = self.beacon_client.list_tables()['daily_single_levels']
        query = (era5_table.query()
                 .add_select_column('longitude')
                 .add_select_column('latitude')
                 .add_select_column('valid_time')
                 .add_select_column(variable.beacon_name(), variable.beacon_alias())
                 .add_bbox_filter('longitude','latitude', bbox)
                 .add_range_filter('valid_time', gt_eq=time_range[0], lt_eq=time_range[1]))

        return query

    def fetch_from_era5_daily_single_levels_xr(self, bbox: tuple[float,float,float,float], time_range: tuple[datetime,datetime], variable: Variable.ERA5DailySingleLevel) -> xr.Dataset:
        """
        Fetch data from the ERA5 Daily Zarr dataset in Beacon Cache as an xarray Dataset.

        This method executes a Beacon API query for the specified variable and 
        geographic area, converting the resulting data into a multi-dimensional 
        xarray Dataset with longitude, latitude, and time as dimensions.

        Parameters:
            bbox (tuple[float, float, float, float]):
                Bounding box coordinates as (min_longitude, min_latitude, max_longitude, max_latitude).
            time_range (tuple[datetime, datetime]):
                A tuple containing the (start_date, end_date) for the data request.
            variable (str):
                The variable name to fetch. Available options include: 
                't2m', 't2m_max', 't2m_tmin', and 'total_precipitation'.

        Returns:
            xr.Dataset: An xarray Dataset containing the fetched data organized 
            by spatial and temporal dimensions.
        """

        def fetch() -> xr.Dataset:
            query = self.fetch_from_era5_daily_single_levels_query(bbox, time_range, variable)

            ds = query.to_xarray_dataset(dimension_columns=['valid_time','latitude','longitude'], force=True)

            # wrap longitude to -180 to 180
            return ds.assign_coords(
                longitude=((ds.longitude + 180) % 360) - 180
            ).sortby("longitude")

        key = ('daily_single_levels', variable.beacon_name(), variable.beacon_alias(), tuple(bbox))
        return self._cached_xr(key, time_range, fetch)

    def fetch_from_era5_daily_single_levels_gpd(self, bbox: tuple[float,float,float,float], time_range: tuple[datetime,datetime], variable: Variable.ERA5DailySingleLevel) -> gpd.GeoDataFrame:
        """
        Fetch data from the ERA5 Daily Zarr dataset in Beacon Cache as a GeoDataFrame.

        This method executes a Beacon API query, converts the resulting tabular
        data into a pandas DataFrame, and then constructs a GeoDataFrame by
        generating point geometries from the longitude and latitude coordinates.

        Parameters:
            bbox (tuple[float, float, float, float]):
                Bounding box coordinates as (min_longitude, min_latitude, max_longitude, max_latitude).
            time_range (tuple[datetime, datetime]):
                A tuple containing the (start_date, end_date) for the data request.
            variable (str):
                The variable name to fetch. Available options include: 
                't2m', 't2m_max', 't2m_tmin', and 'total_precipitation'.

        Returns:
            gpd.GeoDataFrame: A GeoDataFrame containing the fetched data with 
            spatial point geometries and temporal information.
        """
        query = self.fetch_from_era5_daily_single_levels_query(bbox, time_range, variable)

        df = query.to_pandas_dataframe()
        
        if df.empty:
            return gpd.GeoDataFrame(columns=['longitude', 'latitude', 'valid_time', variable], geometry=gpd.points_from_xy([], []), crs='EPSG:4326')
        # Wrap longitude to -180 to 180
        df['longitude'] = ((df['longitude'] + 180) % 360) - 180
        return gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df.longitude, df.latitude), crs='EPSG:4326')

    def fetch_from_era5_daily_pressure_levels_gpd(self, bbox: tuple[float,float,float,float], time_range: tuple[datetime,datetime], variable: str, levels: list[int]) -> gpd.GeoDataFrame:
        era5_pressure_levels_table = self.beacon_client.list_tables()['daily_pressure_levels']
        
        query = (era5_pressure_levels_table.query()
                .add_select_column('longitude')
                .add_select_column('latitude')
                .add_select_column('pressure_level')
                .add_select_column('valid_time')
                .add_select_column(variable)
                .add_bbox_filter('longitude','latitude', bbox)
                .add_range_filter('valid_time', gt_eq=time_range[0], lt_eq=time_range[1]))
        
        df = query.to_pandas_dataframe()
        if df.empty:
            return gpd.GeoDataFrame(columns=['longitude', 'latitude', 'valid_time', variable, 'pressure_level'], geometry=gpd.points_from_xy([], []), crs='EPSG:4326')
        # Wrap longitude to -180 to 180
        df['longitude'] = ((df['longitude'] + 180) % 360) - 180
        return gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df.longitude, df.latitude), crs='EPSG:4326')
    
    def fetch_from_era5_daily_pressure_levels_xr(self, bbox: tuple[float,float,float,float], time_range: tuple[datetime,datetime], variable: str, levels: list[int]) -> xr.Dataset:
        def fetch() -> xr.Dataset:
            era5_pressure_levels_table = self.beacon_client.list_tables()['daily_pressure_levels']

            query = (era5_pressure_levels_table.query()
                    .add_select_column('longitude')
                    .add_select_column('latitude')
                    .add_select_column('pressure_level')
                    .add_select_column('valid_time')
                    .add_select_column(variable)
                    .add_bbox_filter('longitude','latitude', bbox)
                    .add_range_filter('valid_time', gt_eq=time_range[0], lt_eq=time_range[1]))

            ds = query.to_xarray_dataset(dimension_columns=['valid_time','latitude','longitude','pressure_level'], force=True)

            # wrap longitude to -180 to 180
            return ds.assign_coords(
                longitude=((ds.longitude + 180) % 360) - 180
            ).sortby("longitude")

        key = ('daily_pressure_levels', variable, tuple(bbox), tuple(levels))
        return self._cached_xr(key, time_range, fetch)