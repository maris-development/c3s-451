from datetime import datetime, timedelta
from pathlib import Path
from collections import defaultdict
import pandas as pd
import geopandas as gpd
from typing import Tuple, Union, Literal, cast
import numpy as np
import dask
from .data import conversions
from .utils import Utils
import rasterio
from shapely.geometry import Polygon, shape
import xarray as xr
from shapely import contains_xy
import re
import regionmask
from scipy.stats import chi2
from rpy2.robjects import r


class Process:

    @staticmethod
    def calculate_anomaly(
        event_gdf: gpd.GeoDataFrame, 
        mean_climatology_gdf: gpd.GeoDataFrame,
        value_col: str, 
        calcation: Literal["absolute", "relative"], 
        datetime_col: str = "valid_time"
    ):
        '''
        Calculate anomalies by subtracting/dividing event data from climatology means.

        Parameters:
            event_gdf (GeoDataFrame, required):
                Event data with same structure as climatology.
            mean_climatology_gdf (GeoDataFrame, required):
                Mean climatology.
            value_col (str, required):
                Column with numeric values to adjust.
            calcation (Literal["absolute", "relative"], required):
                Operation: "absolute", subtracts the mean from the value, or "relative", divides the difference by the mean.
            datetime_col (str, optional):
                Column with datetimes.


        Returns:
            data (GeoDataFrame):
                Same structure as input with anomaly values in value_col.
        '''
        event_gdf = event_gdf.copy()
        mean_climatology_gdf = mean_climatology_gdf.copy()

        # Ensure datetime is aligned
        event_gdf[datetime_col] = pd.to_datetime(event_gdf[datetime_col])
        mean_climatology_gdf[datetime_col] = pd.to_datetime(mean_climatology_gdf[datetime_col])

        # Merge on time + location
        merged = event_gdf.merge(
            mean_climatology_gdf[[ "longitude", "latitude", "geometry", datetime_col, value_col ]],
            on=["longitude", "latitude", "geometry", datetime_col],
            suffixes=("", "_mean")
        )

        # Apply calculation
        if calcation == "absolute":
            merged[value_col] = merged[value_col] - merged[f"{value_col}_mean"]
        elif calcation == "relative":
            merged[value_col] = (merged[value_col] - merged[f"{value_col}_mean"]) / merged[f"{value_col}_mean"]
        else:
            raise ValueError("calcation must be 'absolute' or 'relative'")

        # Drop helper column
        merged.drop(columns=[f"{value_col}_mean"], inplace=True)

        return gpd.GeoDataFrame(merged, geometry="geometry", crs=event_gdf.crs)




    @staticmethod
    def calculate_rolling_n_days(
        gdf: Union[pd.DataFrame, gpd.GeoDataFrame],
        value_col: str,
        padding: int,
        centering: bool = False,
        datetime_col: str = "valid_time",
        method: Literal["sum", "mean", "std", "quantile"] = "mean",
        quantile: float = 0.9,
        group_by: None|list[str] = None
    ) -> pd.DataFrame|gpd.GeoDataFrame:
        '''
        Compute rolling n-day statistics (sum, mean, std, quantile) for each point
        or globally.

        Parameters:
            gdf (GeoDataFrame | DataFrame, required):
                Input data.
            value_col (str, required):
                Column to roll (e.g. 't2m', 'tp').
            padding (int, required):
                Window size in days.
            centering (bool, optional):
                Center the window.
            datetime_col (str, optional):
                Column with datetimes.
            method (Literal["sum", "mean", "std", "quantile"], optional):
                Rolling aggregation method.
            quantile (float, optional):
                Quantile to compute if method="quantile".
            group_by (list[str], optional):
                Columns to group by before rolling. If None, roll globally.

        Returns:
            DataFrame | GeoDataFrame:
                Same as input, with rolled values in `value_col`.
        '''

        if padding <= 1:
            return gdf

        gdf = gdf.copy()
        gdf[datetime_col] = pd.to_datetime(gdf[datetime_col])

        gdf = gdf[~((gdf[datetime_col].dt.month == 2) & (gdf[datetime_col].dt.day == 29))]

        if group_by is None:
            group_by = []  # roll globally
            
        result = pd.DataFrame()  # Initialize empty DataFrame to store results

        def apply_roll(group):
            roller = group.set_index(datetime_col)[value_col].rolling(
                window=padding, min_periods=padding, center=centering
            )
            if method == "sum":
                rolled = roller.sum()
            elif method == "mean":
                rolled = roller.mean()
            elif method == "std":
                rolled = roller.std()
            elif method == "quantile":
                rolled = roller.quantile(quantile)
            else:
                raise ValueError(f"Unsupported method: {method}")

            group[value_col] = rolled.values
            
            return group

        if group_by:
            # rolling separately for each group (e.g. per lat/lon/geometry)
            result = gdf.groupby(group_by, group_keys=False).apply(apply_roll)
            
        else:
            # single global time series
            roller = gdf.set_index(datetime_col)[value_col].rolling(
                window=padding, min_periods=padding, center=centering
            )
            if method == "sum":
                rolled = roller.sum()
            elif method == "mean":
                rolled = roller.mean()
            elif method == "std":
                rolled = roller.std()
            elif method == "quantile":
                rolled = roller.quantile(quantile)
            else:
                raise ValueError(f"Unsupported method: {method}")

            result = rolled.reset_index()  # only datetime + value

        # preserve GeoDataFrame type if input was GeoDataFrame
        if isinstance(gdf, gpd.GeoDataFrame):
            return gpd.GeoDataFrame(result, geometry="geometry", crs=gdf.crs)
        
        return cast(pd.DataFrame, result)


    @staticmethod
    def calculate_rolling_window(
        gdf: Union[pd.DataFrame, gpd.GeoDataFrame],
        value_col: str,
        window: int,
        centering: bool = False,
        datetime_col: str = "valid_time",
        method: Literal["sum", "mean", "std", "quantile", "dispersion"] = "mean",
        quantile: float = 0.9,
        group_by: None|list[str] = None,
        min_periods: int|None = 1,
        remove_leap_days: bool = False,
        ci: float = 0
    ):
        '''
        Compute rolling statistics (sum, mean, std, quantile) over a fixed-size window.
        Assumes datetime_col is already at the desired temporal resolution (days, months, or years).

        Parameters:
            gdf (pd.DataFrame | gpd.GeoDataFrame, required):
                DataFrame or GeoDataFrame
            value_col (str, required):
                Name of the column to roll
            window (int, required):
                Size of the rolling window
            centering (bool, optional):
                If True, window is centered on each point.
            datetime_col (str, optional):
                Name of the datetime column
            method (Literal["sum", "mean", "std", "quantile", "dispersion"], optional):
                Rolling aggregation method
            quantile (float, optional):
                For quantile method
            group_by (list[str] | None, optional):
                Columns to group by before rolling, if None rolls globally
            min_periods (int | None, optional):
                Minimum number of observations in window required to have a value
            remove_leap_days (bool, optional):
                If True, removes Feb 29 from the data before rolling
            ci (float, optional):
                Confidence interval (0-1) for std and dispersion methods, set > 0 to calculate recommended 0.95

        Returns:
            gdf (pd.DataFrame | gpd.GeoDataFrame):
                Same as input, with rolled values in `value_col`.
        
        '''

        if window <= 1:
            return gdf

        gdf = gdf.copy()

        if remove_leap_days:
            # Ensure datetime_col is datetime (should already be if user promised so)
            gdf[datetime_col] = pd.to_datetime(gdf[datetime_col])

            # Drop Feb 29 for yearly data consistency (optional)
            gdf = gdf[~((gdf[datetime_col].dt.month == 2) & (gdf[datetime_col].dt.day == 29))]

        if group_by is None:
            group_by = []

        def apply_roll(group):
            group = group.sort_values(datetime_col)
            roller = group[value_col].rolling(window=window, min_periods=min_periods, center=centering)

            match method:
                case "sum":
                    rolled = roller.sum()
                case "mean":
                    rolled = roller.mean()
                case "std":
                    rolled = roller.std()
                case "quantile":
                    rolled = roller.quantile(quantile)
                case "dispersion":
                    rolled = roller.std() / roller.mean()
                case _:
                    raise ValueError(f"Unsupported method: {method}")

            group[value_col] = rolled

            if ci > 0 and method in ("std", "dispersion"):
                n = roller.count().reset_index(drop=True)
                alpha = 1 - ci
                var = roller.var().reset_index(drop=True)

                chi2_lower = chi2.ppf(1 - alpha / 2, n - 1)
                chi2_upper = chi2.ppf(alpha / 2, n - 1)
                std_lower = np.sqrt((n - 1) * var / chi2_lower)
                std_upper = np.sqrt((n - 1) * var / chi2_upper)

                if method == "std":
                    group[f"{value_col}_ci_lower"] = std_lower
                    group[f"{value_col}_ci_upper"] = std_upper

                elif method == "dispersion":
                    mean_vals = roller.mean().reset_index(drop=True)
                    mean_vals = mean_vals.replace(0, np.nan)
                    group[f"{value_col}_ci_lower"] = std_lower / mean_vals
                    group[f"{value_col}_ci_upper"] = std_upper / mean_vals

            return group

        if group_by:
            result = gdf.groupby(group_by, group_keys=False).apply(apply_roll)
        else:
            result = apply_roll(gdf)

        # Preserve GeoDataFrame type if input was one
        if isinstance(gdf, gpd.GeoDataFrame):
            return gpd.GeoDataFrame(result, geometry="geometry", crs=gdf.crs)
        return result

    @staticmethod
    def weighted_values(df:gpd.GeoDataFrame|pd.DataFrame|xr.DataArray|xr.Dataset, value_col:None|str, lat_col:str='latitude'
                        ) -> gpd.GeoDataFrame|xr.DataArray:
        
        '''
        Calculates the weights for the values based on latitude

        Parameters:
            df (gpd.GeoDataFrame|pd.DataFrame|xr.DataArray|xr.Dataset):
                Dataframe
            value_col (str):
                Value column needed for 2D dataframes, can be whatever for 3D dataframes
            lat_col (str):
                Name for the latitude column/coordinate

        Returns:
            gpd.GeoDataFrame|pd.DataFrame|xr.core.weighted.Weighted:
                2D arrays return df with a new column 'value_col'+'_weighted'. xarray input only returns the calculated weights

        Raises:
            TypeError:
                If an invalid data type is provided
        '''

        # weights = np.cos(np.deg2rad(df[lat_col]))

        if isinstance(df, (xr.DataArray, xr.Dataset)):
            if lat_col not in df.coords:
                raise ValueError(f"Latitude coordinate '{lat_col}' not found")
            
            Utils.print ("Calculating weights for xarray DataArray/Dataset...")
            
            weights = xr.DataArray(np.cos(np.deg2rad(df[lat_col])), dims=lat_col)

            return weights
            # return df[value_col].weighted(weights)
        
        if isinstance(df, (gpd.GeoDataFrame)):
            if value_col not in df.columns:
                raise ValueError(f"Column '{value_col}' not found")
            if lat_col not in df.columns:
                raise ValueError(f"Latitude coordinate '{lat_col}' not found")

            Utils.print ("Calculating weights for GeoDataFrame...")
            
            weights = np.cos(np.deg2rad(df[lat_col]))

            df = df.copy()

            # # maybe remove this col from the output
            # out_col = f"{value_col}_weighted"
            # df[out_col] = df[value_col] * weights


            df["_weights"] = weights

            return df

        raise TypeError(
            "weighted_values expects a GeoDataFrame, DataFrame, "
            "xarray DataArray, or xarray Dataset"
            )
    
    @staticmethod
    def calculate_mean(gdf: gpd.GeoDataFrame|xr.DataArray|xr.Dataset, value_col: str, groupby_col: str|list[str]) -> gpd.GeoDataFrame|pd.DataFrame|xr.DataArray|xr.Dataset:

        '''
        Calculate mean values grouped by specified columns.

        Parameters:
            gdf (gpd.GeoDataFrame | xr.DataArray | xr.Dataset, required):
                Input data.
            value_col (str, required):
                Column with numeric values (for GeoDataFrame).
            groupby_col (str | list[str], required):
                Column(s) to group by.
            
        Returns:
            gpd.GeoDataFrame | xr.DataArray:
                Mean values grouped by specified columns.
        
        Raises:
            TypeError:
                If input type is unsupported.
        '''

        # this line doesnt work because groupby cant be used on a weighted dataframe
        if isinstance(gdf, (xr.DataArray, xr.Dataset)):
            return (gdf.groupby(groupby_col).mean(dim=('latitude', 'longitude')))

        if isinstance(gdf, (gpd.GeoDataFrame, pd.DataFrame)):
            if '_weights' in gdf.columns:
                # Weighted mean
                gdf_result = gdf.groupby(groupby_col).apply(
                    lambda x: (x[value_col] * x["_weights"]).sum() / x["_weights"].sum()
                ).reset_index(name=value_col)
                # .rename(value_col).reset_index()

            else:
                # Unweighted mean
                gdf_result = gdf.groupby(groupby_col)[value_col].mean().reset_index()

            is_spatial = 'longitude' in groupby_col and 'latitude' in groupby_col and 'geometry' in groupby_col
            crs = gdf.crs if is_spatial else None

            if is_spatial:
                # Recreate geometry if needed
                gdf_result = gpd.GeoDataFrame(
                    gdf_result, 
                    geometry=gpd.points_from_xy(gdf_result.longitude, gdf_result.latitude), 
                    crs=crs
                )

            return gdf_result
        
        #else
        raise TypeError(
            "weighted_values expects a GeoDataFrame, DataFrame, "
            "xarray DataArray, or xarray Dataset"
            )


    @staticmethod
    def calculate_max(gdf:gpd.GeoDataFrame, value_col:str, datetime_col:str, groupby_col:str) -> gpd.GeoDataFrame:
        '''
        Calculate maximum values grouped by specified column.

        Parameters:
            gdf (gpd.GeoDataFrame, required):
                Input data.
            value_col (str, required):
                Column with numeric values.
            datetime_col (str, required):
                Column with datetimes.
            groupby_col (str, required):
                Column to group by.

        Returns:
            gpd.GeoDataFrame:
                Maximum values grouped by specified column.
        '''

        return (
            gdf.loc[gdf.groupby(groupby_col)[value_col].idxmax(), [groupby_col, datetime_col, value_col]]
            .reset_index(drop=True)
        )

    @staticmethod
    def calculate_min(gdf:gpd.GeoDataFrame, value_col:str, datetime_col:str, groupby_col:str) -> gpd.GeoDataFrame:
        '''
        Calculate minimum values grouped by specified column.
        Parameters:
            gdf (gpd.GeoDataFrame, required):
                Input data.
            value_col (str, required):
                Column with numeric values.
            datetime_col (str, required):
                Column with datetimes.
            groupby_col (str, required):
                Column to group by.

        Returns:
            gpd.GeoDataFrame:
                Minimum values grouped by specified column.
        '''

        return gdf.loc[gdf.groupby(groupby_col)[value_col].idxmin(), [groupby_col, datetime_col, value_col]].reset_index(drop=True)

    @staticmethod
    def calculate_yearly_value(gdf:gpd.GeoDataFrame, value_col:str, datetime_col:str,
                               yearly_value:str, month_range:tuple[int, int]|None=None,
                               padding:int=0, method:Literal["sum", "mean", "std", "quantile"]='mean') -> Tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
        '''
        Calculate yearly values (mean, max, min) from daily data with optional rolling window and month subsetting.
 
        Parameters:
            gdf (gpd.GeoDataFrame, required):
                Input data with daily values.
            value_col (str, required):
                Column with numeric values.
            datetime_col (str, required):
                Column with datetimes.
            yearly_value (str, required):
                Yearly statistic to compute: 'mean', 'max', or 'min'.
            month_range (tuple[int, int] | None, optional):
                Month range (start_month, end_month) to subset data before calculation.
                If None, uses all months.
            padding (int, optional):
                Days for rolling window (default: 0, no rolling).
            method (str, optional):
                Rolling method: 'mean', 'sum', 'std', or 'quantile' (default: 'mean').
        Returns:
            data (gpd.GeoDataFrame):
                Yearly values as specified by `yearly_value`.
 
        Raises:
            ValueError:
                If `yearly_value` is not 'mean', 'max', or 'min'.
        '''
 
        # calculate running mean. if padding == 1 gdf gets automatically returned
        rolled_gdf = Process.calculate_rolling_n_days(
            gdf=gdf, 
            value_col=value_col, 
            datetime_col=datetime_col,
            padding=padding, 
            centering=True, 
            method=method
        )
 
        rolled_gdf = cast(gpd.GeoDataFrame, rolled_gdf)
 
        # subset the gdf to remove potential padding
        if month_range is not None:
            rolled_gdf = Utils.subset_gdf(gdf=rolled_gdf, datetime_col=datetime_col, month_range=month_range)
 
        # add years to the gdf to calculate yearly values
        rolled_gdf = Utils.add_year_column(gdf=rolled_gdf, datetime_col=datetime_col)
 
        #change name to valid_time colum to f{padding}_day rolling date
        new_datetime_col = f"{padding}_day_rolling_date"
        rolled_gdf = rolled_gdf.rename(columns={datetime_col: new_datetime_col})
 
        if month_range[1] >= month_range[0]:
            match yearly_value:
                case 'mean':
                    return cast(gpd.GeoDataFrame, Process.calculate_mean(gdf=rolled_gdf, value_col=value_col, groupby_col='year')), rolled_gdf
                case 'max':
                    return cast(gpd.GeoDataFrame, Process.calculate_max(gdf=rolled_gdf, value_col=value_col, datetime_col=new_datetime_col, groupby_col='year')), rolled_gdf
                case 'min':
                    return cast(gpd.GeoDataFrame, Process.calculate_min(gdf=rolled_gdf, value_col=value_col, datetime_col=new_datetime_col, groupby_col='year')), rolled_gdf
                case _:
                    raise ValueError("calculation must be 'mean', 'max', or 'min'")
        else:
            shift_mask = rolled_gdf[new_datetime_col].dt.month < month_range[0]
            rolled_gdf["year"] = rolled_gdf[new_datetime_col].dt.year
            rolled_gdf.loc[shift_mask, "year"] -= 1

            # Fix to remove the first year when is cross year
            min_sy = rolled_gdf["year"].min()
            max_sy = rolled_gdf["year"].max()
            rolled_gdf = rolled_gdf[(rolled_gdf["year"] > min_sy) & (rolled_gdf["year"] <= max_sy)]
            # Cross-year range
            match yearly_value:
                case 'min':
                    result = rolled_gdf.loc[rolled_gdf.groupby(["year"])[value_col].idxmin(), ["year", new_datetime_col, value_col]].reset_index(drop=True)
                    return cast(gpd.GeoDataFrame, result), rolled_gdf
                case 'max':
                    result = rolled_gdf.loc[rolled_gdf.groupby(["year"])[value_col].idxmax(), ["year", new_datetime_col, value_col]].reset_index(drop=True)
                    return cast(gpd.GeoDataFrame, result), rolled_gdf
                case 'mean':
                    result = (rolled_gdf.groupby(["year"])[value_col].mean().reset_index())
                    return cast(gpd.GeoDataFrame, result), rolled_gdf      
                case _:
                    raise ValueError("calculation must be 'mean', 'max', or 'min'")

    @staticmethod
    def calculate_seasonal_cycle(
        clim31d: gpd.GeoDataFrame,
        studyregion: gpd.GeoDataFrame,
        value_col: str,
        event_end: pd.Timestamp,
        datetime_col: str = "valid_time",
        month_range: tuple[int, int]=(1,12),
    ) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame, pd.Index, pd.DatetimeIndex]:
        '''
        Calculate seasonal cycle of climatology data for a study region.

        Parameters:
            clim31d (gpd.GeoDataFrame, required):
                Climatology data with daily values.
            studyregion (gpd.GeoDataFrame | dict, required):
                Study region as GeoDataFrame or GeoJSON-like dict.
            value_col (str, required):
                Column with numeric values.
            event_end (pd.Timestamp, required):
                End date of the event (used to set year for output datetimes).
            datetime_col (str, optional):
                Column with datetimes.
            month_range (tuple[int, int], optional):
                Month range (start_month, end_month) to subset data before calculation.
        
        Returns:
            tuple[gpd.GeoDataFrame, gpd.GeoDataFrame, pd.Index[Any], pd.DatetimeIndex]:
                - Seasonal cycle time series as GeoDataFrame.
                - Plot DataFrame for seasonal cycle.
                - Labels for x-axis.
                - Ticks for x-axis.
        '''

        gdf_sub = Utils.subset_gdf(gdf=clim31d, study_region=studyregion, month_range=month_range)

        gdf_sub[datetime_col] = (
            pd.to_datetime(f"{event_end.year}", format="%Y")
            + pd.to_timedelta(gdf_sub["doy"] - 1, unit="D")
        )
        gdf_weighted = cast(gpd.GeoDataFrame, Process.weighted_values(gdf_sub, value_col))
        
        ts_clim31d_studyregion = cast(gpd.GeoDataFrame, Process.calculate_mean(gdf_weighted, value_col=value_col, groupby_col=datetime_col))
        
        plot_df, labels, labelticks = Utils.get_seasonal_cycle_plot_values(
            ts_clim31d_studyregion, datetime_col=datetime_col, month_range=month_range
        )
        
        return ts_clim31d_studyregion, plot_df, labels, labelticks

    @staticmethod
    def filter_polygons_by_kg(
        polygons: list[Polygon],
        kg_da: xr.DataArray,
        category: str | list[str],
        invert: bool = True  # True → exclude category, False → keep only category
    ) -> list[Polygon]:
        '''
        Filter polygons based on Köppen–Geiger classification raster.

        Parameters:
            polygons (list[Polygon], required):
                Input polygons to filter.
            kg_da (xarray.DataArray, required):
                Köppen–Geiger classification raster (integer-coded).
            category (str | list[str], required):
                Category or categories to filter (e.g. 'Tropical', ['Arid','Temperate']).
            invert (bool, optional):
                If True, exclude the given categories (keep everything else). If False, keep only the given categories.

        Returns:
            adjusted_polygons (list[Polygon]):
                Polygons after Köppen–Geiger filtering.
        '''
        KG_GROUPS = {
            "Tropical": [1,2,3], "Arid": [4,5,6,7], "Temperate": list(range(8,17)), "Cold": list(range(17,29)), "Polar": [29,30]
        }
        KG_SUBCLASSES = {"Af": [1],"Am": [2],"Aw": [3],"BWh": [4],"BWk": [5],"BSh": [6],"BSk": [7],"Csa": [8],"Csb": [9],"Csc": [10],"Cwa": [11],"Cwb": [12],
                        "Cwc": [13],"Cfa": [14],"Cfb": [15],"Cfc": [16],"Dsa": [17],"Dsb": [18],"Dsc": [19],"Dsd": [20],"Dwa": [21],"Dwb": [22],"Dwc": [23],
                        "Dwd": [24],"Dfa": [25],"Dfb": [26],"Dfc": [27],"Dfd": [28],"ET": [29],"EF": [30],
                        }

        # Normalize category input
        if isinstance(category, str):
            category = [category]

        # Combine all selected codes
        codes = []
        for c in category:
            if c in KG_GROUPS:
                codes.extend(KG_GROUPS[c])
            elif c in KG_SUBCLASSES:
                codes.extend(KG_SUBCLASSES[c])
            else:
                raise ValueError(f"Unknown Köppen category: {c}")

        adjusted_polygons = []  # Start with an empty geometry

        for poly in polygons:
            minx, miny, maxx, maxy = poly.bounds

            # Subset Köppen raster to polygon extent
            kg_subset = kg_da.sel(
                lon=slice(minx-0.5, maxx+0.5),
                lat=slice(miny-0.5, maxy+0.5)
            ).squeeze()

            kg_vals = kg_subset.values

            # Ensure lat orientation is north-down
            if kg_subset.lat.values[0] < kg_subset.lat.values[-1]:
                kg_vals = kg_vals[::-1, :]
                lat = kg_subset.lat.values[::-1]
            else:
                lat = kg_subset.lat.values

            lon = kg_subset.lon.values
            lon2d, lat2d = np.meshgrid(lon, lat)

            inside_poly = contains_xy(poly, lon2d, lat2d)

            # Mask depending on invert
            if invert:
                # exclude given categories
                mask = ~np.isin(kg_vals, codes) & inside_poly
            else:
                # keep only given categories
                mask = np.isin(kg_vals, codes) & inside_poly

            transform = rasterio.transform.from_bounds(  # pyright: ignore[reportAttributeAccessIssue]
                lon.min(), lat.min(),
                lon.max(), lat.max(),
                len(lon), len(lat)
            )

            for geom, val in rasterio.features.shapes(  # pyright: ignore[reportAttributeAccessIssue]
                    mask.astype(np.uint8),
                    mask=mask,
                    transform=transform):

                if val == 1:
                    new_poly = shape(geom)
                    clipped_poly = new_poly.intersection(poly)

                    if not clipped_poly.is_empty:
                        if clipped_poly.geom_type == "Polygon":
                            adjusted_polygons.append(clipped_poly)
                            
                        elif clipped_poly.geom_type == "MultiPolygon":
                            adjusted_polygons.extend(list(clipped_poly.geoms))  # pyright: ignore[reportAttributeAccessIssue]

        return adjusted_polygons

    @staticmethod
    def calculate_yearly_value_xr(
        time_series: dict[str, xr.DataArray],
        yearly_value: str,              # options: "max", "mean", "min"
        month_range: tuple[int, int]|None = None,  # e.g., (6, 8) for June-August, None for all months
        padding: int=0,                   # n-day rolling window
        method: str|None = None              # "mean" or "sum"
    ) -> dict[str, xr.DataArray]:
        '''
        Iterates over a dictionary of DataArrays, applies a rolling window and 
        resamples to yearly values (max, mean, or min) in a single step.

        Parameters:
            time_series (dict[str, xr.DataArray], required):
                Dictionary of DataArrays with daily time series.
            yearly_value (str, required):
                Yearly statistic to compute: 'max', 'mean', or 'min'.
            padding (int, required):
                Days for rolling window.
            method (str, optional):
                Rolling method: 'mean' or 'sum'. If None, determined automatically

        Returns:
            dict[str, xr.DataArray]:
                Dictionary of DataArrays with yearly statistics.

        Raises:
            ValueError:
                If `method` is not 'mean' or 'sum'.
            ValueError:
                If `yearly_value` is not 'max', 'mean', or 'min'.
        '''
        da_yearly_series = {}

        for name, da in time_series.items():
            # Determine method automatically for this specific DataArray if not provided
            if method is None:
                raise ValueError("Method must be specified as 'mean' or 'sum'")
            
            da = da.sel(time=~((da.time.dt.month == 2) & (da.time.dt.day == 29)))
            # Rolling window on the daily series
            if padding is not None and padding > 1:
                roller = da.rolling(time=padding, center=True, min_periods=padding)
                if method == "mean":
                    da_rolled = roller.mean()
                elif method == "sum":
                    da_rolled = roller.sum()
                else:
                    raise ValueError(f"Method must be 'mean' or 'sum', got '{method}'")
            else:
                da_rolled = da

            # subset the gdf to remove potential padding
            if month_range is not None:
                start_m, end_m = month_range
                if start_m <= end_m:
                    mask = (da_rolled.time.dt.month >= start_m) & (da_rolled.time.dt.month <= end_m)
                else:
                    mask = (da_rolled.time.dt.month >= start_m) | (da_rolled.time.dt.month <= end_m)
                
                da_filtered = da_rolled.where(mask, drop=True)

                filtered_months = da_filtered.time.dt.month
                filtered_years = da_filtered.time.dt.year

                if start_m <= end_m:
                    group_key = 'time.year'
                else:
                    seasonal_year = xr.where(
                        filtered_months < start_m, 
                        filtered_years - 1, 
                        filtered_years
                    )
                    # Drop incomplete edge season years
                    min_sy = int(seasonal_year.min().values)
                    max_sy = int(seasonal_year.max().values)
                    complete_mask = (seasonal_year > min_sy) & (seasonal_year < max_sy)
                    da_filtered = da_filtered.where(complete_mask, drop=True)
                    seasonal_year = seasonal_year.where(complete_mask, drop=True)

                    da_filtered.coords["season_year"] = seasonal_year
                    group_key = "season_year"
            else:
                da_filtered = da_rolled
                group_key = 'time.year'

            # Compute yearly statistic on the rolled series
            if yearly_value == "max":
                da_year = da_filtered.groupby(group_key).max(dim="time")
            elif yearly_value == "mean":
                da_year = da_filtered.groupby(group_key).mean(dim="time")
            elif yearly_value == "min":
                da_year = da_filtered.groupby(group_key).min(dim="time")
            else:
                raise ValueError(f"yearly_value must be: max, mean, min. Got '{yearly_value}'")
            
            if group_key != 'time.year':
                da_year = da_year.rename({group_key: 'year'})
            else:
                da_year = da_year.rename({'year': 'year'})

            da_yearly_series[name] = da_year

        return da_yearly_series

    @staticmethod
    def fill_missing_gmst_with_climatology(
        gmst_monthly: pd.DataFrame,
        climatology: pd.DataFrame,
        gmst_value_col: str = "t2m",
        climatology_value_col: str = "t2m",
        datetime_col: str = "valid_time"
    ) -> pd.DataFrame:
        '''
        Fill missing GMST monthly values using climatology + anomaly.

        This function:
        1. Ensures the datetime format.
        2. Sorts the GMST dataset by time.
        3. Builds a complete monthly date range up to the last available year December.
        4. Reindexes GMST onto this range.
        5. Fills any missing months using:
             GMST_missing = clim_missing_month + anomaly

        Parameters:
            gmst_monthly (pd.DataFrame, required):
                GMST dataset with columns for timestamp and temperature.
            climatology (pd.DataFrame, required):
                Monthly climatology dataset with same time/value columns.
            gmst_value_col (str, optional):
                Name of the value column in the GMST dataset (default = "t2m").
            climatology_value_col (str, optional):
                Name of the temperature column (default = "t2m"). Optional.
            datetime_col (str, optional):
                Name of the datetime column (default = "valid_time"). Optional.

        Returns:
            pd.DataFrame:
                A DataFrame with a full monthly GMST time series and missing values filled.
        '''

        # --- Ensure datetime ---
        gmst_monthly[datetime_col] = pd.to_datetime(gmst_monthly[datetime_col])
        climatology[datetime_col] = pd.to_datetime(climatology[datetime_col])

        # --- Sort GMST chronologically ---
        gmst_monthly = (
            gmst_monthly
            .sort_values(datetime_col)
            .reset_index(drop=True)
        )

        # --- Build complete monthly date range ---
        last_year = gmst_monthly[datetime_col].dt.year.max()
        full_range = pd.date_range(
            start=gmst_monthly[datetime_col].min(),
            end=pd.Timestamp(year=last_year, month=12, day=1),
            freq="MS"
        )

        # --- Reindex onto full range ---
        gmst_complete = (
            gmst_monthly
            .set_index(datetime_col)
            .reindex(full_range)
        )
        gmst_complete.index.name = datetime_col

        # --- Fill missing values using clim + anomaly ---
        missing_indices = gmst_complete[gmst_complete[gmst_value_col].isna()].index

        # ---- Step 1: find first missing month ----
        first_missing = missing_indices[0]
        
        # last 3 available months BEFORE the first missing
        prev_indices = gmst_complete.index[gmst_complete.index < first_missing][-3:]
        
        # ---- Step 2: compute mean anomaly ONCE ----
        anomalies = []
        
        for p_idx in prev_indices:
            gmst_val = gmst_complete.loc[p_idx, gmst_value_col]
        
            clim_val = climatology.loc[
                climatology[datetime_col].dt.month == p_idx.month,
                climatology_value_col
            ].iloc[0]
        
            anomalies.append(gmst_val - clim_val)
        
        mean_anomaly = sum(anomalies) / len(anomalies)
        
        # ---- Step 3: fill ALL missing months with same anomaly ----
        for idx in missing_indices:
        
            missing_clim = climatology.loc[
                climatology[datetime_col].dt.month == idx.month,
                climatology_value_col
            ].iloc[0]
        
            gmst_complete.loc[idx, gmst_value_col] = missing_clim + mean_anomaly
    
        return gmst_complete.reset_index().rename(columns={"index": datetime_col})
    
    @staticmethod
    def build_cordex_model_pairs(catalog_file: Path, domain_input, experiments=("hist", "rcp85"), temporal_filter: str = "day"):
        """
        Finds models for specific domains or domain prefixes (e.g., 'EUR' finds 'EUR-11').
        Prioritizes highest resolution (lowest number) for each GCM-RCM pair.
        """
        # Normalize input to a list of uppercase prefixes
        if isinstance(domain_input, str):
            prefixes = [domain_input.upper().replace("-", "")]
        else:
            prefixes = [d.upper().replace("-", "") for d in domain_input]

        grouped = defaultdict(dict)

        with catalog_file.open("r", encoding="utf-8") as handle:
            for raw_line in handle:
                url = raw_line.strip()
                if not url or url.startswith("#"): continue

                descriptor = Path(url).parts[-2]
                try:
                    dom_code, exp_code, temp_res, remainder = descriptor.split("-", 3)
                except ValueError: continue

                # 1. Match Prefix (e.g., EUR-11 starts with EUR)
                clean_dom = dom_code.upper().replace("-", "")
                if not any(clean_dom.startswith(p) for p in prefixes):
                    continue

                if temporal_filter and temp_res.lower() != temporal_filter:
                    continue

                exp_code = exp_code.lower()
                if exp_code not in experiments:
                    continue

                try:
                    gcm_rcm, member = remainder.rsplit("-", 1)
                    gcm, rcm = gcm_rcm.split("-", 1)
                except ValueError: continue

                # Extract numeric resolution for priority (EUR11 -> 11, AFR44 -> 44)
                res_match = re.search(r'(\d+)$', clean_dom)
                res_val = int(res_match.group(1)) if res_match else 999

                key = (clean_dom, gcm, rcm, member, temp_res.lower(), res_val)
                grouped[key][exp_code] = url

        model_list = []
        for (dom, gcm, rcm, mem, temp, res), entries in grouped.items():
            if all(exp in entries for exp in experiments):
                model_list.append({
                    "domain": dom,
                    "gcm": gcm,
                    "rcm": rcm,
                    "member": mem,
                    "temporal": temp,
                    "res_value": res,  # Store for sorting/filtering
                    "hist_url": entries["hist"],
                    "rcp85_url": entries["rcp85"],
                })

        # Priority 1: Member Order
        member_order = ["r1i1p1", "r2i1p1", "r3i1p1", "r6i1p1", "r12i1p1", "r0i0p0"]
        mem_prio = {m: i for i, m in enumerate(member_order)}

        # 2. Filter logic: Highest Resolution (Lowest res_value) + Member Priority
        # We group by (GCM, RCM) to find the best available version across domains
        best_models = {}
        for entry in model_list:
            # Use GCM and RCM as the identifying key
            key = (entry["gcm"], entry["rcm"])
            
            if key not in best_models:
                best_models[key] = entry
            else:
                existing = best_models[key]
                
                # Condition A: Current has HIGHER resolution (e.g. 11 < 44)
                if entry["res_value"] < existing["res_value"]:
                    best_models[key] = entry
                
                # Condition B: Same resolution, but better member priority
                elif entry["res_value"] == existing["res_value"]:
                    if mem_prio.get(entry["member"], 999) < mem_prio.get(existing["member"], 999):
                        best_models[key] = entry

        return sorted(list(best_models.values()), 
                    key=lambda item: (item["domain"], item["gcm"], item["rcm"]))


    @staticmethod
    def compute_climate_indices(
            data_input: dict[str, xr.Dataset|xr.DataTree], 
            parameter: str, 
            study_region: gpd.GeoDataFrame, 
            baseline_range: tuple = ("1991", "2020"), 
            padding: int = 15, 
            sc_month_range: None|tuple[int, int] = None, 
            clim_month_range: None|tuple[int, int] = None
        ):
        """
        Unified processor for CMIP6 and CORDEX data.
        data_input: Can be a dict {name: ds} (CMIP6) or a list of dicts (CORDEX).
        """
        results = {
            "seasonal_cycles": {},
            "spatial_maps": {},
            "time_series": {},
            "processed": [],
            "dropped": []
        }

        # Normalize input to a common format: a list of (label, dataset, entry_metadata)
        items_to_process = []
        if isinstance(data_input, dict):
            # Format for CMIP6
            for name, ds in data_input.items():
                items_to_process.append((name, ds, name))
        else:
            # Format for CORDEX
            for entry in data_input:
                label = f"{entry['gcm']}\n{entry['rcm']}"
                items_to_process.append((label, entry["experiment_data"], entry))

        for label, ds, original_entry in items_to_process:
            Utils.print(f"Processing: {label}")
            try:
                # Extract Variable & Unit Conversion
                da = ds[parameter]
                da = Utils.wrap_lon(da)

                # Handle Dimensions & Coordinate Names
                # Rename CMIP6-style coords to standard names
                if "lat" in da.coords: da = da.rename({"lat": "latitude"})
                if "lon" in da.coords: da = da.rename({"lon": "longitude"})
                
                # Detect spatial dimensions for averaging (Native Grid Handling)
                if "rlon" in da.dims:
                    xdim, ydim = ["rlon", "rlat"]
                elif "x" in da.dims:
                    xdim, ydim = ["x", "y"]
                else:
                    xdim, ydim = ["longitude", "latitude"]

                da = da.sortby("time")

                gr_daily_clim = da.sel(time=slice(*baseline_range))

                # Spatial Masking
                mask = regionmask.mask_geopandas(study_region, da.longitude, da.latitude)
                if np.isnan(mask).all():
                    Utils.print(f"Skipping {label}: Coarse grid detected. Polygon missed all center points.")
                    results["dropped"].append(original_entry) 
                    continue
                
                ts_regional = da.where(mask == 0, drop=True)

                # Product B: Regional Time Series (Latitude Weighted)
                weights = Process.weighted_values(ts_regional, value_col=None, lat_col='latitude')
                ts_final = ts_regional.weighted(weights).mean([xdim, ydim]).sortby("time")

                # Product C: Seasonal Cycle

                # Remove leap days and apply 31-day rolling mean to smooth the climatology
                clim31d = gr_daily_clim.where(~((gr_daily_clim.time.dt.month == 2) & (gr_daily_clim.time.dt.day == 29)), drop=True)
                days = np.arange(1, 366)
                dayofyear = clim31d.time.dt.dayofyear
                result_list = []

                for day in days:
                    # Build ±pad-day window (cyclically)
                    window_days = [(day + offset - 1) % 365 + 1 for offset in range(-padding, padding + 1)]
                    mask_days = dayofyear.isin(window_days)
                    window_data = clim31d.sel(time=mask_days)

                    stat = window_data.mean("time")

                    result_list.append(stat)
                
                result = xr.concat(result_list, dim='dayofyear', data_vars=None)
                clim31d = result.assign_coords(dayofyear=days)

                sc = clim31d.where(mask == 0, drop=True)

                if sc_month_range is None:
                    start_month, end_month = 1, 12   # full year
                else:
                    start_month, end_month = sc_month_range
                # Create a dummy non-leap year to map month → doy
                dummy_time = xr.date_range(start="2025-01-01", periods=365, freq="D", use_cftime=True)
                sc = sc.assign_coords(dayofyear_time=("dayofyear", dummy_time))

                if end_month >= start_month:
                    month_mask = sc.dayofyear_time.dt.month.isin(range(start_month, end_month+1))
                else:
                    month_mask = sc.dayofyear_time.dt.month.isin(
                        list(range(start_month, 13)) + list(range(1, end_month + 1))
                    )

                sc = sc.where(month_mask, drop=True)

                # Drop temporary coord
                sc = sc.drop_vars("dayofyear_time")

                # Re-sort the time axis for cross-year scenarios
                if sc_month_range is not None and end_month < start_month:
                    doy = sc.dayofyear
                    sort_key = xr.where(doy < 32 * start_month, doy + 365, doy)
                    sc = sc.sortby(sort_key)
                weights_sc = Process.weighted_values(sc, value_col=None, lat_col='latitude')
                sc = sc.weighted(weights_sc).mean([xdim, ydim])

                # Product A: Spatial Climatology
                start_month, end_month = clim_month_range if clim_month_range else (1, 12)
                da_clim = clim31d.assign_coords(dayofyear_time=("dayofyear", dummy_time))
                month_list = list(range(start_month, end_month + 1))
                da_clim = da_clim.sel(dayofyear_time=da_clim.dayofyear_time.dt.month.isin(month_list))
                da_clim = da_clim.mean(dim="dayofyear")

                # Store Results

                sc_out = sc.compute()
                daclim_out = da_clim.compute()
                tsfinal_out = ts_final.compute()

                # Convert only now (small data)
                if parameter in ["tas", "tasmin", "tasmax"]:
                    sc_out.values = conversions.Conversions.convert_temperature(sc_out.values, "k", "c")
                    daclim_out.values = conversions.Conversions.convert_temperature(daclim_out.values, "k", "c")
                    tsfinal_out.values = conversions.Conversions.convert_temperature(tsfinal_out.values, "k", "c")
                elif parameter == "pr":
                    sc_out.values = sc_out.values * 86400
                    daclim_out.values = daclim_out.values * 86400
                    tsfinal_out.values = tsfinal_out.values * 86400
                    

                results["seasonal_cycles"][label] = sc_out
                results["spatial_maps"][label] = daclim_out
                results["time_series"][label] = tsfinal_out
                results["processed"].append(original_entry)
                
                Utils.print(f"{label} Processed successfully.")

            except Exception as exc:
                results["dropped"].append(original_entry)
                Utils.print(f"ERROR: {label} Failed: {exc}")
                continue

        Utils.print(f"Processing complete. {len(results['processed'])} succeeded, {len(results['dropped'])} dropped.")

        return results

    @staticmethod
    def compute_climate_indices_monthly(
                data_input: dict[str, xr.Dataset|xr.DataTree], 
                parameter: str, 
                study_region: gpd.GeoDataFrame, 
                baseline_range: tuple = ("1991", "2020"), 
                sc_month_range: None|tuple[int, int] = None, 
                clim_month_range: None|tuple[int, int] = None
            ):
            """
            Monthly-only processor for CMIP6 and CORDEX data.

            Produces three products per model, mirroring the monthly Event Definition
            workflow:
              - seasonal_cycles: one value per month, latitude-weighted regional mean of
                the monthly climatology, restricted to `sc_month_range` (cross-year aware).
              - spatial_maps: gridded monthly climatology averaged over `clim_month_range`
                (cross-year aware).
              - time_series: latitude-weighted regional monthly time series (full period).

            data_input: Can be a dict {name: ds} (CMIP6) or a list of dicts (CORDEX).
            """
            results = {
                "seasonal_cycles": {},
                "spatial_maps": {},
                "time_series": {},
                "processed": [],
                "dropped": []
            }
    
            # Normalize input to a common format: a list of (label, dataset, entry_metadata)
            items_to_process = []
            if isinstance(data_input, dict):
                # Format for CMIP6
                for name, ds in data_input.items():
                    items_to_process.append((name, ds, name))
            else:
                # Format for CORDEX
                for entry in data_input:
                    label = f"{entry['gcm']}\n{entry['rcm']}"
                    items_to_process.append((label, entry["experiment_data"], entry))
    
            for label, ds, original_entry in items_to_process:
                Utils.print(f"Processing: {label}")
                try:
                    # Extract Variable & Unit Conversion
                    da = ds[parameter]
                    da = Utils.wrap_lon(da)
    
                    # Handle Dimensions & Coordinate Names
                    # Rename CMIP6-style coords to standard names
                    if "lat" in da.coords: da = da.rename({"lat": "latitude"})
                    if "lon" in da.coords: da = da.rename({"lon": "longitude"})
                    
                    # Detect spatial dimensions for averaging (Native Grid Handling)
                    if "rlon" in da.dims:
                        xdim, ydim = ["rlon", "rlat"]
                    elif "x" in da.dims:
                        xdim, ydim = ["x", "y"]
                    else:
                        xdim, ydim = ["longitude", "latitude"]
    
                    da = da.sortby("time")
    
                    # Baseline monthly climatology (mean value per calendar month)
                    clim_monthly = da.sel(time=slice(*baseline_range)).groupby("time.month").mean("time")
                    # Ordered month windows (cross-year aware)
                    if sc_month_range is None:
                        sc_months = list(range(1, 13))
                    elif sc_month_range[0] <= sc_month_range[1]:
                        sc_months = list(range(sc_month_range[0], sc_month_range[1] + 1))
                    else:
                        sc_months = list(range(sc_month_range[0], 13)) + list(range(1, sc_month_range[1] + 1))
                    if clim_month_range is None:
                        clim_months = list(range(1, 13))
                    elif clim_month_range[0] <= clim_month_range[1]:
                        clim_months = list(range(clim_month_range[0], clim_month_range[1] + 1))
                    else:
                        clim_months = list(range(clim_month_range[0], 13)) + list(range(1, clim_month_range[1] + 1))
                    # Spatial Masking
                    mask = regionmask.mask_geopandas(study_region, da.longitude, da.latitude)
                    if np.isnan(mask).all():
                        Utils.print(f"Skipping {label}: Coarse grid detected. Polygon missed all center points.")
                        results["dropped"].append(original_entry) 
                        continue
                    
                    ts_regional = da.where(mask == 0, drop=True)
    
                    # Product B: Regional Time Series (Latitude Weighted)
                    weights = Process.weighted_values(ts_regional, value_col=None, lat_col='latitude')

                    ts_final = ts_regional.weighted(weights).mean([xdim, ydim]).sortby("time")
    
                    # Product C: Seasonal Cycle (one value per month over the study region)
                    clim_region = clim_monthly.where(mask == 0, drop=True)
                    weights_sc = Process.weighted_values(clim_region, value_col=None, lat_col='latitude')
                    sc = clim_region.weighted(weights_sc).mean([xdim, ydim])
                    sc = sc.sel(month=sc_months)

                    # Product A: Spatial Climatology (monthly climatology averaged over clim_month_range)
                    da_clim = clim_monthly.sel(month=clim_months).mean(dim="month")
                    # Store Results

                    sc_out, daclim_out, tsfinal_out = dask.compute(sc, da_clim, ts_final)
    
                    # Convert only now (small data)
                    if parameter in ["tas", "tasmin", "tasmax"]:
                        sc_out.values = conversions.Conversions.convert_temperature(sc_out.values, "k", "c")
                        daclim_out.values = conversions.Conversions.convert_temperature(daclim_out.values, "k", "c")
                        tsfinal_out.values = conversions.Conversions.convert_temperature(tsfinal_out.values, "k", "c")
                    elif parameter == "pr":
                        sc_out.values = sc_out.values * 86400
                        daclim_out.values = daclim_out.values * 86400
                        tsfinal_out.values = tsfinal_out.values * 86400
                        
    
                    results["seasonal_cycles"][label] = sc_out
                    results["spatial_maps"][label] = daclim_out
                    results["time_series"][label] = tsfinal_out
                    results["processed"].append(original_entry)
                    
                    Utils.print(f"{label} Processed successfully.")
    
                except Exception as exc:
                    results["dropped"].append(original_entry)
                    Utils.print(f"ERROR: {label} Failed: {exc}")
                    continue
    
            Utils.print(f"Processing complete. {len(results['processed'])} succeeded, {len(results['dropped'])} dropped.")
    
            return results

    @staticmethod
    def annual_mean_over_months(da, month_range, value_col="value"):
        """Annual mean over a month window.

        Uses the xarray time accessor for month/year so it stays valid for
        cftime calendars (noleap, 360_day) used by CMIP6/CORDEX.
        """
        # Detect time coordinate dynamically
        time_coord = None
        for candidate in ["time", "valid_time"]:
            if candidate in da.coords or candidate in da.dims:
                time_coord = candidate
                break

        if time_coord is None:
            raise ValueError(
                "DataArray must contain either 'time' or 'valid_time' coordinate."
            )

        da = da.sortby(time_coord)
        df = da.to_dataframe(name=value_col).reset_index()
        df["month"] = da[time_coord].dt.month.values
        df["year"] = da[time_coord].dt.year.values

        start_month, end_month = month_range

        if start_month <= end_month:
            month_mask = (df["month"] >= start_month) & (df["month"] <= end_month)
            ts_subset = df.loc[month_mask].copy()
        else:
            month_mask = (df["month"] >= start_month) | (df["month"] <= end_month)
            ts_subset = df.loc[month_mask].copy()
            # Assign January..end_month to the previous season year
            ts_subset.loc[ts_subset["month"] <= end_month, "year"] -= 1

            # Keep only complete cross-year seasons
            expected_months = (12 - start_month + 1) + end_month
            counts = ts_subset.groupby("year")[value_col].count()
            complete_years = counts[counts == expected_months].index
            ts_subset = ts_subset[ts_subset["year"].isin(complete_years)]

        ts_ann = (
            ts_subset.groupby("year", as_index=False)[value_col].mean()
            .sort_values("year")
            .reset_index(drop=True)
        )

        return xr.DataArray(
            ts_ann[value_col].values,
            coords={"year": ts_ann["year"].values},
            dims="year",
            name=value_col,
        )

    
    @staticmethod
    def compute_enso_index(
        sst_dict: dict[str, xr.Dataset],
        clim_range: tuple[str, str] = ("1991-01-01", "2020-12-31"),
        year_range: tuple[int, int] = (1880, 2100),
        target_month: int = 1,        # 1=Jan … 12=Dec
        rolling_window: int = 3,      # months averaged
        center: bool = True,          # centered vs trailing window
        nino_year_shift: int = 0,     # shift Niño year to match event year
        obs_std: float | None = None,                 # observed Niño std to match; None = no rescale
        rescale_range: tuple[int, int] = (1950, 2020) # year window used to measure model variance
    ) -> dict[str, pd.DataFrame]:
        """
        Computes the DJF Niño3.4 ENSO index for each model in the dictionary.
        Uses a relative index: Niño3.4 anomaly minus broad tropical (20°S–20°N) anomaly.

        Parameters:
        - sst_dict: Dictionary {model_name: xr.Dataset} — must contain 'tos' variable
        - clim_range: (start, end) date strings for the climatology baseline
        - year_range: (start_year, end_year) for subsetting the output
        """
        results: dict[str, pd.DataFrame] = {}

        for model_name, ds in sst_dict.items():
            Utils.print(f"Calculating ENSO index for: {model_name}")
            try:
                tos = ds['tos']
                spatial_dims = tuple(d for d in tos.dims if d != 'time')

                # --- Region masks ---
                nino_mask = (
                    (ds.lat >= -5)  & (ds.lat <= 5) &
                    (ds.lon >= -170) & (ds.lon <= -120)
                )
                tropics_mask = (
                    (ds.lat >= -20) & (ds.lat <= 20)
                )

                # --- Cosine-latitude weights ---
                weights_nino    = np.cos(np.deg2rad(ds.lat)).where(nino_mask, 0)
                weights_tropics = np.cos(np.deg2rad(ds.lat)).where(tropics_mask, 0)

                # --- Weighted spatial means ---
                nino_ts    = tos.weighted(weights_nino).mean(spatial_dims).sortby("time")
                tropics_ts = tos.weighted(weights_tropics).mean(spatial_dims).sortby("time")

                # --- Climatology and anomalies ---
                nino_clim    = nino_ts.sel(time=slice(*clim_range)).groupby("time.month").mean()
                nino_anom    = nino_ts.groupby("time.month") - nino_clim

                tropics_clim = tropics_ts.sel(time=slice(*clim_range)).groupby("time.month").mean()
                tropics_anom = tropics_ts.groupby("time.month") - tropics_clim

                # --- Detrend: remove broad tropical warming signal ---
                sst_rel = nino_anom - tropics_anom

                # --- Rolling window + month selection (matches Trend Analysis) ---
                if rolling_window > 1:
                    sst_roll = sst_rel.rolling(time=rolling_window, center=center, min_periods=1).mean()
                else:
                    sst_roll = sst_rel

                enso_sel = sst_roll.sel(time=sst_roll.time.dt.month == target_month)

                # Assign year as coordinate so to_dataframe gives 'year' directly (mirrors GMST)
                enso_annual = (
                    enso_sel
                    .assign_coords(year=("time", enso_sel.time.dt.year.values))
                    .swap_dims({"time": "year"})
                    .drop_vars("time")
                    .compute()
                )

                # Convert to DataFrame and Clean
                df_yearly = enso_annual.to_dataframe(name='nino').reset_index()
                df_yearly = df_yearly[['year', 'nino']].dropna(subset=['nino'])

                # --- Rescale model variance to match observations ---
                if obs_std is not None:
                    ref = df_yearly[(df_yearly['year'] >= rescale_range[0]) &
                                    (df_yearly['year'] <= rescale_range[1])]
                    model_std = ref['nino'].std()
                    if model_std and model_std > 0:
                        df_yearly['nino'] = df_yearly['nino'] * (obs_std / model_std)
                    else:
                        Utils.print(f"WARNING: model std is 0/NaN for {model_name}; skipping rescale")

                df_yearly['year'] = df_yearly['year'] + nino_year_shift   # apply shift here

                # Subset to Study Period
                df_subset = Utils.subset_gdf(
                    gdf=cast(gpd.GeoDataFrame, df_yearly),
                    datetime_col="year",
                    date_range=(year_range[0], year_range[1])
                ).copy()

                results[model_name] = df_subset
                Utils.print(f"SUCCESS: ENSO index computed for {model_name} ({len(df_subset)} years)")

            except Exception as e:
                Utils.print(f"ERROR: Failed to compute ENSO index for {model_name}: {e}")

        return results
        
    @staticmethod
    def compute_gmst_anomalies(gmst_dict: dict[str, xr.Dataset|xr.DataTree], event_year: int, year_range: tuple = (1950, 2100), window: int = 4) -> dict[str, gpd.GeoDataFrame]:
        """
        Computes yearly GMST rolling anomalies relative to a specific event year.
        Compatible with CMIP5 and CMIP6 'tas' datasets.
        
        Parameters:
        - gmst_dict: Dictionary {model_name: xarray_dataset}
        - event_year: The year to set as 0.0 anomaly (e.g., 2025)
        - year_range: Tuple of (start_year, end_year)
        - window: Size of the rolling mean window
        """
        results: dict[str, gpd.GeoDataFrame] = {}
        
        for model_name, ds in gmst_dict.items():
            Utils.print(f"Calculating GMST anomalies for: {model_name}")
            try:
                # Extract variable and convert units
                da = ds['tas']
                da = Utils.wrap_lon(da)

                # Standardize coordinate names for CMIP5/6 compatibility
                if "lat" in da.coords: da = da.rename({"lat": "latitude"})
                if "lon" in da.coords: da = da.rename({"lon": "longitude"})

                # Spatial Average (Latitude Weighted)
                weights = Process.weighted_values(da, value_col=None, lat_col='latitude')
                gmst_monthly = da.weighted(weights).mean(["longitude", "latitude"]).sortby("time")

                # Temporal Aggregation (Annual)
                gmst_yearly = gmst_monthly.groupby("time.year").mean().compute()
                
                # Convert to DataFrame and Clean
                df_yearly = gmst_yearly.to_dataframe(name='gmst').reset_index()
                # Ensure we only have necessary columns (handling optional 'height' or 'level' dims)
                df_yearly = df_yearly[['year', 'gmst']]

                # Apply Rolling Window
                df_rolled = Process.calculate_rolling_window(
                    gdf=df_yearly, value_col='gmst', datetime_col="year", 
                    window=window, min_periods=2, centering=True, method="mean"
                )

                # Subset to Study Period
                df_subset = Utils.subset_gdf(
                    gdf=cast(gpd.GeoDataFrame, df_rolled), 
                    datetime_col="year", 
                    date_range=(year_range[0], year_range[1])
                ).copy()

                df_subset["gmst"] = conversions.Conversions.convert_temperature(df_subset["gmst"], "k", "c")
                # Calculate Anomaly relative to Event Year
                try:
                    ref_val = df_subset.loc[df_subset["year"] == event_year, "gmst"].values[0]  # pyright: ignore[reportAttributeAccessIssue]
                    df_subset["gmst"] = df_subset["gmst"] - ref_val
                    results[model_name] = df_subset
                    Utils.print(f"SUCCESS: GMST anomaly calculated (Ref {event_year}: {ref_val:.2f}°C)")
                except IndexError:
                    Utils.print(f"WARNING: Event year {event_year} not found in model {model_name} range.")
                    continue

            except Exception as e:
                Utils.print(f"ERROR: Failed to process GMST for {model_name}: {e}")
                
        return results
    
    @staticmethod
    def sliding_stat_by_dayofyear(data: xr.DataArray, pad: int = 15, method: str = 'std', quantile_val: float = 0.9) -> xr.DataArray:

        """
        Compute day-of-year-based sliding window statistics (mean, std, or quantile) across years.

        Parameters:
        -----------
        data : xr.DataArray
            3D DataArray with dimensions ('valid_time', 'lat', 'lon')
        pad : int
            Number of days on either side to include in the window (default: 15 → 30-day window)
        method : str
            Statistic to compute: 'std', 'mean', or 'quantile'
        quantile_val : float
            Quantile to compute if method='quantile' (e.g., 0.9 for 90th percentile)

        Returns:
        --------
        xr.DataArray
            DataArray of shape (dayofyear, lat, lon) with the selected statistic
            Each [d, :, :] slice contains the 30-day std around day d, computed across all years.
        """

        # Sanity check
        if 'time' in data.dims:
            data = data.rename({'time': 'valid_time'})
            
        if method not in ['std', 'mean', 'quantile']:
            raise ValueError("method must be one of: 'std', 'mean', 'quantile'")

        # Remove Feb 29 to standardize 365-day calendar
        data = data.sel(valid_time=~((data.valid_time.dt.month == 2) & (data.valid_time.dt.day == 29)))

        days = np.arange(1, 366)  # Days of year
        dayofyear = data.valid_time.dt.dayofyear
        result_list: list[xr.DataArray] = []

        for day in days:
            # Build ±pad-day window (cyclically)
            window_days = [(day + offset - 1) % 365 + 1 for offset in range(-pad, pad + 1)]
            mask = dayofyear.isin(window_days)
            window_data = data.sel(valid_time=mask)

            # Compute selected statistic
            if method == 'std':
                stat = window_data.std(dim='valid_time')
            elif method == 'mean':
                stat = window_data.mean(dim='valid_time')
            elif method == 'quantile':
                stat = window_data.quantile(quantile_val, dim='valid_time')
            else:
                raise ValueError("Invalid method. Choose from 'std', 'mean', or 'quantile'.")
            
            result_list.append(stat)

        # Combine results
        result = xr.concat(result_list, dim='dayofyear')
        result = result.assign_coords(dayofyear=days)

        return result
    
    @staticmethod
    def analyze_extreme_scenario():
        r_code = """
        analyze_extreme_scenario <- function(model_name, rp, model_df, gmst_df, 
                                            y_start, y_end, y_now, nsamp,dGMST_target, 
                                            scenario_label, dist, type, lower, save_dir,
                                            dGMST_hist = 1.4, nsamp_plot = 100) {
            
            cat(paste0("   Scenario [", scenario_label, "]: Years ", y_start, "-", y_end, "\n"))
            
            # 1. Subset and Merge
            m_sub <- model_df[model_df$year >= y_start & model_df$year <= y_end, ]
            g_sub <- gmst_df[gmst_df$year >= y_start & gmst_df$year <= y_end, ]
            df <- merge_model_gmst(m_sub, g_sub)
            
            if (nrow(df) < 20) return(NULL)

            # 2. Fit Model
            mdl <- tryCatch({
                # Try first with the default optimization method
                fit_ns(dist = dist, type = type, data = df, 
                    varnm = "value", covnm = "gmst", lower = lower)
            }, error = function(e) {
                # If default fails, try again using Nelder-Mead
                message(paste("WARNING: Default fit failed for", model_name, "- trying Nelder-Mead..."))
                tryCatch({
                    fit_ns(dist = dist, type = type, data = df, 
                        varnm = "value", covnm = "gmst", lower = lower, 
                        method = "Nelder-Mead")
                }, error = function(e2) {
                    return(NULL) # If both fail, return NULL
                })
            })

            if (is.null(mdl)) return(NULL)

            # 3. Define Covariates (CRITICAL FIX: drop=F keeps it as a DataFrame)
            # This prevents the "incorrect number of dimensions" error
            cov_now <- gmst_df[gmst_df$year == y_now, "gmst", drop = F]
            
            if (nrow(cov_now) == 0) {
                # Fallback: ensure it remains a 1-column dataframe
                val <- tail(df$gmst, 1)
                cov_now <- data.frame(gmst = val)
            }
            
            # Math on dataframes preserves the dataframe structure in R
            cov_hist <- cov_now - dGMST_hist
            cov_fut  <- cov_now + dGMST_target

            # 4. Extract Results
            res <- tryCatch({
                cmodel_results(mdl, rp = rp, 
                            cov_f = cov_now, 
                            cov_hist = cov_hist, 
                            cov_fut = cov_fut, 
                            y_now = y_now, y_start = y_start, y_fut = y_end, nsamp = nsamp)
            }, error = function(e) {
                cat("ERROR: Extraction failed:", e$message, "\n")
                return(NULL)
            })

            if (!is.null(res)) {
                res_df <- as.data.frame((unlist(res)))
                
                # Add identifiers
                res_df$scenario <- scenario_label
                res_df$model <- model_name
                
                # 5. Plotting
                tryCatch({
                    # Define a subfolder specifically for plots
                    plot_subdir <- file.path(save_dir, "modelfits")
                    
                    # Create the directory if it doesn't exist 
                    if (!dir.exists(plot_subdir)) {
                        dir.create(plot_subdir, recursive = TRUE, showWarnings = FALSE)
                    }
                    fname <- file.path(plot_subdir, paste0(model_name, "_", scenario_label, ".png"))
                    val_to_plot <- unlist(res)[,"rp_value"]
                    
                    # Use 'cov_hist' (cov_cf) exactly like your original loop
                    png(fname, width = 480, height = 360)
                    plot_returnlevels(mdl, cov_f = cov_now, cov_cf = cov_hist, 
                                    ev = val_to_plot, nsamp = nsamp_plot, main = paste(model_name, scenario_label))
                    dev.off()
                }, error = function(e) if (dev.cur() > 1) dev.off())
                
                return(res_df)
            }
            return(NULL)
        }
            """
        r(r_code)


    @staticmethod
    def analyze_extreme_scenario_2nd_cov():
        r_code = """
        analyze_extreme_scenario_2nd_cov <- function(model_name, rp, model_df, gmst_df, enso_df, 
                                            y_start, y_end, y_now, nsamp,dGMST_hist, dGMST_fut, nino_hist, nino_fut, 
                                            scenario_label, dist, type, lower, save_dir, second_cov, nino_obs_now,
                                            nsamp_plot = 100) {
            
            cat(paste0("   Scenario [", scenario_label, "]: Years ", y_start, "-", y_end, "\n"))
            
            # 1. Subset and Merge
            m_sub <- model_df[model_df$year >= y_start & model_df$year <= y_end, ]
            g_sub <- gmst_df[gmst_df$year >= y_start & gmst_df$year <= y_end, ]
            df <- merge_model_gmst(m_sub, g_sub)

            cat(sprintf("      [DBG] m_sub=%d rows (%d-%d), g_sub=%d rows (%d-%d), merged=%d rows (%d-%d)\n",
                nrow(m_sub), min(m_sub$year), max(m_sub$year),
                nrow(g_sub), min(g_sub$year), max(g_sub$year),
                nrow(df),    min(df$year),    max(df$year)))
            
            if (second_cov) {
                e_sub <- enso_df[enso_df$year >= y_start & enso_df$year <= y_end, ]
                df <- merge(df, e_sub, by = "year")
                cat(sprintf("      [DBG] enso_sub=%d rows (%d-%d), after enso merge=%d rows (%d-%d) | nino NA: %d\n",
                nrow(e_sub), min(e_sub$year), max(e_sub$year),
                nrow(df),    min(df$year),    max(df$year),
                sum(is.na(df$nino))))
            }

            covnm <- if (second_cov) c("gmst", "nino") else "gmst"
            cat(sprintf("      [DBG] covnm=%s | df cols: %s\n",
                paste(covnm, collapse="+"), paste(names(df), collapse=", ")))
            
            nino_corr <- c(NA, NA, NA)
            if (second_cov) {
                nino_corr <- c(cor(df$nino, df$value),
                            quantile(sapply(1:nsamp, function(i)
                                cor(df[sample(1:nrow(df), replace = T), c("nino", "value")])[1,2]),
                                c(0.025, 0.975), na.rm = T))
            }
            
            if (nrow(df) < 20) {
                cat(sprintf("      [DBG] SKIP: only %d rows after merge (< 20)\n", nrow(df)))
                return(NULL)
            }

            # 2. Fit Model
            cat(sprintf("      [DBG] Fitting: dist=%s, type=%s, lower=%s\n", dist, type, lower))
            mdl <- tryCatch({
                # Try first with the default optimization method
                fit_ns(dist = dist, type = type, data = df, 
                    varnm = "value", covnm = covnm, lower = lower)
            }, error = function(e) {
                # If default fails, try again using Nelder-Mead
                message(paste("WARNING: Default fit failed for", model_name, "- trying Nelder-Mead..."))
                cat(sprintf("      [DBG] Default fit error: %s\n", e$message))
                tryCatch({
                    fit_ns(dist = dist, type = type, data = df, 
                        varnm = "value", covnm = covnm, lower = lower, 
                        method = "Nelder-Mead")
                }, error = function(e2) {
                    cat(sprintf("      [DBG] Nelder-Mead fit error: %s\n", e2$message))
                    return(NULL) # If both fail, return NULL
                })
            })

            if (is.null(mdl)) {
                cat("      [DBG] SKIP: model fit returned NULL\n")
                return(NULL)
            }
            cat("      [DBG] Fit OK\n")

            # 3. Define Covariates (CRITICAL FIX: drop=F keeps it as a DataFrame)
            # This prevents the "incorrect number of dimensions" error

            if (second_cov) {
                cov_now <- df[df$year == y_now, c("gmst", "nino"), drop = F]
                cat(sprintf("      [DBG] cov_now rows for y_now=%d: %d\n", y_now, nrow(cov_now)))
                
                if (nrow(cov_now) == 0) {
                    cat("      [DBG] cov_now fallback: using tail of df\n")
                    cov_now <- data.frame(gmst = tail(df$gmst, 1),
                                        nino = tail(df$nino, 1))
                }
                
                # Evaluate at the observed current Niño, not the model's own
                cov_now$nino <- nino_obs_now
                cat(sprintf("      [DBG] cov_now values for y_now=%d: gmst=%.3f nino=%.3f\n", y_now, cov_now$gmst, cov_now$nino))
                if (is.na(nino_fut)) {
                    nino_fut <- nino_obs_now
                    cat(sprintf("      [DBG] nino_fut was NA, set to observed nino=%.3f\n", nino_fut))
                }

                if (is.na(nino_hist)) {
                    nino_hist <- nino_obs_now
                    cat(sprintf("      [DBG] nino_hist was NA, set to observed nino=%.3f\n", nino_hist))
                }

                cov_hist <- data.frame(gmst = cov_now$gmst - dGMST_hist,         nino = nino_hist)
                cov_fut  <- data.frame(gmst = cov_now$gmst + dGMST_fut, nino = nino_fut)

                cat(sprintf("      [DBG] cov_now:  gmst=%.3f nino=%.3f\n", cov_now$gmst,  cov_now$nino))
                cat(sprintf("      [DBG] cov_hist: gmst=%.3f nino=%.3f\n", cov_hist$gmst, cov_hist$nino))
                cat(sprintf("      [DBG] cov_fut:  gmst=%.3f nino=%.3f\n", cov_fut$gmst,  cov_fut$nino))
            } else {
                cov_now <- df[df$year == y_now, "gmst", drop = F]
                cat(sprintf("      [DBG] cov_now rows for y_now=%d: %d\n", y_now, nrow(cov_now)))
                
                if (nrow(cov_now) == 0) {
                    cat("      [DBG] cov_now fallback: using tail of df\n")
                    val <- tail(df$gmst, 1)
                    cov_now <- data.frame(gmst = val)
                }
                
                # Math on dataframes preserves the dataframe structure in R
                cov_hist <- cov_now - dGMST_hist
                cov_fut  <- cov_now + dGMST_fut
                cat(sprintf("      [DBG] cov_now=%.3f | cov_hist=%.3f | cov_fut=%.3f\n",
                cov_now$gmst, cov_hist$gmst, cov_fut$gmst))
            }

            # 4. Extract Results
            cat("      [DBG] Running cmodel_results...\n")
            res <- tryCatch({
                cmodel_results(mdl, rp = rp, 
                            cov_f = cov_now, 
                            cov_hist = cov_hist, 
                            cov_fut = cov_fut, 
                            y_now = y_now, y_start = y_start, y_fut = y_end, nsamp = nsamp)
            }, error = function(e) {
                cat(sprintf("      [DBG] ERROR cmodel_results: %s\n", e$message))
                return(NULL)
            })

            if (is.null(res)) {
                cat("      [DBG] SKIP: cmodel_results returned NULL\n")
                return(NULL)
            }

            res_flat <- unlist(res)
            key_cols <- intersect(c("rp_value", "PR_est", "dI_abs_est"), names(res_flat))
            if (length(key_cols) > 0) {
                vals <- sapply(key_cols, function(col) sprintf("%s=%.3f", col, res_flat[[col]]))
                cat(sprintf("      [DBG] Results: %s\n", paste(vals, collapse=" | ")))
            } else {
                cat(sprintf("      [DBG] Results OK (%d fields)\n", length(res_flat)))
            }

            res_df <- as.data.frame(res_flat)
            res_df$scenario <- scenario_label
            res_df$model <- model_name
            res_df$nino_corr_est   <- nino_corr[1]
            res_df$nino_corr_lower <- nino_corr[2]
            res_df$nino_corr_upper <- nino_corr[3]
                
            # 5. Plotting
            tryCatch({
                # Define a subfolder specifically for plots
                plot_subdir <- file.path(save_dir, "modelfits")
                
                # Create the directory if it doesn't exist 
                if (!dir.exists(plot_subdir)) {
                    dir.create(plot_subdir, recursive = TRUE, showWarnings = FALSE)
                }
                fname <- file.path(plot_subdir, paste0(model_name, "_", scenario_label, ".png"))
                val_to_plot <- unlist(res)[,"rp_value"]
                
                # Use 'cov_hist' (cov_cf) exactly like your original loop
                png(fname, width = 480, height = 360)
                plot_returnlevels(mdl, cov_f = cov_now, cov_cf = cov_hist, 
                                ev = val_to_plot, nsamp = nsamp_plot, main = paste(model_name, scenario_label))
                dev.off()
                cat(sprintf("      [DBG] Plot saved: %s\n", fname))
            }, error = function(e) {
                cat(sprintf("      [DBG] Plot failed: %s\n", e$message))
                if (dev.cur() > 1) dev.off()
            })
            
            return(res_df)
        }
            """
        r(r_code)

    @staticmethod
    def merge_model_gmst():
        r_code = """
        merge_model_gmst <- function(model_df, gmst_df) {
            
            # model_df has: time (POSIXct), value (tasmax)
            # gmst_df has: year, gmst
            # merge on year
            out <- merge(
                model_df[, c("year", "value")],
                gmst_df,
                by = "year",
                all = FALSE
            )
            
            return(out)
        }
        """
        r(r_code)
