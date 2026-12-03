"""
Terrain class for PEBSI

Contains functions that handle the spatial
distribution of points, including loading
their DEM information (elevation, slope)
and executing the shading model.

The geometry that turns a glacier outline into
points lives in pebsi/io/mesh.py; this class
chooses between those distributions and holds
the result.
"""
# Internal libraries
import os
import glob
import time
# External libraries
import xarray as xr
import rioxarray as rxr
import pandas as pd
import geopandas as gpd
import numpy as np
import shapely
from pyproj import Transformer
from scipy.spatial import cKDTree
from scipy import sparse
from rasterio.enums import Resampling
# Local libraries
from pebsi.io import mesh
from pebsi.shading.shading import Shading

class Terrain:
    """
    Container for GPU arrays for points in the simulation.
    """
    def __init__(self, params):
        """
        Load the points and start timer for Terrain functions.
        """
        self.params = params
        shade_fp = params.sample_shading_fp if params.rgi_region == 0 else params.shading_fp
        self.shade_fn = os.path.join(shade_fp, params.shading_fn)

        # start timer for loading spatial inputs
        self.start_time = time.time()

        # create spatial points and load the DEM info for points
        self.get_points()
        return

    def get_points(self):
        """
        Parses method_distribute to break the model domain
        into points. Stores each point latitude, longitude,
        and glacier ID to self.
        """
        # load RGI data into memory for this region
        self.get_rgi_data()

        # test glacier: skip distribution logic entirely, use a hardcoded point
        if self.params.rgi_region == 0:
            gid = self.params.rgi_ids[0]
            self.lat_n = np.array([60.0])
            self.lon_n = np.array([-150.0])
            self.rgiid_n = np.array([gid], dtype=str)
            self.rgiid_unique = np.array([gid], dtype=str)
            self.N_POINTS = 1
            self.elev_n = self.slope_n = self.aspect_n = self.weight_n = None
            return

        if self.params.method_distribute in ('grid', 'adaptive', 'relief', 'mesh'):
            # every distribution reads elevation, slope and aspect
            # off the DEM later, in run_dem_functions
            self.elev_n = None
            self.slope_n = None
            self.aspect_n = None

            args = (self.rgi_df, self.rgi_gdf, self.params.rgi_ids)

            # build the mesh 
            if self.params.method_distribute == 'grid':
                lats, lons, glaciers, weights = mesh.distribute_grid(
                    *args, self.params.n_points)

            elif self.params.method_distribute == 'adaptive':
                lats, lons, glaciers, weights = mesh.distribute_rule(
                    *args, self.params.sigma_table_fn,
                    self.params.point_error_tolerance,
                    self.params.point_error_coefficient,
                    confidence=self.params.point_error_confidence)

            elif self.params.method_distribute == 'relief':
                lats, lons, glaciers, weights = mesh.distribute_relief(
                    *args, self.params.point_spread_per_km,
                    self.params.point_error_tolerance,
                    self.params.point_error_coefficient,
                    confidence=self.params.point_error_confidence)

            else:
                lats, lons, glaciers, weights = mesh.distribute_mesh(
                    *args, spacing=self.params.point_spacing)

        elif self.params.method_distribute == 'sites':
            ns = len(self.params.sites)
            ng = len(self.params.rgi_ids)
            assert ns == ng, f'N sites (is {ns}) must equal N rgi_ids (is {ng})'
            lats, lons, glaciers, weights = [], [], [], None
            elevs, slopes, aspects = [], [], []

            metadata_fn = self.params.metadata_fn
            metadata = pd.read_csv(metadata_fn, dtype=str)
            metadata = metadata.set_index(['rgiid', 'site'])

            missing_gids = set(self.params.rgi_ids) - set(metadata.index.get_level_values('rgiid'))
            assert not missing_gids, \
                f'To index by site, glacier ID must be associated with name in glacier_metadata ({missing_gids})'

            keys = list(zip(self.params.rgi_ids, self.params.sites))
            rows = metadata.loc[keys]

            lats = rows['lat'].astype(float).tolist()
            lons = rows['lon'].astype(float).tolist()
            elevs = rows['elevation'].astype(float).tolist()
            slopes = rows['slope'].astype(float).tolist()
            aspects = rows['aspect'].astype(float).tolist()
            glaciers = list(self.params.rgi_ids)

            self.elev_n = np.array(elevs)
            self.slope_n = np.array(slopes)
            self.aspect_n = np.array(aspects)

        # store to self
        self.lat_n = np.array(lats)
        self.lon_n = np.array(lons)
        self.rgiid_n = np.array(glaciers, dtype=str)
        self.rgiid_unique = np.unique(self.rgiid_n)
        self.N_POINTS = len(self.lat_n)
        self.weight_n = np.array(weights) if weights is not None else None
        return
    
    def get_rgi_data(self):
        """
        Loads the shapefile for the region of interest.
        """
        # region 00 is the test glacier — no real RGI data needed
        if self.params.rgi_region == 0:
            self.rgi_df = pd.DataFrame()
            self.rgi_gdf = None
            return

        # find the regional shapefile
        region = str(self.params.rgi_region).zfill(2)
        all_rgi = os.listdir(self.params.rgi_fp)
        region_name = [f.split('.')[0] for f in all_rgi if f.startswith(region)]
        assert len(region_name) == 1, f'Did not find RGI region {region} data'
        shapefile_fn = f'../{region_name[0]}/{region_name[0]}.shp'

        # read in the shapefile
        df = pd.read_csv(os.path.join(self.params.rgi_fp, region_name[0]+'.csv'))
        gdf = gpd.read_file(os.path.join(self.params.rgi_fp, shapefile_fn))

        # store to self
        self.rgi_df = df
        self.rgi_gdf = gdf
        return

    def cell_mean(self, points, pixels, values, circular=False):
        """
        Averages raster values over each point's Voronoi cell.

        A Voronoi cell is exactly the set of locations nearest to that
        point, so the cell a pixel belongs to is simply its nearest
        point -- no polygon work is needed. This gives every point an
        attribute describing the area it is weighted by, instead of the
        single pixel it happens to sit on.

        Sites represent a single location rather than an area, so
        for method_distribute='sites' each point takes the value
        of its nearest pixel instead.

        Parameters
        ==========
        points : (N, 2) array
            Model point coordinates, in a metric CRS
        pixels : (P, 2) array
            Raster pixel centres, in the same CRS
        values : (P,) array
            Raster value at each pixel
        circular : bool
            Average as an angle in degrees (for aspect), by taking the
            mean of the unit vectors rather than of the numbers

        Returns
        =======
        mean : (N,) array
            Cell mean per point, NaN where a cell caught no pixel
        count : (N,) array
            Pixels falling in each cell
        """
        if self.params.method_distribute == 'sites':
            nn = cKDTree(pixels).query(points, workers=-1)[1]
            return values[nn].astype(float), np.ones(len(points), dtype=int)

        owner = cKDTree(points).query(pixels, workers=-1)[1]
        count = np.bincount(owner, minlength=len(points))

        if circular:
            radians = np.deg2rad(values)
            sin_sum = np.bincount(owner, weights=np.sin(radians), minlength=len(points))
            cos_sum = np.bincount(owner, weights=np.cos(radians), minlength=len(points))
            mean = np.degrees(np.arctan2(sin_sum, cos_sum)) % 360
        else:
            total = np.bincount(owner, weights=values, minlength=len(points))
            mean = total / np.maximum(count, 1)

        return np.where(count > 0, mean, np.nan), count

    def cell_mean_timeseries(self, points, pixels, values):
        """
        Same idea as cell_mean, but for a (T, P) stack of raster values
        sampled at the same P pixel locations over T timesteps -- e.g.
        an hourly shadow mask. Ownership is computed once and reused
        for every timestep with a single sparse matrix multiply, rather
        than looping bincount over T. Sites take their nearest pixel.

        Parameters
        ==========
        points : (N, 2) array
            Model point coordinates, in a metric CRS
        pixels : (P, 2) array
            Raster pixel centres, in the same CRS
        values : (T, P) array
            Raster value at each pixel, for every timestep

        Returns
        =======
        mean : (N, T) array
            Cell mean per point and timestep, 0 where a cell caught no pixel
        """
        if self.params.method_distribute == 'sites':
            nn = cKDTree(pixels).query(points, workers=-1)[1]
            return values[:, nn].T.astype(float)

        owner = cKDTree(points).query(pixels, workers=-1)[1]
        n_points = len(points)
        count = np.bincount(owner, minlength=n_points)

        ownership = sparse.csr_matrix(
            (np.ones(len(owner)), (owner, np.arange(len(owner)))),
            shape=(n_points, len(owner)))
        # in blocks of timesteps, so a boolean stack is only ever upcast one block at a time
        total = np.concatenate([np.asarray(ownership @ values[t:t + 500].T)
                                for t in range(0, len(values), 500)], axis=1)
        return total / np.maximum(count, 1)[:, None]

    def load_dem_info(self, dem, lats_in, lons_in, glaciers=None):
        """
        Loads the DEM to get slope, aspect, and elevation
        of each point.

        Duplicate (lat, lon) pairs in the input are deduplicated before 
        sampling and expanded back afterward, so a duplicated point does 
        not repeat this raster work for no reason. Unlike the 
        (lat, lon)-only dedup terrain-wide loaders use (unique_point_locations), 
        this one is local to the block of points it is called with, since 
        it is called once per DEM chunk with only the points that chunk covers.

        Parameters
        ==========
        dem : DataArray
            DEM for a region
        lats_in, lons_in : 1D arrays
            Latitude and longitude of points within this DEM
        """
        lats_in = np.asarray(lats_in)
        lons_in = np.asarray(lons_in)
        lat_lon = np.stack([lats_in, lons_in], axis=1)
        unique_ll, inverse = np.unique(lat_lon, axis=0, return_inverse=True)
        inverse = inverse.ravel()
        u_lats, u_lons = unique_ll[:, 0], unique_ll[:, 1]

        dem = dem['elevation']

        # mask nodata
        nodata = dem.rio.nodata
        if nodata is not None:
            dem = dem.where((dem != nodata) & np.isfinite(dem))

        # get the resolution of the dataset in m
        x_res, y_res = dem.rio.resolution()

        # calculate gradient and get the slope
        dx, dy = np.gradient(dem.values, y_res, x_res)
        slope_vals = np.arctan(np.sqrt(dx**2 + dy**2))
        slope_vals = np.rad2deg(slope_vals)

        aspect_vals = np.arctan2(-dy, -dx)
        aspect_vals = (aspect_vals + 2*np.pi) % (2*np.pi)
        aspect_vals = np.rad2deg(aspect_vals) % 360

        # average each field over the point's own cell
        transformer = Transformer.from_crs('EPSG:4326', dem.rio.crs, always_xy=True)
        x_pts, y_pts = transformer.transform(u_lons, u_lats)
        points = np.column_stack([x_pts, y_pts])

        grid_x, grid_y = np.meshgrid(dem.x.values, dem.y.values)
        elev_grid = dem.values
        usable = np.isfinite(elev_grid) & np.isfinite(slope_vals)

        # clip to the glacier extent
        if glaciers is not None:
            ice = glaciers.to_crs(dem.rio.crs).union_all()
            usable &= shapely.contains_xy(ice, grid_x, grid_y)

        elev_n = np.full(len(u_lats), np.nan)
        slope_n = np.full(len(u_lats), np.nan)
        aspect_n = np.full(len(u_lats), np.nan)

        if usable.any():
            pixels = np.column_stack([grid_x[usable], grid_y[usable]])
            elev_n, count = self.cell_mean(points, pixels, elev_grid[usable])
            slope_n, _ = self.cell_mean(points, pixels, slope_vals[usable])
            aspect_n, _ = self.cell_mean(points, pixels, aspect_vals[usable], circular=True)

        # fall back for small cells finer than the DEM resolution
        empty = ~np.isfinite(elev_n)
        if empty.any():
            slope = xr.DataArray(slope_vals, coords=dem.coords, dims=dem.dims)
            aspect = xr.DataArray(aspect_vals, coords=dem.coords, dims=dem.dims)
            lat_xr = xr.DataArray(u_lats[empty], dims='points')
            lon_xr = xr.DataArray(u_lons[empty], dims='points')

            # bilinear resample to avoid striping artifacts
            dem_ll = dem.rio.reproject('EPSG:4326', resampling=Resampling.bilinear)
            slope_ll = slope.rio.reproject('EPSG:4326', resampling=Resampling.bilinear)
            aspect_ll = aspect.rio.reproject('EPSG:4326')

            elev_n[empty] = dem_ll.sel(y=lat_xr, x=lon_xr, method='nearest').values
            slope_n[empty] = slope_ll.sel(y=lat_xr, x=lon_xr, method='nearest').values
            aspect_n[empty] = aspect_ll.sel(y=lat_xr, x=lon_xr, method='nearest').values

        return elev_n[inverse], slope_n[inverse], aspect_n[inverse]
    
    def get_median_elevation(self):
        """
        Finds the median glacier elevation for every  individual 
        point, dynamically loading across multiple regional 
        CSV files.
        """
        # test glacier (region 00): use the hardcoded elevation from run_dem_functions
        if self.params.rgi_region == 0:
            self.median_elev_n = self.elev_n.copy()
            return

        # figure out what unique IDs there are
        unique_ids = np.unique(self.rgiid_n)
        unique_ids_fmtd = ['RGI60-'+i for i in unique_ids]
        ids = self.rgiid_n
        
        # store mapping by glacier ID: median elvation
        glacier_med_elev = {}
        
        # crop the RGI df to the IDs 
        df = self.rgi_df
        df_filtered = df[df['RGIId'].isin(unique_ids_fmtd)]
        
        # store these values in master lookup
        for _, row in df_filtered.iterrows():
            glacier_med_elev[row['RGIId'].split('-')[-1]] = float(row['Zmed'])

        # stretch glacier-scale values to points
        stretched_elevations = []
        for gid in ids:
            median_elev = glacier_med_elev[gid]
            stretched_elevations.append(median_elev)
            
        # store median elevation
        self.median_elev_n = np.array(stretched_elevations)
        return
    
    def get_precip_taper(self):
        """
        Precomputes the static pieces of the high-elevation precipitation
        limit (GloGEM; Huss and Hock, 2015), which reduces precipitation
        over the uppermost 25% of a tall glacier's elevation range to
        account for drier air and wind scour at altitude.

        Stores, per point: the integer glacier index (for glacier-wide
        reductions in the time loop), whether the point sits above the
        threshold elevation, the index of the point sitting at that
        threshold, and the exponential decay factor applied above it.

        Glaciers spanning less than params.preclimit_elev_range are left
        alone -- their points anchor to themselves with a factor of one,
        so the correction is a no-op there even when option_preclimit is
        on.
        """
        n_points = self.N_POINTS
        glacier_idx = np.zeros(n_points, dtype=np.int32)
        anchor_idx = np.arange(n_points, dtype=np.int32)
        taper = np.ones(n_points, dtype=float)
        upper25 = np.zeros(n_points, dtype=bool)
        counts = np.zeros(len(self.rgiid_unique), dtype=np.int32)

        for gi, gid in enumerate(self.rgiid_unique):
            points = np.where(self.rgiid_n == gid)[0]
            glacier_idx[points] = gi
            counts[gi] = len(points)

            elev = self.elev_n[points]
            elev_range = elev.max() - elev.min()
            if elev_range <= self.params.preclimit_elev_range:
                continue

            # the lowest point at or above the threshold anchors the taper,
            # matching PyGEM's height_75 rather than the threshold itself
            threshold = elev.min() + self.params.preclimit_frac * elev_range
            upper = points[elev >= threshold]
            elev_upper = self.elev_n[upper]
            height_75 = elev_upper.min()
            span = elev_upper.max() - height_75
            if span <= 0:
                continue

            anchor_idx[upper] = upper[np.argmin(elev_upper)]
            taper[upper] = np.exp(-(elev_upper - height_75) / span)
            upper25[upper] = True

        self.glacier_idx_n = glacier_idx
        self.glacier_point_counts = counts
        self.precip_anchor_idx_n = anchor_idx
        self.precip_taper_n = taper
        self.precip_upper25_n = upper25
        return

    def yield_dem_chunks(self, block_size_deg=0.5, buffer_meters=10_000):
        """
        Generator that yields sliced, buffered sub-DEM 
        datasets and their corresponding glacier sub-DataFrames 
        for gathering DEM information and running shading.
        """
        rgi_gdf = self.rgi_gdf
        region = str(self.params.rgi_region).zfill(2)
        vrt_path = self.params.cop30_vrt_path.format(r=region)
        assert os.path.exists(vrt_path), f'Missing DEM data expected at {vrt_path}'
        
        # load the master DEM using the VRT file produced in preprocessing
        master_dem = (rxr.open_rasterio(vrt_path)
                    .squeeze().drop_vars('band'))
        self.dem_crs = dem_crs = master_dem.rio.crs
        rgi_gdf = rgi_gdf.to_crs(dem_crs)
        
        # reproject RGI dataset to match the DEM
        if rgi_gdf.crs != dem_crs:
            rgi_gdf = rgi_gdf.to_crs(dem_crs)

        if dem_crs.is_geographic:
            buffer = buffer_meters / 111000.0
        else:
            buffer = buffer_meters

        # generate a coarse bounding box grid over the region
        minx, miny, maxx, maxy = rgi_gdf.total_bounds
        x_edges = np.arange(minx, maxx + block_size_deg, block_size_deg)
        y_edges = np.arange(miny, maxy + block_size_deg, block_size_deg)

        for xi in range(len(x_edges) - 1):
            for yj in range(len(y_edges) - 1):
                # Filter for glaciers whose centroid falls within this block
                glaciers_in_block = rgi_gdf[
                    rgi_gdf['CenLon'].between(x_edges[xi], x_edges[xi+1]) &
                    rgi_gdf['CenLat'].between(y_edges[yj], y_edges[yj+1]) &
                    rgi_gdf['RGIId'].isin(['RGI60-' + i for i in self.rgiid_unique])
                ]
                
                if glaciers_in_block.empty:
                    continue

                # buffer the area surrounding the glacier for shading model
                total_bounds = glaciers_in_block.total_bounds
                buffered_bounds = (
                    total_bounds[0] - buffer,
                    total_bounds[1] - buffer,
                    total_bounds[2] + buffer,
                    total_bounds[3] + buffer
                )

                # get metric projection
                self.dem_crs = metric_crs = self._get_metric_crs(glaciers_in_block)

                # slice and reproject the cropped chunk
                sub_dem = master_dem.rio.clip_box(*buffered_bounds)
                sub_dem = sub_dem.rio.reproject(metric_crs)
                glaciers_in_block = glaciers_in_block.to_crs(metric_crs)

                # push to local RAM/GPU context
                sub_dem_ds = sub_dem.compute().to_dataset(name="elevation")
                
                # Pass the chunk data up to the execution loop
                yield sub_dem_ds, glaciers_in_block

    def yield_single_dem(self):
        """
        Single-glacier mode: load a single DEM directly 
        and yields it as a single chunk.
        """
        gid = self.params.rgi_ids[0]
        dem_fn = self.params.dem_fn.format(g=gid)
        assert os.path.exists(dem_fn), f'Missing DEM at {dem_fn}'

        # load the DEM
        master_dem = (rxr.open_rasterio(dem_fn)
                      .squeeze().drop_vars('band'))
        
        # crop the RGI geodataframe to the actual glaciers here
        rgi_gdf = self.rgi_gdf
        rgi_gdf = rgi_gdf[
            rgi_gdf['RGIId'].isin(['RGI60-' + i for i in self.rgiid_unique])
        ]
        
        # convert the DEM to a good equal-area projection
        metric_crs = self._get_metric_crs(rgi_gdf)
        master_dem = master_dem.rio.reproject(
            metric_crs, resampling=Resampling.bilinear
        )

        # make sure coordinate systems are consistent
        self.dem_crs = metric_crs 
        if rgi_gdf.crs != metric_crs:
            rgi_gdf = rgi_gdf.to_crs(metric_crs) 

        sub_dem_ds = master_dem.compute().to_dataset(name = 'elevation')
        yield sub_dem_ds, rgi_gdf

    def _get_dem_chunks(self, block_size_deg, buffer_meters):
        """
        Routes to the correct yield function whether there is
        a single DEM to grab or a region to parse.
        """
        if self.params.dem_fn is not None:
            return self.yield_single_dem()
        else:
            return self.yield_dem_chunks(block_size_deg, buffer_meters)
        
    def _get_metric_crs(self, gdf):
        """
        Derives a region-appropriate equal-area projection
        using the glacier centroid.

        Parameters
        ==========
        gdf : gpd.GeoDataFrame
            RGI dataframe clipped to the glacier(s) of interest
        """
        return mesh.get_metric_crs(gdf)

    def run_dem_functions(self, block_size_deg=0.5, buffer_meters=10_000):
        """
        Processes DEM-dependent variables by chunking
        a large COP30 DEM into pieces.
        1. Loads DEM information of elevation, slope, aspect
        2. Runs shading model for any glaciers that have not
           already been preprocessed.

        Parameters
        ==========
        block_size_deg : float
            Size of the chunks to break the DEM into
        buffer_meters : float
            Buffer to add around glacier bounds when 
            cropping DEM to capture surrounding peaks
        """
        # test glacier (region 00): no DEM needed — use sample fixed values
        if self.params.rgi_region == 0:
            self.elev_n = np.array([1500.0])
            self.slope_n = np.array([10.0])
            self.aspect_n = np.array([180.0])
            return

        # make sure there is storage space for shading output
        output_fp = self.params.shading_fp
        os.makedirs(output_fp, exist_ok=True)

        # storage for 1D arrays
        compiled_inputs = {
            'elev_n': np.full(self.N_POINTS, np.nan),
            'slope_n': np.full(self.N_POINTS, np.nan),
            'aspect_n': np.full(self.N_POINTS, np.nan),
        }

        dem_vars = np.array([self.elev_n, self.slope_n, self.aspect_n], dtype=float)
        shade_exists = [os.path.exists(self.shade_fn.format(gid=gid)) for gid in self.rgiid_unique]
        if np.all(~np.isnan(dem_vars)) and np.all(shade_exists):
            # skip loading DEM if all the data is already confirmed
            return

        # loop through DEM chunks and corresponding glacier subsets
        for sub_dem_ds, glaciers_in_block in self._get_dem_chunks(block_size_deg, buffer_meters):
            
            # gather all the DEM info for the points in this block
            block_ids = [g.split('-')[-1] for g in glaciers_in_block['RGIId']]
            block_mask = np.isin(self.rgiid_n, np.array(block_ids))

            # convert lat and lon to numpy arrays 
            lat_n = self.lat_n.get() if hasattr(self.lat_n, 'get') else self.lat_n
            lon_n = self.lon_n.get() if hasattr(self.lon_n, 'get') else self.lon_n

            # pass the points in this block to the DEM info loader
            lats_in = lat_n[block_mask]
            lons_in = lon_n[block_mask]
            elev_b, slope_b, aspect_b = self.load_dem_info(
                sub_dem_ds, lats_in, lons_in, glaciers=glaciers_in_block)

            # store the outputs
            compiled_inputs['elev_n'][block_mask] = elev_b
            compiled_inputs['slope_n'][block_mask] = slope_b
            compiled_inputs['aspect_n'][block_mask] = aspect_b

            # check if any of these glaciers don't have a shading file
            missing_glaciers = []
            for _, glacier in glaciers_in_block.iterrows():
                gid = glacier['RGIId'].split('-')[-1]
                shade_fn = self.shade_fn.format(gid=gid) 
                if not os.path.exists(shade_fn):
                    missing_glaciers.append(gid)

            # if there are no missing glaciers, skip shading
            if len(missing_glaciers) < 1:
                continue

            print(f'Computing GPU shadows for {len(missing_glaciers)} missing glacier(s) in current chunk...')
            
            # calculate regional center point and bounds
            centroid_geo = glaciers_in_block.to_crs(epsg=4326).union_all().centroid
            minx, miny, maxx, maxy = glaciers_in_block.total_bounds

            # crop the DEM to the actual glaciers needed, plus a buffer for surrounding peaks
            y_slice = (slice(maxy + buffer_meters, miny - buffer_meters) 
                       if sub_dem_ds['y'][0] > sub_dem_ds['y'][-1] 
                       else slice(miny - buffer_meters, maxy + buffer_meters))
            x_slice = slice(minx - buffer_meters, maxx + buffer_meters)
            cropped_dem_ds = sub_dem_ds.sel(y=y_slice, x=x_slice)
            
            # initialize shading engine
            shading_model = Shading(cropped_dem_ds, step_size=1.0)
            shading_model.latitude = centroid_geo.y
            shading_model.longitude = centroid_geo.x
            
            datetimes_utc = pd.date_range('2000-01-01 00:00', '2000-12-31 23:00', freq='h', tz='UTC')

            # check size of dataset to avoid crashing RAM; the masks are downsampled
            # as they are computed so the full-resolution array is never allocated
            ny, nx = shading_model.z.shape
            array_bytes = len(datetimes_utc) * ny * nx # 1 byte each cell

            # use a fixed, conservative budget
            threshold_bytes = 8e9
            factor = 1
            if array_bytes > threshold_bytes:
                factor = np.ceil(np.sqrt(array_bytes / threshold_bytes)).astype(int)

            masks_gpu, sun_az_rad, sun_zen_rad, svf, pixel_slope, pixel_aspect = \
                shading_model.compute_shadow_masks(datetimes_utc, stride=factor)

            if factor > 1:
                svf = svf[::factor, ::factor]
                pixel_slope = pixel_slope[::factor, ::factor]
                pixel_aspect = pixel_aspect[::factor, ::factor]
                y_coords = cropped_dem_ds['y'].values[::factor]
                x_coords = cropped_dem_ds['x'].values[::factor]
                print(f'Downsampled shadow mask by {factor} to fit in RAM')
            else:
                y_coords = cropped_dem_ds['y'].values
                x_coords = cropped_dem_ds['x'].values
            
            mask_3d_cpu = masks_gpu.get() if hasattr(masks_gpu, 'get') else masks_gpu

            # store shadow mask with UTC datetimes
            datetimes_clean = datetimes_utc.tz_localize(None)
            subregion_masks = xr.Dataset(
                {'shadow_mask': (['time','y','x'], mask_3d_cpu.astype(bool, copy=False), {'units':'0=shade, 1=sun'}),
                 'solar_azimuth': (['time'], sun_az_rad, {'units': 'radians'}),
                 'solar_zenith': (['time'], sun_zen_rad, {'units': 'radians'}),
                 'sky_view_factor': (['y','x'], svf, {'units':'-'}),
                 'pixel_slope': (['y','x'], pixel_slope,
                                {'units': 'radians', 'notes': 'for cos(solar incidence), '
                                 'cell-average that computed from this per-pixel rather '
                                 'than from a cell-mean slope/aspect'}),
                 'pixel_aspect': (['y','x'], pixel_aspect, {'units': 'radians'})},
                coords={'time': datetimes_clean, 'y': y_coords, 'x':x_coords}
            ).rio.write_crs(cropped_dem_ds.rio.crs)

            # crop shadows cleanly to individual glacier box
            for gid in missing_glaciers:
                ids_in_block = glaciers_in_block['RGIId'].str.split('-').str[-1]
                g_bounds = glaciers_in_block.loc[ids_in_block == gid].geometry.iloc[0].bounds
                
                glacier_masks = subregion_masks.sel(
                    x=slice(g_bounds[0], g_bounds[2]),
                    y=slice(g_bounds[3], g_bounds[1])
                )

                # grab the CUDA arrays as numpy
                glacier_masks = glacier_masks.as_numpy()
                
                fn_out = self.shade_fn.format(gid=gid) 
                glacier_masks.chunk({'time': 8784, 'y': 8, 'x': 8}).to_zarr(fn_out, zarr_format=2)
                print(f'stored {gid} to {fn_out}')

            # clear items from memory
            del subregion_masks
            if 'glacier_masks' in locals(): del glacier_masks
            del masks_gpu, svf
            if 'mask_3d_cpu' in locals(): del mask_3d_cpu

            import gc
            gc.collect()

            try:
                import cupy as cp
                cp.get_default_memory_pool().free_all_blocks()
                cp.get_default_pinned_memory_pool().free_all_blocks()
            except:
                pass

        # store compiled inputs to self, if they were not already specified
        for var in ['elev_n','aspect_n','slope_n']:
            existing = getattr(self, var, None)
            new = compiled_inputs[var] 

            if existing is None:
                setattr(self, var, new)
            else:
                idx_nan = np.isnan(existing)
                existing[idx_nan] = new[idx_nan]
                setattr(self, var, existing)

        return

    def load_cos_theta(self, time_chunk=500):
        """
        Builds a per-unique-location, per-timestep table of
        cos(solar incidence angle), computed per pixel from the
        pixel_slope/pixel_aspect fields in the shading .zarr and
        cell-averaged across Voronoi cells.

        Only called when params.option_precomputed_costheta is set.
        Time is chunked so the pixel x timestep array is never
        fully materialized.

        Table is (N_UNIQUE_SHADE, N_TIME), matching self.shadow_mask/
        solar_zenith/solar_azimuth from load_shading -- see
        unique_point_locations, which this calls independently but
        deterministically reproduces the same grouping load_shading
        used, since both derive it from the same lat_n/lon_n/rgiid_n.
        self.slope_n/aspect_n stay at full N_POINTS (out of scope
        here), so unique_first routes a unique row back to one
        representative point to read them from.

        Parameters
        ==========
        time_chunk : int
            Timesteps processed per pass
        """
        unique_first, unique_rgiid = self.unique_point_locations()
        N_UNIQUE = len(unique_first)
        unique_lat = self.lat_n[unique_first]
        unique_lon = self.lon_n[unique_first]
        N_TIME = self.shadow_mask.shape[1]
        table = np.full((N_UNIQUE, N_TIME), 1.0, dtype=np.float64)

        for gid in np.unique(unique_rgiid):
            gid_idx = np.where(unique_rgiid == gid)[0]

            fn = self.shade_fn.format(gid=gid)
            ds = xr.open_zarr(fn)
            ds = ds.rio.set_spatial_dims(x_dim='x', y_dim='y')
            ds = ds.rio.write_crs(ds['spatial_ref'].attrs['crs_wkt'])

            transformer = Transformer.from_crs('EPSG:4326', ds.rio.crs, always_xy=True)
            x_pts, y_pts = transformer.transform(unique_lon[gid_idx], unique_lat[gid_idx])
            points = np.column_stack([x_pts, y_pts])

            zen = self.solar_zenith[gid_idx[0], :]
            az = self.solar_azimuth[gid_idx[0], :]

            grid_x, grid_y = np.meshgrid(ds.x.values, ds.y.values)
            if self.rgi_gdf is None:
                # test glacier has no outline
                on_ice = np.zeros(grid_x.shape, dtype=bool)
            else:
                ice = (self.rgi_gdf.loc[self.rgi_gdf['RGIId'] == 'RGI60-' + gid]
                       .to_crs(ds.rio.crs).union_all())
                on_ice = shapely.contains_xy(ice, grid_x, grid_y)

            if 'pixel_slope' not in ds:
                slope_r = np.deg2rad(self.slope_n[unique_first[gid_idx]])
                aspect_r = np.deg2rad(self.aspect_n[unique_first[gid_idx]])
                table[gid_idx, :] = (
                    np.cos(zen)[None, :] * np.cos(slope_r)[:, None]
                    + np.sin(zen)[None, :] * np.sin(slope_r)[:, None]
                    * np.cos(az[None, :] - aspect_r[:, None]))
                ds.close()
                continue

            if not on_ice.any():
                target_x = xr.DataArray(x_pts, dims='points')
                target_y = xr.DataArray(y_pts, dims='points')
                nn = (ds[['pixel_slope', 'pixel_aspect']]
                      .sel(y=target_y, x=target_x, method='nearest'))
                s_nn = nn['pixel_slope'].values
                a_nn = nn['pixel_aspect'].values
                table[gid_idx, :] = (
                    np.cos(zen)[None, :] * np.cos(s_nn)[:, None]
                    + np.sin(zen)[None, :] * np.sin(s_nn)[:, None]
                    * np.cos(az[None, :] - a_nn[:, None]))
                ds.close()
                continue

            pixels = np.column_stack([grid_x[on_ice], grid_y[on_ice]])
            pslope = ds['pixel_slope'].values[on_ice]
            paspect = ds['pixel_aspect'].values[on_ice]

            if self.params.method_distribute == 'sites':
                # sites skip the cell average and take the nearest pixel below
                count = np.zeros(len(points), dtype=int)
            else:
                owner = cKDTree(points).query(pixels, workers=-1)[1]
                count = np.bincount(owner, minlength=len(points))
                ownership = sparse.csr_matrix(
                    (np.ones(len(owner)), (owner, np.arange(len(owner)))),
                    shape=(len(points), len(owner)))

                for t0 in range(0, N_TIME, time_chunk):
                    t1 = min(t0 + time_chunk, N_TIME)
                    zen_b, az_b = zen[t0:t1], az[t0:t1]
                    ct_pix = (np.cos(zen_b)[None, :] * np.cos(pslope)[:, None]
                             + np.sin(zen_b)[None, :] * np.sin(pslope)[:, None]
                             * np.cos(az_b[None, :] - paspect[:, None]))
                    cell_sum = np.asarray(ownership @ ct_pix)
                    table[gid_idx, t0:t1] = cell_sum / np.maximum(count, 1)[:, None]

            empty = count == 0
            if empty.any():
                nn = cKDTree(pixels).query(points[empty], workers=-1)[1]
                ct_nn = (np.cos(zen)[None, :] * np.cos(pslope[nn])[:, None]
                        + np.sin(zen)[None, :] * np.sin(pslope[nn])[:, None]
                        * np.cos(az[None, :] - paspect[nn][:, None]))
                table[gid_idx[empty], :] = ct_nn

            ds.close()

        self.cos_theta_table = table
        return

    def unique_point_locations(self):
        """
        Deduplicates points by exact (lat, lon) match. 

        Sets self.point_to_unique_idx (N_POINTS,): the row each point
        reads in the (N_UNIQUE,) arrays or (N_UNIQUE, N_TIME) tables
        each loader builds from the unique locations this returns.

        Returns
        =======
        unique_first : (N_UNIQUE,) array
            Index of one representative point per unique location
        unique_rgiid : (N_UNIQUE,) array
            That representative point's glacier ID
        """
        lat_lon = np.stack([self.lat_n, self.lon_n], axis=1)
        _, unique_first, inverse = np.unique(
            lat_lon, axis=0, return_index=True, return_inverse=True)
        self.point_to_unique_idx = inverse.ravel()
        return unique_first, self.rgiid_n[unique_first]

    def load_shading(self):
        """
        Loads the full shading mask for the unique point locations in
        the simulation from the preprocessed shading .zarr. Stores all
        (dayofyear, hour) entries from the file so pack_forcings can
        index by DOY+hour for any calendar year.

        Tables are (N_UNIQUE_SHADE, N_TIME), not (N_POINTS, N_TIME) --
        see unique_point_locations. self.sky_view_factor is expanded
        back to (N_POINTS,) before returning since it is small and
        PointAttributes.sky_view_factor is read directly without a
        cell_idx-style expansion step.
        """
        unique_first, unique_rgiid = self.unique_point_locations()
        N_UNIQUE = len(unique_first)
        unique_lat = self.lat_n[unique_first]
        unique_lon = self.lon_n[unique_first]

        shading_lookup = {}
        N_TIME = None
        masks = azimuth = zenith = None
        sky_view_factor = np.ones(N_UNIQUE)

        for gid in np.unique(unique_rgiid):
            gid_idx = np.where(unique_rgiid == gid)[0]

            fn = self.shade_fn.format(gid=gid)
            ds = xr.open_zarr(fn)
            ds = ds.rio.set_spatial_dims(x_dim='x', y_dim='y')
            ds = ds.rio.write_crs(ds['spatial_ref'].attrs['crs_wkt'])

            ds_doy = ds.time.dt.dayofyear.values
            ds_hour = ds.time.dt.hour.values

            # build lookup from the file's own time axis — covers all DOY+hours in the data
            if not shading_lookup:
                N_TIME = len(ds.time)
                shading_lookup = {(int(doy), int(hour)): i
                                  for i, (doy, hour) in enumerate(zip(ds_doy, ds_hour))}
                masks = np.full((N_UNIQUE, N_TIME), 1.0, dtype=np.float64)
                azimuth = np.full((N_UNIQUE, N_TIME), np.pi)
                zenith = np.zeros((N_UNIQUE, N_TIME))

            transformer = Transformer.from_crs("EPSG:4326", ds.rio.crs, always_xy=True)
            x_pts, y_pts = transformer.transform(unique_lon[gid_idx], unique_lat[gid_idx])
            points = np.column_stack([x_pts, y_pts])
            target_x = xr.DataArray(x_pts, dims='points')
            target_y = xr.DataArray(y_pts, dims='points')

            # sun position barely varies across one glacier
            azimuth[gid_idx, :] = ds['solar_azimuth'].values
            zenith[gid_idx, :] = ds['solar_zenith'].values

            # average shade and sky-view factor over voronoi cells
            grid_x, grid_y = np.meshgrid(ds.x.values, ds.y.values)
            if self.rgi_gdf is None:
                # test glacier has no outline: falls back on nearest pixel
                on_ice = np.zeros(grid_x.shape, dtype=bool)
            else:
                ice = (self.rgi_gdf.loc[self.rgi_gdf['RGIId'] == 'RGI60-' + gid]
                       .to_crs(ds.rio.crs).union_all())
                on_ice = shapely.contains_xy(ice, grid_x, grid_y)

            if on_ice.any():
                pixels = np.column_stack([grid_x[on_ice], grid_y[on_ice]])
                shadow_pix = ds['shadow_mask'].values[:, on_ice]
                svf_pix = ds['sky_view_factor'].values[on_ice]

                masks[gid_idx, :] = self.cell_mean_timeseries(points, pixels, shadow_pix)
                sky_view_factor[gid_idx], _ = self.cell_mean(points, pixels, svf_pix)
            else:
                # fallback for voronoi cells smaller than data resolution (nearest)
                selected = (ds
                    .sel(y=target_y, x=target_x, method='nearest')
                    .transpose('points', 'time'))
                masks[gid_idx, :] = selected['shadow_mask'].values
                sky_view_factor[gid_idx] = selected['sky_view_factor'].values

            ds.close()

        self.sky_view_factor = sky_view_factor[self.point_to_unique_idx]
        self.solar_zenith = zenith
        self.solar_azimuth = azimuth
        self.shadow_mask = masks
        self.shading_lookup = shading_lookup
        return

    def get_wind_fields(self):
        """
        Samples each unique point location's wind speed-up from a
        preprocessed, per-glacier .nc containing the wind factors.
        Values are averaged over each Voronoi cell.

        Stores spdup_n (N_POINTS, N_DIRECTIONS) and wind_directions
        (N_DIRECTIONS,) to self.

        Only called when params.option_windmaps is True.
        """
        unique_first, unique_rgiid = self.unique_point_locations()
        N_UNIQUE = len(unique_first)
        unique_lat = self.lat_n[unique_first]
        unique_lon = self.lon_n[unique_first]
        spdup_n = None

        for gid in np.unique(unique_rgiid):
            gid_idx = np.where(unique_rgiid == gid)[0]

            fn = self.params.windmap_fn.format(gid=gid)
            ds = xr.open_dataset(fn)

            if spdup_n is None:
                n_dirs = len(ds['direction'])
                spdup_n = np.full((N_UNIQUE, n_dirs), np.nan)
                self.wind_directions = ds['direction'].values

            # work in the metric CRS to keep nearest-point distances undistorted
            metric_crs = mesh.get_metric_crs(
                self.rgi_gdf.loc[self.rgi_gdf['RGIId'] == 'RGI60-' + gid])
            transformer = Transformer.from_crs('EPSG:4326', metric_crs, always_xy=True)
            x_pts, y_pts = transformer.transform(unique_lon[gid_idx], unique_lat[gid_idx])
            points = np.column_stack([x_pts, y_pts])

            # lon/lat are 1D coordinates on the x/y dims
            grid_lon, grid_lat = np.meshgrid(ds['lon'].values, ds['lat'].values)
            grid_x, grid_y = transformer.transform(grid_lon, grid_lat)
            spdup = ds['spdup'].transpose('y', 'x', 'direction').values
            usable = np.isfinite(spdup).all(axis=2)

            # only ice belongs in the average
            ice = (self.rgi_gdf.loc[self.rgi_gdf['RGIId'] == 'RGI60-' + gid]
                   .to_crs(metric_crs).union_all())
            usable &= shapely.contains_xy(ice, grid_x, grid_y)

            sampled = np.full((len(gid_idx), n_dirs), np.nan)
            if usable.any():
                pixels = np.column_stack([grid_x[usable], grid_y[usable]])
                for d in range(n_dirs):
                    sampled[:, d], _ = self.cell_mean(points, pixels, spdup[:, :, d][usable])

            # cells too fine to catch a grid cell take the nearest ice pixel
            empty = ~np.isfinite(sampled).all(axis=1)
            if empty.any() and usable.any():
                nn = cKDTree(pixels).query(points[empty], workers=-1)[1]
                for d in range(n_dirs):
                    sampled[empty, d] = spdup[:, :, d][usable][nn]
            elif empty.any():
                target_y = xr.DataArray(unique_lat[gid_idx][empty], dims='points')
                target_x = xr.DataArray(unique_lon[gid_idx][empty], dims='points')
                selected = ds.sel(lon=target_x, lat=target_y, method='nearest')
                sampled[empty] = selected['spdup'].values.T

            spdup_n[gid_idx] = sampled

            ds.close()

        missing = len(np.where(np.isnan(spdup_n).any(axis=1))[0])
        assert missing == 0, f'Missing wind data for {missing} unique locations'

        self.spdup_n = spdup_n[self.point_to_unique_idx]

        if self.params.debug:
            print('~ Loaded wind fields from preprocessed ncs')
        return

    def get_ice_albedo(self):
        """
        Samples each unique point location's ice albedo from a
        per-glacier ice albedo GeoTIFF (params.ice_albedo_fn). The
        value is the mean over the point's Voronoi cell.

        Only called when params.option_ice_albedo_tif is True.
        """
        unique_first, unique_rgiid = self.unique_point_locations()
        N_UNIQUE = len(unique_first)
        unique_lat = self.lat_n[unique_first]
        unique_lon = self.lon_n[unique_first]
        ice_albedo_n = np.zeros(N_UNIQUE)

        for gid in np.unique(unique_rgiid):
            gid_idx = np.where(unique_rgiid == gid)[0]

            fn = self.params.ice_albedo_fn.format(gid=gid)
            da = rxr.open_rasterio(fn).squeeze().drop_vars('band')

            transformer = Transformer.from_crs("EPSG:4326", da.rio.crs, always_xy=True)
            x_pts, y_pts = transformer.transform(unique_lon[gid_idx], unique_lat[gid_idx])

            values = da.values.astype(float)
            nodata = da.rio.nodata
            if nodata is not None:
                values = np.where(values == nodata, np.nan, values)
            grid_x, grid_y = np.meshgrid(da.x.values, da.y.values)
            valid = np.isfinite(values)

            points = np.column_stack([x_pts, y_pts])
            sampled = np.full(len(gid_idx), np.nan)

            if valid.any() and len(points):
                pixels = np.column_stack([grid_x[valid], grid_y[valid]])
                sampled, _ = self.cell_mean(points, pixels, values[valid])

            # cells that catch no valid pixel take the nearest ice pixel
            empty = ~np.isfinite(sampled)
            if empty.any() and valid.any():
                nn = cKDTree(pixels).query(points[empty], workers=-1)[1]
                sampled[empty] = values[valid][nn]

            ice_albedo_n[gid_idx] = np.nan_to_num(sampled, nan=self.params.albedo_ice)

            da.close()

        if self.params.debug:
            print('~ Loaded ice albedo from preprocessed tifs')

        return ice_albedo_n[self.point_to_unique_idx]

    def get_debris_meltfactor(self):
        """
        Samples each unique point location's sub-debris melt enhancement
        factor (Rounce et al., 2021) from a per-glacier GeoTIFF
        (params.debris_fn), capped at params.debris_max_meltfactor. The
        value is the mean over the point's Voronoi cell, with on-glacier
        pixels outside the debris extent counted as clean ice (1).
        Glaciers without a file are debris-free.

        Stores debris_meltfactor_n (N_POINTS,) to self.

        Only called when params.option_debris is True.
        """
        unique_first, unique_rgiid = self.unique_point_locations()
        unique_lat = self.lat_n[unique_first]
        unique_lon = self.lon_n[unique_first]
        meltfactor_n = np.ones(len(unique_first))

        for gid in np.unique(unique_rgiid):
            # files drop the region's leading zero (1.15645, not 01.15645)
            # and end in either _meltfactor or _meltfactor_extrap
            fns = glob.glob(self.params.debris_fn.format(gid=gid.lstrip('0')))
            if not fns:
                continue
            gid_idx = np.where(unique_rgiid == gid)[0]

            da = rxr.open_rasterio(fns[0]).squeeze().drop_vars('band')

            transformer = Transformer.from_crs("EPSG:4326", da.rio.crs, always_xy=True)
            x_pts, y_pts = transformer.transform(unique_lon[gid_idx], unique_lat[gid_idx])
            points = np.column_stack([x_pts, y_pts])

            # nodata is ice without debris
            values = da.values.astype(float)
            values = np.where(values == da.rio.nodata, 1.0, values)
            values = np.minimum(values, self.params.debris_max_meltfactor)

            grid_x, grid_y = np.meshgrid(da.x.values, da.y.values)
            ice = (self.rgi_gdf.loc[self.rgi_gdf['RGIId'] == 'RGI60-' + gid]
                   .to_crs(da.rio.crs).union_all())
            on_ice = shapely.contains_xy(ice, grid_x, grid_y)
            pixels = np.column_stack([grid_x[on_ice], grid_y[on_ice]])

            sampled, _ = self.cell_mean(points, pixels, values[on_ice])

            # cells that catch no pixel take the nearest ice pixel
            empty = ~np.isfinite(sampled)
            if empty.any():
                nn = cKDTree(pixels).query(points[empty], workers=-1)[1]
                sampled[empty] = values[on_ice][nn]

            meltfactor_n[gid_idx] = sampled

            da.close()

        self.debris_meltfactor_n = meltfactor_n[self.point_to_unique_idx]

        if self.params.debug:
            print('~ Loaded sub-debris melt factors from tifs')
        return

    def get_initial_ice_thickness(self):
        """
        Samples each point's initial ice thickness from a per-glacier
        ice-thickness GeoTIFF (params.thickness_fn) and derives a fixed 
        bed elevation (elev_n - thickness_n).

        Called when params.option_dynamics or params.option_ice_thickness_tif
        is True.
        """
        N_POINTS = self.N_POINTS
        thickness_n = np.zeros(N_POINTS)

        for gid in np.unique(self.rgiid_n):
            gid_idx = np.where(self.rgiid_n == gid)[0]

            fn = self.params.thickness_fn.format(gid=gid)
            da = rxr.open_rasterio(fn).squeeze().drop_vars('band')

            transformer = Transformer.from_crs("EPSG:4326", da.rio.crs, always_xy=True)
            x_pts, y_pts = transformer.transform(self.lon_n[gid_idx], self.lat_n[gid_idx])
            target_x = xr.DataArray(x_pts, dims='points')
            target_y = xr.DataArray(y_pts, dims='points')

            selected = da.sel(x=target_x, y=target_y, method='nearest')
            thickness_n[gid_idx] = np.nan_to_num(selected.values, nan=0.0)

            da.close()

        # fixed for the whole run: initial ice volume and bedrock topography
        self.thickness_n = np.maximum(thickness_n, 0.0)
        self.bed_n = self.elev_n - self.thickness_n
        return

    def validate_terrain_data(self):
        """
        Validates the spatial inputs do not
        contain nans and are the correct length
        """
        names = ['lat_n','lon_n','elev_n','slope_n','aspect_n']
        for name in names:
            input_array = getattr(self, name)
            missing = len(np.where(np.isnan(input_array))[0])
            missing_str = f'Missing {name[:-2]} data for {missing} points'
            assert ~np.any(np.isnan(input_array)), missing_str

            wrong_len = (f'Wrong length in {name}\n'
                         f'Should be {self.N_POINTS}; is {len(input_array)}')
            assert len(input_array) == self.N_POINTS, wrong_len

        self.get_median_elevation()
        self.get_precip_taper()

        # make sure passed parameter arrays are the correct length
        for k, v in vars(self.params).items():
            if isinstance(v, np.ndarray) and len(v) > 1:
                assert len(v) == self.N_POINTS, \
                    f"Parameter '{k}' has length {len(v)} but expected 1 or {self.N_POINTS}"

        elapsed = time.time()-self.start_time
        if elapsed < 60:
            unit = 's'
        elif elapsed < 3600:
            elapsed /= 60 
            unit = 'min'
        else:
            elapsed /= 3600
            unit = 'hr'
        if self.params.debug:
            print(f"~ Terrain processing of {self.N_POINTS} points complete in {elapsed:.1f} {unit}")
        return