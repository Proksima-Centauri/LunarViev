"""Windowed access to the LOLA polar stereographic DEMs."""
from collections import OrderedDict
import math
import os
import sys

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.windows import Window

from globe import R_MOON
from i18n import tr

LAT_MIN = 60.0
HEIGHT_SCALE = 2.0
MAX_CACHED_BLOCKS = 8
GDAL_CACHE_BYTES = 16 * 1024 * 1024
SAMPLE_CHUNK_SIZE = 65_536


class LolaPolar:
    """Lazy, bounded-memory sampler for a polar LOLA GeoTIFF."""

    def __init__(self, path, hemisphere):
        self.path = path
        self._hemisphere = hemisphere
        self._name = 'North' if hemisphere > 0 else 'South'
        self._env = None
        self._dataset = None
        self._blocks = OrderedDict()
        self._overview_factors = ()
        self._block_height = 0
        self._block_width = 0
        self._scale = 1.0
        self._offset = 0.0
        self._unit_to_km = 0.001
        self._nodata = None
        self._radius = R_MOON * 1000.0

    def _open(self):
        if self._dataset is not None:
            return
        if not os.path.isfile(self.path):
            raise FileNotFoundError(f'LOLA {self._name} GeoTIFF not found: {self.path}')

        self._env = rasterio.Env(GDAL_CACHEMAX=GDAL_CACHE_BYTES)
        self._env.__enter__()
        dataset = None
        try:
            dataset = rasterio.open(self.path)
            params = dataset.crs.to_dict() if dataset.crs else {}
            if (dataset.count != 1 or params.get('proj') != 'stere'
                    or abs(float(params.get('lat_0', 0.0)) - self._hemisphere * 90.0) > 1e-8
                    or abs(float(params.get('lon_0', 0.0))) > 1e-8
                    or abs(float(params.get('x_0', 0.0))) > 1e-8
                    or abs(float(params.get('y_0', 0.0))) > 1e-8):
                raise ValueError(
                    f'LOLA {self._name} must use a {self._name.lower()}-polar stereographic CRS')

            radius = float(params.get('R', params.get('a', 0.0)))
            if not math.isclose(radius, self._radius, rel_tol=0.0, abs_tol=1.0):
                raise ValueError(f'Unexpected LOLA lunar sphere radius: {radius:g} m')

            transform = dataset.transform
            if transform.b != 0.0 or transform.d != 0.0 or transform.a <= 0.0 or transform.e >= 0.0:
                raise ValueError('Unsupported rotated or inverted LOLA GeoTIFF transform')
            self._dataset = dataset
            self._radius = radius
            self._block_height, self._block_width = dataset.block_shapes[0]
            self._overview_factors = tuple(sorted(dataset.overviews(1)))
            self._scale = dataset.scales[0] or 1.0
            self._offset = dataset.offsets[0] or 0.0
            self._nodata = dataset.nodata
            unit = (dataset.units[0] or '').lower()
            history = dataset.tags().get('NC_GLOBAL#history', '')
            if not unit and '1000.0 MUL' in history:
                unit = 'm'
            if unit in ('m', 'meter', 'meters', 'metre', 'metres'):
                self._unit_to_km = 0.001
            elif unit in ('km', 'kilometer', 'kilometers', 'kilometre', 'kilometres'):
                self._unit_to_km = 1.0
            else:
                raise ValueError(f'Unsupported or missing LOLA height unit: {unit or "unknown"}')
            print(tr('lola_loaded', hemisphere=self._name, resolution=abs(transform.a),
                     blocks=MAX_CACHED_BLOCKS))
        except Exception as exc:
            if dataset is not None:
                dataset.close()
            self._env.__exit__(type(exc), exc, exc.__traceback__)
            self._env = None
            raise

    def close(self):
        if self._dataset is not None:
            self._dataset.close()
            self._dataset = None
        self._blocks.clear()
        if self._env is not None:
            self._env.__exit__(None, None, None)
            self._env = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    def _read_block(self, factor, block_row, block_col):
        key = (factor, block_row, block_col)
        cached = self._blocks.get(key)
        if cached is not None:
            self._blocks.move_to_end(key)
            return cached

        dataset = self._dataset
        out_row = block_row * self._block_height
        out_col = block_col * self._block_width
        out_height = min(self._block_height,
                         math.ceil((dataset.height - out_row * factor) / factor))
        out_width = min(self._block_width,
                        math.ceil((dataset.width - out_col * factor) / factor))
        window = Window(out_col * factor, out_row * factor,
                        out_width * factor, out_height * factor)
        block = dataset.read(
            1, window=window, out_shape=(out_height, out_width),
            resampling=Resampling.bilinear,
        )
        if self._nodata is not None:
            if math.isnan(self._nodata):
                block[~np.isfinite(block)] = np.nan
            else:
                block[block == self._nodata] = np.nan
        block = ((block.astype(np.float32, copy=False) * self._scale + self._offset)
                 * self._unit_to_km)
        self._blocks[key] = block
        self._blocks.move_to_end(key)
        while len(self._blocks) > MAX_CACHED_BLOCKS:
            self._blocks.popitem(last=False)
        return block

    def _read_pixels(self, rows, cols, factor):
        output = np.full(rows.shape, np.nan, dtype=np.float32)
        flat_rows, flat_cols = rows.ravel(), cols.ravel()
        flat_output = output.ravel()
        block_rows = flat_rows // self._block_height
        block_cols = flat_cols // self._block_width
        blocks_per_row = math.ceil(math.ceil(self._dataset.width / factor) /
                                   self._block_width)
        block_ids = block_rows * blocks_per_row + block_cols
        order = np.argsort(block_ids)
        sorted_ids = block_ids[order]
        boundaries = np.r_[0, np.flatnonzero(np.diff(sorted_ids)) + 1, order.size]
        for start, stop in zip(boundaries[:-1], boundaries[1:]):
            indices = order[start:stop]
            block_id = int(sorted_ids[start])
            block_row, block_col = divmod(block_id, blocks_per_row)
            block = self._read_block(factor, block_row, block_col)
            local_rows = flat_rows[indices] % self._block_height
            local_cols = flat_cols[indices] % self._block_width
            valid = (local_rows < block.shape[0]) & (local_cols < block.shape[1])
            flat_output[indices[valid]] = block[local_rows[valid], local_cols[valid]]
        return output

    def _sample_points(self, lat, lon, factor):
        lat_rad = np.radians(lat)
        lon_rad = np.radians(lon)
        rho = 2.0 * self._radius * np.tan(
            (np.pi / 2.0 - self._hemisphere * lat_rad) / 2.0)
        x = rho * np.sin(lon_rad)
        y = -self._hemisphere * rho * np.cos(lon_rad)
        transform = self._dataset.transform
        col = (x - transform.c) / transform.a - 0.5
        row = (y - transform.f) / transform.e - 0.5
        col = (col + 0.5) / factor - 0.5
        row = (row + 0.5) / factor - 0.5
        overview_width = math.ceil(self._dataset.width / factor)
        overview_height = math.ceil(self._dataset.height / factor)
        col = np.clip(col, 0.0, overview_width - 1.0)
        row = np.clip(row, 0.0, overview_height - 1.0)
        col0 = np.floor(col).astype(np.int64)
        row0 = np.floor(row).astype(np.int64)
        col1 = np.minimum(col0 + 1, overview_width - 1)
        row1 = np.minimum(row0 + 1, overview_height - 1)
        tx, ty = col - col0, row - row0

        samples = (
            self._read_pixels(row0, col0, factor),
            self._read_pixels(row0, col1, factor),
            self._read_pixels(row1, col0, factor),
            self._read_pixels(row1, col1, factor),
        )
        weights = ((1.0 - tx) * (1.0 - ty), tx * (1.0 - ty),
                   (1.0 - tx) * ty, tx * ty)
        total = np.zeros(col.shape, dtype=np.float64)
        weight_sum = np.zeros(col.shape, dtype=np.float64)
        for sample, weight in zip(samples, weights):
            valid = np.isfinite(sample)
            total[valid] += sample[valid] * weight[valid]
            weight_sum[valid] += weight[valid]
        heights = np.full(col.shape, np.nan, dtype=np.float32)
        valid = weight_sum > 0.0
        # Match the LOLA mosaic's half-scale elevations to SLDEM at the 60-degree seam.
        heights[valid] = (total[valid] / weight_sum[valid] * HEIGHT_SCALE).astype(np.float32)
        return heights

    def height_at(self, lat, lon, target_ppd=None):
        """Return LOLA elevations in km; non-polar or NoData points are NaN."""
        lat, lon = np.broadcast_arrays(np.asarray(lat, dtype=np.float64),
                                       np.asarray(lon, dtype=np.float64))
        output = np.full(lat.shape, np.nan, dtype=np.float32)
        geographic = (np.isfinite(lat) & np.isfinite(lon)
                      & (self._hemisphere * lat >= LAT_MIN)
                      & (self._hemisphere * lat <= 90.0))
        indices = np.flatnonzero(geographic)
        if indices.size == 0:
            return output

        self._open()
        if target_ppd is None or target_ppd >= 512.0:
            factor = 1
        else:
            desired = max(1, 2 ** int(np.floor(np.log2(512.0 / target_ppd))))
            factors = [item for item in self._overview_factors if item <= desired]
            factor = max(factors, default=1)

        flat_output = output.ravel()
        flat_lat, flat_lon = lat.ravel(), lon.ravel()
        for start in range(0, indices.size, SAMPLE_CHUNK_SIZE):
            chunk = indices[start:start + SAMPLE_CHUNK_SIZE]
            flat_output[chunk] = self._sample_points(flat_lat[chunk], flat_lon[chunk], factor)
        return output


class LolaNorth(LolaPolar):
    """Lazy sampler for the North Polar LOLA GeoTIFF."""

    def __init__(self, path):
        super().__init__(path, hemisphere=1)


class LolaSouth(LolaPolar):
    """Lazy sampler for the South Polar LOLA GeoTIFF."""

    def __init__(self, path):
        super().__init__(path, hemisphere=-1)
