"""Load reduced global SLDEM grids and native-resolution JP2 regions."""
import glob
import os
import re

import numpy as np
import glymur

NATIVE_PPD = 512          # rozdzielczość natywna SLDEM2015 (piksele na stopień)
LAT_MAX = 60              # zasięg danych: 60°S – 60°N
TILE_RE = re.compile(r'(\d{2})([NS])_(\d{2})([NS])_(\d{3})_(\d{3})', re.I)


def parse_tile_name(path):
    """SLDEM2015_512_00N_30N_000_045.JP2 -> (lat_min, lat_max, lon_min, lon_max)."""
    m = TILE_RE.search(os.path.basename(path))
    if not m:
        return None
    a = int(m[1]) * (1 if m[2].upper() == 'N' else -1)
    b = int(m[3]) * (1 if m[4].upper() == 'N' else -1)
    return min(a, b), max(a, b), int(m[5]), int(m[6])


def read_label(path):
    """Skala/offset/nodata z pliku .LBL obok kafelka (jeśli istnieje)."""
    stem = os.path.splitext(path)[0]
    for label in (stem + '.LBL', stem + '.lbl', stem + '_JP2.LBL', stem + '_JP2.lbl'):
        if os.path.exists(label):
            with open(label, errors='ignore') as f:
                txt = f.read()

            def val(key, default):
                m = re.search(rf'^\s*{key}\s*=\s*([-+0-9.Ee]+)', txt, re.M)
                return float(m.group(1)) if m else default
            return val('SCALING_FACTOR', 1.0), val('OFFSET', 0.0), val('MISSING_CONSTANT', None)
    return 1.0, 0.0, None


def _max_levels(jp2):
    for seg in jp2.codestream.segment:
        if hasattr(seg, 'num_res'):
            return seg.num_res
    return 0


def read_tile(path, level):
    """Dekoduje tylko poziom rozdzielczości 2**level (falkowa redukcja JPEG2000 – mało RAM)."""
    jp2 = glymur.Jp2k(path)
    r = min(level, _max_levels(jp2))
    data = jp2[::2 ** r, ::2 ** r] if r > 0 else jp2[:]
    if level > r:                                  # brakujące poziomy – dopróbkowanie
        s = 2 ** (level - r)
        data = data[::s, ::s]
    if data.ndim == 3:
        data = data[..., 0]
    scale, offset, missing = read_label(path)
    h = data.astype(np.float32)
    if missing is not None:
        h[data == missing] = np.nan
    if np.issubdtype(data.dtype, np.signedinteger):
        h[data == np.iinfo(data.dtype).min] = np.nan
    return h * scale + offset


def read_tile_region(path, rows, cols, level=0):
    """Read a window at one JP2 pyramid level; level 0 preserves all source pixels."""
    jp2 = glymur.Jp2k(path)
    resolution = min(level, _max_levels(jp2))
    decoded_step = 2 ** resolution
    requested_step = 2 ** level
    row_slice = slice(rows.start * requested_step, rows.stop * requested_step, decoded_step)
    col_slice = slice(cols.start * requested_step, cols.stop * requested_step, decoded_step)
    data = jp2[row_slice, col_slice]
    if level > resolution:
        extra_step = 2 ** (level - resolution)
        data = data[::extra_step, ::extra_step]
    if data.ndim == 3:
        data = data[..., 0]

    scale, offset, missing = read_label(path)
    heights = data.astype(np.float32)
    if missing is not None:
        heights[data == missing] = np.nan
    if np.issubdtype(data.dtype, np.signedinteger):
        heights[data == np.iinfo(data.dtype).min] = np.nan
    return (heights * scale + offset) / 1000.0


def load_dem_region(folder, lat, lon, half_lat, half_lon, level=0):
    """Read a local SLDEM window in km without decoding whole JP2 tiles.

    The returned tuple is (height array, first global row, first unwrapped column, px/degree).
    """
    if not 0 <= level <= 9:
        raise ValueError('level must be between 0 and 9')
    if half_lat < 0 or half_lon < 0:
        raise ValueError('window half-widths must be non-negative')

    ppd = NATIVE_PPD // 2 ** level
    nrows, ncols = 2 * LAT_MAX * ppd, 360 * ppd
    lat_min = max(-LAT_MAX, lat - half_lat)
    lat_max = min(LAT_MAX, lat + half_lat)
    row_start = max(0, int(np.floor((LAT_MAX - lat_max) * ppd - 0.5)))
    row_stop = min(nrows, int(np.ceil((LAT_MAX - lat_min) * ppd - 0.5)) + 2)
    col_start = int(np.floor((lon - half_lon) * ppd - 0.5))
    col_stop = int(np.ceil((lon + half_lon) * ppd - 0.5)) + 2
    region = np.full((max(0, row_stop - row_start), max(0, col_stop - col_start)),
                     np.nan, np.float32)
    if region.size == 0:
        return np.nan_to_num(region), row_start, col_start, ppd

    covered = np.zeros(region.shape, dtype=bool)
    files = sorted(f for f in glob.glob(os.path.join(folder, '*'))
                   if f.lower().endswith(('.jp2', '.j2k')))
    if not files:
        raise FileNotFoundError(f'Brak plików JP2 w {folder}')

    for path in files:
        box = parse_tile_name(path)
        if box is None:
            continue
        lat0, lat1, lon0, lon1 = box
        tile_row0, tile_row1 = (LAT_MAX - lat1) * ppd, (LAT_MAX - lat0) * ppd
        y0, y1 = max(row_start, tile_row0), min(row_stop, tile_row1)
        if y0 >= y1:
            continue

        tile_col0, tile_col1 = lon0 * ppd, lon1 * ppd
        first_copy = int(np.floor((col_start - tile_col1) / ncols)) + 1
        last_copy = int(np.ceil((col_stop - tile_col0) / ncols)) - 1
        for copy in range(first_copy, last_copy + 1):
            copy_col0, copy_col1 = tile_col0 + copy * ncols, tile_col1 + copy * ncols
            x0, x1 = max(col_start, copy_col0), min(col_stop, copy_col1)
            if x0 >= x1:
                continue

            source_rows = slice(y0 - tile_row0, y1 - tile_row0)
            source_cols = slice(x0 - copy_col0, x1 - copy_col0)
            heights = read_tile_region(path, source_rows, source_cols, level)
            target = (slice(y0 - row_start, y1 - row_start),
                      slice(x0 - col_start, x1 - col_start))
            if heights.shape != region[target].shape:
                raise RuntimeError(f'Nieoczekiwany rozmiar fragmentu JP2: {heights.shape}')
            region[target] = heights
            covered[target] = True

    if not covered.all():
        raise FileNotFoundError('Brak kafelków SLDEM2015 pokrywających lokalny obszar')
    return np.nan_to_num(region, nan=0.0), row_start, col_start, ppd


def load_dem(folder, level=6, cache_dir=None, progress=None):
    """Składa globalną siatkę wysokości [km] (wiersze: 60N -> 60S, kolumny: 0 -> 360E)."""
    ppd = NATIVE_PPD // 2 ** level
    cache = None
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
        cache = os.path.join(cache_dir, f'sldem2015_ppd{ppd}.npy')
        if os.path.exists(cache):
            if progress:
                progress('Wczytywanie pamięci podręcznej')
            return np.load(cache)

    files = sorted(f for f in glob.glob(os.path.join(folder, '*'))
                   if f.lower().endswith(('.jp2', '.j2k')))
    if not files:
        raise SystemExit(f'Brak plików JP2 w {folder}')

    grid = np.full((2 * LAT_MAX * ppd, 360 * ppd), np.nan, np.float32)
    for i, f in enumerate(files, 1):
        if progress:
            progress(f'Kafelek {i}/{len(files)}: {os.path.basename(f)}')
        box = parse_tile_name(f)
        if box is None:
            print(f'  pomijam (nieznana nazwa): {os.path.basename(f)}')
            continue
        lat0, lat1, lon0, lon1 = box
        h = read_tile(f, level)
        h = h[:(lat1 - lat0) * ppd, :(lon1 - lon0) * ppd]
        r0, c0 = (LAT_MAX - lat1) * ppd, lon0 * ppd
        grid[r0:r0 + h.shape[0], c0:c0 + h.shape[1]] = h
        del h

    if np.nanmax(np.abs(grid)) > 50:       # rzeźba Księżyca to ±10 km -> dane były w metrach
        grid /= 1000.0
    grid = np.nan_to_num(grid, nan=0.0)
    if cache:
        np.save(cache, grid)
    return grid
