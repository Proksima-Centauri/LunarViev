"""Load and cache the GPU-friendly equirectangular lunar color texture."""
from functools import lru_cache
import os
from pathlib import Path
import tempfile
import warnings

import pyvista as pv

from globe import (LUNAR_TEXTURE_HEIGHT, LUNAR_TEXTURE_POLE_PADDING,
                   LUNAR_TEXTURE_WIDTH)

_TEXTURE_DIR = Path(__file__).resolve().parent / 'data' / 'moon' / 'texture'
_SOURCE = _TEXTURE_DIR / 'lunar_global_2025.tif'
_OPTIMIZED = _TEXTURE_DIR / 'lunar_global_2025_gpu.jpg'
_BUNDLED = (Path(__file__).resolve().parent / 'assets' / 'moon'
            / 'lunar_global_2025_gpu.jpg')
_WIDTH, _HEIGHT = LUNAR_TEXTURE_WIDTH, LUNAR_TEXTURE_HEIGHT
_DATA_HEIGHT = _HEIGHT - 2 * LUNAR_TEXTURE_POLE_PADDING


def _prepare_optimized_texture():
    if _OPTIMIZED.is_file():
        if not _SOURCE.is_file() or _OPTIMIZED.stat().st_mtime_ns >= _SOURCE.stat().st_mtime_ns:
            return _OPTIMIZED
    if not _SOURCE.is_file():
        if _BUNDLED.is_file():
            return _BUNDLED
        raise FileNotFoundError(f'Lunar color texture not found: {_SOURCE}')

    import numpy as np
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.errors import NotGeoreferencedWarning
    from rasterio.windows import Window

    with tempfile.NamedTemporaryFile(
        prefix=f'{_OPTIMIZED.stem}.', suffix='.jpg', dir=_TEXTURE_DIR, delete=False,
    ) as temporary:
        temporary_path = Path(temporary.name)

    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', NotGeoreferencedWarning)
            with rasterio.open(_SOURCE) as source:
                if (source.count != 3 or source.dtypes != ('uint16',) * 3
                        or source.width != 2 * source.height):
                    raise ValueError(f'Unexpected lunar texture format: {_SOURCE}')
                with rasterio.open(
                    temporary_path, 'w', driver='JPEG', width=_WIDTH, height=_HEIGHT,
                    count=3, dtype='uint8', quality=94, photometric='RGB',
                ) as target:
                    for top in range(0, _DATA_HEIGHT, 64):
                        rows = min(64, _DATA_HEIGHT - top)
                        window = Window(
                            0, top * source.height / _DATA_HEIGHT, source.width,
                            rows * source.height / _DATA_HEIGHT,
                        )
                        samples = source.read(
                            out_shape=(3, rows, _WIDTH), window=window,
                            resampling=Resampling.average,
                        )
                        rgb = ((samples.astype(np.uint32) * 255 + 32767) // 65535).astype(
                            np.uint8)
                        if top == 0:
                            rgb[:, 0, :] = np.rint(
                                rgb[:, 0, :].mean(axis=1, keepdims=True)).astype(np.uint8)
                            north_pole = rgb[:, :1, :]
                            target.write(
                                np.repeat(north_pole, LUNAR_TEXTURE_POLE_PADDING, axis=1),
                                window=Window(0, 0, _WIDTH, LUNAR_TEXTURE_POLE_PADDING),
                            )
                        if top + rows == _DATA_HEIGHT:
                            rgb[:, -1, :] = np.rint(
                                rgb[:, -1, :].mean(axis=1, keepdims=True)).astype(np.uint8)
                            south_pole = rgb[:, -1:, :]
                        target.write(
                            rgb, window=Window(0, top + LUNAR_TEXTURE_POLE_PADDING, _WIDTH, rows),
                        )
                        if top + rows == _DATA_HEIGHT:
                            target.write(
                                np.repeat(south_pole, LUNAR_TEXTURE_POLE_PADDING, axis=1),
                                window=Window(0, LUNAR_TEXTURE_POLE_PADDING + _DATA_HEIGHT,
                                              _WIDTH, LUNAR_TEXTURE_POLE_PADDING),
                            )
        os.replace(temporary_path, _OPTIMIZED)
    finally:
        temporary_path.unlink(missing_ok=True)
    return _OPTIMIZED


@lru_cache(maxsize=1)
def lunar_color_texture():
    """Return one shared mipmapped texture, preparing a reduced copy only if needed."""
    texture = pv.read_texture(str(_prepare_optimized_texture()))
    texture.interpolate = True
    texture.mipmap = True
    texture.repeat = True
    texture.SetMaximumAnisotropicFiltering(8.0)
    return texture
