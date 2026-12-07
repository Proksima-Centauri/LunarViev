import unittest
from pathlib import Path
from unittest.mock import patch

from lunar_texture import _BUNDLED, _prepare_optimized_texture


class LunarTextureTests(unittest.TestCase):
    def test_bundled_texture_is_used_without_local_source_data(self):
        self.assertTrue(_BUNDLED.is_file())
        with (
            patch('lunar_texture._SOURCE', Path('/missing/lunar-source.tif')),
            patch('lunar_texture._OPTIMIZED', Path('/missing/lunar-cache.jpg')),
        ):
            self.assertEqual(_prepare_optimized_texture(), _BUNDLED)


if __name__ == '__main__':
    unittest.main()
