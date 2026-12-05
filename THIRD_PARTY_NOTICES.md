# Third-party notices

## Bundled 3D model

The Space Shuttle (D) GLB is a repackaged NASA 3D Resources model. See
[`assets/spaceships/nasa-models/LICENSES.md`](assets/spaceships/nasa-models/LICENSES.md)
for source, attribution, and usage qualifications. The root MIT license does
not apply to this asset.

## Python dependencies

The direct dependencies declared in `requirements.txt` are separate works and
retain their own licenses:

| Package (version checked) | License reported by the package distribution |
| --- | --- |
| NumPy (2.5.5) | BSD-3-Clause, 0BSD, MIT, Zlib, and CC0-1.0 (component-specific) |
| Glymur (0.14.8) | MIT |
| PyVista (0.49.3) | MIT |
| meshoptimizer (0.2.30a0) | MIT |
| Rasterio (1.5.2) | BSD-3-Clause |

These packages and their transitive dependencies are installed separately; no
dependency source code is vendored in this repository. Consult each installed
distribution for its complete license text and notices. The MIT license in
`LICENSE` applies only to the project's original software and documentation.

## Data not included

SLDEM2015, LOLA elevation files, and the HYG star catalog are not bundled.
Their licenses and usage conditions remain those of their respective sources.
