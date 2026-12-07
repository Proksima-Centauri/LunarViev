# Third-party notices

## Lunar color texture

`assets/moon/lunar_global_2025_gpu.jpg` is the optimized 16K JPEG version of
the NASA lunar global color map used by the globe view. NASA's
[Images and Media Usage Guidelines](https://www.nasa.gov/nasa-brand-center/images-and-media/)
say NASA imagery generally is not subject to copyright in the United States,
subject to those guidelines and any third-party rights identified for specific
content. NASA should be credited as the source, and use must not imply NASA
endorsement. This notice is not a blanket rights grant or legal advice.

## Python dependencies

The direct dependencies declared in `requirements.txt` are separate works and
retain their own licenses:

| Package (version checked) | License reported by the package distribution |
| --- | --- |
| NumPy (2.5.5) | BSD-3-Clause, 0BSD, MIT, Zlib, and CC0-1.0 (component-specific) |
| Glymur (0.14.8) | MIT |
| PyVista (0.49.3) | MIT |
| Rasterio (1.5.2) | BSD-3-Clause |

These packages and their transitive dependencies are installed separately; no
dependency source code is vendored in this repository. Consult each installed
distribution for its complete license text and notices. The MIT license in
`LICENSE` applies only to the project's original software and documentation.

## Data not included

SLDEM2015, LOLA elevation files, and the HYG star catalog are not bundled.
Their licenses and usage conditions remain those of their respective sources.
