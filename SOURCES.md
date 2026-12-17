# Sources and attribution

## Study materials

The HAMP-PRM implementation follows [Pilania and Gupta, Humanoids 2014](https://pilaniav.github.io/PdfFiles/PilaniaAndGuptaHumanoids-14.pdf). The adaptation uses the study rover, a stowed navigation prefix, common task constraints and an outer scheduler over entry and terminal pairs. The PRM for fixed-base arm queries uses OMPL.

## External software

[OMPL](https://github.com/ompl/ompl) 1.7.0, revision `eabb4d0f825666e4553a2ec0ecb9c7a5a33637dd`. See the [upstream notice](src/hamp/native/OMPL_LICENSE.txt) for the three-clause BSD terms covering OMPL. The native directory contains the task adapter, historical source patch and build script. Third-party notices apply to their respective components. This distribution specifies no additional reuse licence for the authors' material.

## NASA lunar terrain

NASA Planetary Geodynamics Data Archive, [product 78](https://pgda.gsfc.nasa.gov/products/78), Lunar Orbiter Laser Altimeter, Site01 (Connecting ridge), 5 m grid. See Barker et al. (2021), *Planetary and Space Science* 203, 105119, [doi:10.1016/j.pss.2020.105119](https://doi.org/10.1016/j.pss.2020.105119).

| Native GeoTIFF | SHA-256 of the input used |
|---|---|
| [Site01_final_adj_5mpp_surf.tif](https://pgda.gsfc.nasa.gov/data/LOLA_5mpp/Site01/Site01_final_adj_5mpp_surf.tif) | 3ba7b97cb00a2bcf21189c3aeb535f65afc21207154ab9f0d43c5bdc1f7e747e |
| [Site01_final_adj_5mpp_ldec.tif](https://pgda.gsfc.nasa.gov/data/LOLA_5mpp/Site01/Site01_final_adj_5mpp_ldec.tif) | 16d6ed21020ad48fa71d94e7437492acf5bf04118f52bcd292f57f22ead4cd23 |

Only the 12 selected height and count windows are needed for planning and included in the relevant snapshots. To verify each grid against the original rasters, place both TIFFs in one directory, install tifffile and run the following from the project root.

```bash
python -m pip install tifffile==2023.4.12
python tools/verify_tiles.py /path/to/tiffs
```
