# AKUA

AKUA is a research prototype for matching Sentinel-2 images with water samples taken in the field. It is being developed for the Ciénaga Grande de Santa Marta, a coastal lagoon in Colombia. The goal is a table that pairs each field measurement with the satellite estimate at the same place, within three days.

## How it works

1. **Load field data.** A desktop window (Tkinter, in Spanish) reads a CSV and lets you choose the latitude, longitude, date and concentration columns.
2. **Filter.** Samples outside the study area, or from before Sentinel-2, are removed.
3. **Find images.** Google Earth Engine is searched for Sentinel-2 scenes within three days of each sample and under 30% cloud.
4. **Correct the atmosphere.** [ACOLITE](https://github.com/acolite/acolite) processes local `.SAFE` scenes with the dark spectrum method and produces suspended matter (Nechad 2016), chlorophyll-a (OC3) and turbidity (Nechad 2009).
5. **Extract.** The mean of a 3×3 pixel window is taken around each sample, and the closest date is kept.
6. **Model.** A random forest can then be trained on the matched table to predict the field concentration.

## Status

The individual steps are written, but the workflow does not yet run from start to finish. Known gaps:

- [ ] `core/preprocess.py` and `apps/gui_app.py` use fixed Windows paths for ACOLITE and the study-area shapefile.
- [ ] `core/pipeline.py` compares Earth Engine image IDs with `.SAFE` names, which use a different format, so no scene matches.
- [ ] `core/pipeline.py` passes a `.SAFE` folder to a function that looks for `.SAFE` folders inside it.
- [ ] Column names differ between steps: `fecha_insitu` and `fecha`, `CHL_sat` and `CHL`, `fecha_sat` and `date`.
- [ ] Automatic download is switched off. The code targets the Copernicus Open Access Hub, which has closed.
- [ ] `main.py` is an earlier interface and imports modules that are not in this repository.

## Using the extraction step

This step works on its own with ACOLITE L2W files. Run it from the `AKUA` folder:

```bash
pip install -r requirements.txt
```

```python
import pandas as pd
from akua.preprocessing.extract_from_acolite import extract_acolite_to_points

samples = pd.DataFrame({
    "lat": [10.80], "lon": [-74.50],
    "fecha": pd.to_datetime(["2023-02-21"]),   # sampling date
    "target": [45.0],                          # measured concentration
})
matches = extract_acolite_to_points("data/processed_acolite", samples)
```

The files must contain `SPM_Nechad2016_665`, `chl_oc3` and `TUR_Nechad2009_665`, and have the date in the file name, as ACOLITE writes it. The result has one row per sample, with the satellite values in `SPM`, `CHL_sat` and `TURB`.

The full workflow also needs an authenticated Google Earth Engine account and GDAL with JPEG 2000 support:

```bash
conda install -c conda-forge gdal libgdal-jp2openjpeg
```

## Structure

```
AKUA/akua/apps/gui_app.py    desktop interface
AKUA/akua/core/              pipeline, ACOLITE runner, image analysis
AKUA/akua/preprocessing/     scene matching and pixel extraction
AKUA/akua/modeling/          dataset, random forest, metrics
AKUA/EXTERNAL/               copy of ACOLITE
```

## Related work

The sediment calibration and transfer study for the same lagoon is in [CGSM-TSS-Analysis](https://github.com/jhonnatan2178/CGSM-TSS-Analysis).

## Third-party software

`AKUA/EXTERNAL` contains ACOLITE, which is distributed under the GNU General Public License v3. See `LICENCE.txt` in that folder.
