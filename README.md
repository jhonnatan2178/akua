# AKUA

AKUA estimates suspended solids, turbidity and chlorophyll-a from Sentinel-2 images. Local field samples are often too few to calibrate a reliable model, so AKUA learns from measurements collected around the world and works in a new place without local data.

![The AKUA app](docs/app.png)

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py
```

The app opens with an example. You can also upload a table of reflectance, or an ACOLITE L2R or L2W file with a list of sample points. Each estimate comes with a range that should contain the true value about two times in three.

## How well it works

Typical error is the median ratio between estimate and measurement: 65% means the estimate is typically within a factor of 1.65.

**On data providers the model never saw** (GLORIA, simulated Sentinel-2 bands):

| Variable | Typical error | Samples | Providers |
|---|---|---|---|
| Chlorophyll-a | 42% | 4,665 | 39 |
| Turbidity | 74% | 1,185 | 8 |
| Suspended solids | 76% | 4,285 | 34 |

**Suspended solids on two Colombian lagoons, with real satellite images:**

| Lagoon and satellite | Samples | Global model, no local data | Model trained on that lagoon |
|---|---|---|---|
| Pajarales, Sentinel-2 | 101 | 65% | 65% |
| Pajarales, Landsat 8 | 110 | 137% | 68% |
| Ciénaga Grande, Landsat 8 | 74 | 222% | 64% |

Lagoon models are scored on dates they had not seen. For Sentinel-2, the global model matches local training without using any local samples, and 68% of the measurements fall inside its range. For Landsat 8 it underestimates strongly, so the app offers Sentinel-2 only.

## Limits

- The errors are large. Use the estimates to compare places and dates, not as a replacement for laboratory values.
- On the lagoon, water below about 15 mg/L is overestimated. In the global data, values above about 200 mg/L are underestimated.
- Only suspended solids were checked on real satellite images. Turbidity and chlorophyll-a were tested on field spectra, without atmospheric correction errors.
- The choice of a simple red-band model for suspended solids took the lagoon results into account, so those are not a fully independent test. Inside GLORIA, a boosted tree model scored better (61%).

## Method

1. GLORIA spectra are averaged into satellite bands using each sensor's spectral response. Spectra with quality flags are removed, except the oxygen-band flag, which does not affect these bands.
2. Suspended solids and turbidity use the Nechad et al. (2010) red-band equation. Chlorophyll-a uses boosted trees on bands and band ratios.
3. Whole data providers are held out for testing. Random splits look much better (41% instead of 61% for the boosted suspended solids model) but do not show how a model behaves somewhere new.
4. With at least 20 local samples from 5 dates, the app can apply a one-number local correction. It is scored on dates that were not used to compute it.

Rebuild the training tables from the original [GLORIA download](https://doi.org/10.1594/PANGAEA.948492):

```bash
python -m akua_global.gloria path/to/GLORIA_2022
```

Run the tests:

```bash
pip install pytest
pytest
```

## In development: a model that knows when it is unsure

The question: can a globally trained mixture density network (MDN) tell when it is wrong, in a tropical lagoon it has never seen? The app does not use any of this yet.

```bash
pip install -r requirements-research.txt
```

**First experiment.** `akua_global/mdn.py` is trained on GLORIA and tested on unseen data providers. See [experiments/README.md](experiments/README.md) for results. It is slightly better than the other models for chlorophyll-a and suspended solids, but not on the lagoon, and its ranges are too narrow in new places.

**Next: learn from real satellite images.** `akua_global/pair.py` pairs 83,753 field sample days (GEMStat lakes, reservoirs and wetlands, plus the Colombian lagoons) with harmonized Landsat 8/9 and Sentinel-2 images. You need a Google Cloud project with [Earth Engine](https://earthengine.google.com) enabled.

```bash
python -m akua_global.pair test --project YOUR_PROJECT
```

This checks 30 samples and saves nothing. If the reflectance values look right, send the full set to your Google Drive:

```bash
python -m akua_global.pair export --project YOUR_PROJECT
```

Download the `akua_matchups` folder from Drive when `status` shows every task as completed, then build one table:

```bash
python -m akua_global.pair join path/to/akua_matchups
```

## Earlier desktop version

The `AKUA` folder holds the first version: a Tkinter tool (in Spanish) that searches Google Earth Engine for Sentinel-2 scenes near each sample and runs ACOLITE. It does not run from start to finish. Known gaps:

- [ ] `core/preprocess.py` and `apps/gui_app.py` use fixed Windows paths for ACOLITE and the study-area shapefile.
- [ ] `core/pipeline.py` compares Earth Engine image IDs with `.SAFE` names, which use a different format, so no scene matches.
- [ ] `core/pipeline.py` passes a `.SAFE` folder to a function that looks for `.SAFE` folders inside it.
- [ ] Column names differ between steps: `fecha_insitu` and `fecha`, `CHL_sat` and `CHL`, `fecha_sat` and `date`.
- [ ] Automatic download is switched off. The code targets the Copernicus Open Access Hub, which has closed.
- [ ] `main.py` is an earlier interface and imports modules that are not in this repository.

## Related work

The sediment calibration and transfer study for the same lagoon is in [CGSM-TSS-Analysis](https://github.com/jhonnatan2178/CGSM-TSS-Analysis).

## Data and third-party software

- Training data: Lehmann et al. (2023), GLORIA, *Scientific Data* 10, 100, https://doi.org/10.1038/s41597-023-01973-y. The tables in `data/gloria` are derived from it by band averaging and filtering, under CC BY 4.0.
- Field samples: UNEP GEMS/Water Global Freshwater Quality Archive v3, https://zenodo.org/records/18459694, CC BY 4.0. `data/gemstat/samples.csv.gz` is a cleaned subset: surface samples from lakes, reservoirs and wetlands since April 2013, one row per station and day. Values beyond a detection limit are removed and listed in `beyond_limit`, so low values are under-represented. Chlorophyll-a is converted to mg/m³.
- Spectral responses in `akua_global/rsr` come from ACOLITE.
- `AKUA/EXTERNAL` contains ACOLITE, which is distributed under the GNU General Public License v3. See `LICENCE.txt` in that folder.
