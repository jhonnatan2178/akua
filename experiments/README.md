# First MDN experiment

Models trained on GLORIA field spectra averaged to Sentinel-2 bands (5,640 spectra with all four bands). Typical error is the median ratio between estimate and measurement. "In range" is the share of measurements inside the MDN's range, which should be 68%.

**Unseen data providers** (`python -m experiments.compare_mdn provider`)

| Variable | Red band | Boosted trees | MDN | MDN in range | MDN with simulated atmospheric errors | In range |
|---|---|---|---|---|---|---|
| Suspended solids | 77% | 59% | 57% | 59% | 61% | 68% |
| Chlorophyll-a | – | 41% | 38% | 62% | 54% | 73% |
| Turbidity | 74% | 56% | 60% | 42% | 48% | 65% |

**Random split** (`python -m experiments.compare_mdn random`): the MDN reaches 41%, 30% and 27%, with 68–72% in range. Samples from the same provider appear in training and testing, so this hides both the error and the overconfidence in new places.

**Pajarales lagoon, suspended solids**, 101 ACOLITE Sentinel-2 pairs: 106% error with 49% in range, or 118% with 36% using simulated errors. The red-band model in the app reaches 65%.

The differences between the MDN and boosted trees are small and come from one seed and little tuning, so they do not show that either is better. Each run takes about two minutes.
