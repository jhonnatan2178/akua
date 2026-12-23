"""Compare the MDN with the red-band formula and boosted trees.

    python -m experiments.compare_mdn provider      # test on unseen data providers
    python -m experiments.compare_mdn random        # random split, which looks better than it should
Add --noise 1 to train with simulated atmospheric correction errors.
"""
import argparse

import numpy as np
from sklearn.model_selection import GroupKFold, KFold

from akua_global import gloria, lagoon
from akua_global.mdn import MDN
from akua_global.model import NAMES, Boosted, Nechad, scores

a = argparse.ArgumentParser()
a.add_argument("split", choices=["provider", "random"])
a.add_argument("--noise", type=float, default=0)
a = a.parse_args()
T = ["tss", "chla", "turbidity"]
d = gloria.banded("S2")
d = d[(d[NAMES] > 0).all(axis=1)].reset_index(drop=True)
X, Y = d[NAMES].to_numpy(float), d[T].where(d[T] > 0).to_numpy(float)
cv = GroupKFold(10).split(X, groups=d.provider) if a.split == "provider" else KFold(10, shuffle=True, random_state=0).split(X)
tests = [t for _, t in cv]
W = np.ones((len(tests) + 1, len(X)))                 # the last split trains on everything, for the lagoon
for i, t in enumerate(tests):
    W[i, t] = 0
mdn = MDN(noise=a.noise).fit(X, Y, W)
Q = np.full((3, *Y.shape), np.nan)
for i, t in enumerate(tests):
    Q[:, t] = mdn.predict(X[t], split=i)


def line(name, y, p, low=None, high=None):
    s = scores(y, p)
    r = f"  {name:9s} typical error {s['median_error_pct']:4.0f}%   r2 (log) {s['r2_log']:5.2f}"
    print(r if low is None else r + f"   inside its range {((y >= low) & (y <= high)).mean():.0%} (should be 68%)")


print(f"{len(X)} GLORIA spectra, split by {a.split}, noise {a.noise}")
for j, t in enumerate(T):
    m, y = np.isfinite(Y[:, j]), Y[:, j]
    print(t)
    line("MDN", y[m], Q[1, m, j], Q[0, m, j], Q[2, m, j])
    for name, C in (("Red band", Nechad), ("Boosted", Boosted)):
        if t == "chla" and C is Nechad:
            continue
        p = np.full(len(X), np.nan)
        for te in tests:
            tr, b = np.setdiff1d(np.flatnonzero(m), te), te[m[te]]
            if len(b):
                p[b] = C().fit(X[tr], y[tr]).predict(X[b])
        line(name, y[m], p[m])
L, _ = lagoon.load("Pajarales, Sentinel-2")
q = mdn.predict(L[NAMES].to_numpy(float), split=len(tests))[:, :, 0]
print(f"Pajarales lagoon, tss, {len(L)} ACOLITE pairs")
line("MDN", L.tss.to_numpy(), q[1], q[0], q[2])
