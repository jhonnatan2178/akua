"""Mixture density network: predicts a distribution for several variables at once, so every estimate has a range.

Written from scratch after the idea in Pahlevan et al. (2020, 2022). Samples with missing variables still train
the ones they have. Several networks are averaged, and `fit` trains many train/test splits in parallel.
"""
import jax
import jax.numpy as jnp
import numpy as np
from scipy.stats import norm

GRID = np.linspace(-6, 6, 481)


class MDN:
    def __init__(self, members=4, parts=5, hidden=64, steps=1500, noise=0.0, seed=0):
        """noise: strength of simulated atmospheric correction error added in training (0 = none)."""
        self.members, self.parts, self.hidden, self.steps, self.noise, self.seed = members, parts, hidden, steps, noise, seed

    def _net(self, p, x):
        z = jnp.log(jnp.maximum(x, 1e-5))
        h = jnp.concatenate([(z - self.mu) / self.sd, (z[..., 1:] - z[..., :-1]) * 2], -1)   # bands and band ratios
        for w, b in p[:-1]:
            h = jax.nn.relu(h @ w + b)
        o, K, n = h @ p[-1][0] + p[-1][1], self.parts, self.n
        shape = (*o.shape[:-1], K, n)
        centre = o[..., K:K + K * n].reshape(shape) + jnp.linspace(-1.5, 1.5, K)[:, None]
        return jax.nn.log_softmax(o[..., :K]), centre, jnp.log(jax.nn.softplus(o[..., K + K * n:].reshape(shape)) + .05)

    def _loss(self, p, x, z, m):
        a, u, s = self._net(p, x)
        lp = -.5 * ((z[:, None] - u) / jnp.exp(s)) ** 2 - s
        return -jax.nn.logsumexp(a + (lp * m[:, None]).sum(-1), -1).sum() / m.sum()

    def fit(self, X, Y, weights=None):
        """X: reflectance (all > 0). Y: one column per variable, NaN when missing. weights: (splits, rows), 0 = held out."""
        X, Y = np.asarray(X, float), np.log(np.asarray(Y, float))
        W = np.ones((1, len(X))) if weights is None else np.asarray(weights, float)
        m = np.isfinite(Y)
        self.mu, self.sd, self.ym, self.ys, self.n = np.log(X).mean(0), np.log(X).std(0), np.nanmean(Y, 0), np.nanstd(Y, 0), Y.shape[1]
        Xj, Z, M, N, nb = jnp.array(X), jnp.array(np.where(m, (Y - self.ym) / self.ys, 0)), jnp.array(m), self.steps, X.shape[1]
        sizes = [nb * 2 - 1, *[self.hidden] * 3, self.parts * (1 + 2 * self.n)]
        haze = jnp.linspace(1.3, .95, nb)                    # shared error, stronger in the blue

        def start(k):
            return [(jax.random.normal(q, (a, b)) * jnp.sqrt(2 / a) * (.1 if b == sizes[-1] else 1), jnp.zeros(b))
                    for q, a, b in zip(jax.random.split(k, len(sizes)), sizes[:-1], sizes[1:])]

        def train(k, w):
            k, q = jax.random.split(k)
            p, cum = start(q), jnp.cumsum(w) / w.sum()
            zero = jax.tree.map(jnp.zeros_like, p)

            def step(state, i):                              # Adam with weight decay
                p, g1, g2, k = state
                k, a, b, e, f = jax.random.split(k, 5)
                j = jnp.searchsorted(cum, jax.random.uniform(a, (256,)))
                x = Xj[j]
                x = x * jnp.exp(self.noise * .1 * jax.random.normal(b, x.shape)) + self.noise * (
                    .003 * jax.random.normal(e, (256, 1)) * haze + .0007 * jax.random.normal(f, x.shape))
                g, lr = jax.grad(self._loss)(p, x, Z[j], M[j]), 1e-3 * (1 + jnp.cos(jnp.pi * i / N))
                g1 = jax.tree.map(lambda o, g: .9 * o + .1 * g, g1, g)
                g2 = jax.tree.map(lambda o, g: .999 * o + .001 * g * g, g2, g)
                p = jax.tree.map(lambda p, a, b: p * (1 - lr * .05) - lr * (a / (1 - .9 ** (i + 1))) / (
                    jnp.sqrt(b / (1 - .999 ** (i + 1))) + 1e-8), p, g1, g2)
                return (p, g1, g2, k), 0
            return jax.lax.scan(step, (p, zero, zero, k), jnp.arange(N))[0][0]

        keys = jax.random.split(jax.random.PRNGKey(self.seed), (len(W), self.members))
        self.params = jax.jit(jax.vmap(jax.vmap(train, (0, None)), (0, 0)))(keys, jnp.array(W))
        return self

    def predict(self, X, quantiles=(.16, .5, .84), split=0):
        """Array (quantiles, rows, variables) in original units."""
        c = 0
        for e in range(self.members):
            a, u, s = (np.asarray(v) for v in self._net(jax.tree.map(lambda v: v[split, e], self.params), jnp.array(X)))
            c = c + (np.exp(a)[:, None, :, None] * norm.cdf((GRID[None, :, None, None] - u[:, None]) / np.exp(s)[:, None])).sum(2) / self.members
        return np.exp(np.stack([GRID[(c >= q).argmax(1)] for q in quantiles]) * self.ys + self.ym)
