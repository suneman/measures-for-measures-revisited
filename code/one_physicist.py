"""One physicist, paper by paper (the animated figure of the post).

    uv run code/one_physicist.py data

Authors with 25+ papers, year out. For each measure, authors are cut into deciles and Bayes
reads the FIRST n papers of one author (n = 0 ... 100), with group distributions built from
other authors (ten folds, 20 random splits averaged).

Who: chosen by rule, not by hand. Among authors with 100-150 papers who are in deciles 4-8
by average and whose first 100 papers make Bayes at least 80% sure of that decile, the one
whose probability of the own decile (after 1, 2, 5, 10, 20, 30, 50, 75, 100 papers) falls
back the least on the way. The h-index is not looked at.

"typical" = the median, over everybody with 100-150 papers, of the probability of the own
decile (by average) after 100 papers.
"""
# /// script
# requires-python = ">=3.11"
# dependencies = ["polars", "numpy"]
# ///
import sys

import numpy as np

import m4m

K, REPEATS = 10, 20
CHECKPOINTS = [0, 1, 2, 5, 10, 20, 30, 50, 75, 100]
a = m4m.load(sys.argv[1], norm="year")
r = m4m.records(a, 25)
M = m4m.measures(r)
long = np.flatnonzero((r.N >= 100) & (r.N <= 150))          # the candidates

home, path = {}, {}     # per measure: decile of each candidate; P(decile | first n papers), n = 0..100
for name in ("Papers per year", "h-index", "Best paper", "Median", "Average"):
    P = np.zeros((len(long), 101, K))
    votes = np.zeros((len(long), K))
    for rep in range(REPEATS):
        rng = np.random.default_rng(rep)
        z, fold = m4m.split(r.n, K, M[name], rng)
        votes[np.arange(len(long)), z[long]] += 1
        for f in range(10):
            logD = np.log(m4m.distributions_without(r.X, z, fold, f, K))
            for j in np.flatnonzero(fold[long] == f):
                s = r.start[long[j]]
                score = np.vstack([np.zeros(K), np.cumsum(logD[:, r.b[s:s + 100]].T, 0)])
                p = np.exp(score - score.max(1, keepdims=True))
                P[j] += p / p.sum(1, keepdims=True) / REPEATS
    home[name], path[name] = votes.argmax(1), P

own = {name: path[name][np.arange(len(long)), :, home[name]] for name in path}
z, f = home["Average"], own["Average"]
fits = np.flatnonzero((f[:, -1] >= 0.8) & (z >= 3) & (z <= 7))
falls_back = -np.minimum(np.diff(f[:, CHECKPOINTS], axis=1), 0).sum(1)
chosen = fits[np.argmin(falls_back[fits])]

print(f"{len(long)} authors with 100-150 papers. After 100 papers, the probability of their own decile "
      f"by average: median {np.median(f[:, -1]):.0%} (typical); 80% or more for {(f[:, -1] >= 0.8).mean():.0%}. "
      f"{len(fits)} fit the rule.\n")
print("The chosen physicist: probability (%) of the decile the measure puts them in, after n papers")
print(f"{'':18s}{'decile':>7s}" + "".join(f"{n:5d}" for n in CHECKPOINTS[1:]) + "    after 100 papers, deciles 1-10")
for name in path:
    p = 100 * path[name][chosen]
    print(f"{name:18s}{home[name][chosen] + 1:7d}" + "".join(f"{p[n, home[name][chosen]]:5.0f}" for n in CHECKPOINTS[1:])
          + "    " + " ".join(f"{x:3.0f}" for x in p[100]))
