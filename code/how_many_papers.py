"""How many papers does it take to place a scientist?

    uv run code/how_many_papers.py data

Authors with 25+ papers, year out, deciles of the average. Bayes reads the FIRST n papers of
a career, in the order written, with group distributions built from other authors (ten
folds; 20 random splits averaged). Printed: how often the most likely decile is the right
one, and how often it is right or one off, among everybody with at least n papers.

Last column: the same evidence used to tell a scientist of the top decile from one of
decile 5, after n papers from each (ties count half).
"""
# /// script
# requires-python = ">=3.11"
# dependencies = ["polars", "numpy"]
# ///
import sys

import numpy as np

import m4m

K, REPEATS, MOST = 10, 20, 100
a = m4m.load(sys.argv[1], norm="year")
r = m4m.records(a, 25)
average = np.bincount(r.i, r.c.astype(int), r.n) / r.N

# first[j, m] = citation class of paper m + 1 of author j; -1 when there is no such paper
first = np.full((r.n, MOST), -1)
for j in range(r.n):
    m = min(MOST, r.N[j])
    first[j, :m] = r.b[r.start[j]:r.start[j] + m]
has_paper = first >= 0
authors_with = has_paper.sum(0)

right, near, top_v_middle = np.zeros(MOST), np.zeros(MOST), np.zeros(25)
for rep in range(REPEATS):
    rng = np.random.default_rng(rep)
    z, fold = m4m.split(r.n, K, average, rng)
    score = np.zeros((r.n, MOST, K))                 # log likelihood of each decile after m + 1 papers
    for f in range(10):
        hidden = fold == f
        logD = np.log(m4m.distributions_without(r.X, z, fold, f, K))
        score[hidden] = np.where(has_paper[hidden][:, :, None], logD.T[np.maximum(first[hidden], 0)], 0).cumsum(1)
    error = np.abs(score.argmax(2) - z[:, None])
    right += ((error == 0) & has_paper).sum(0) / authors_with / REPEATS
    near += ((error <= 1) & has_paper).sum(0) / authors_with / REPEATS
    evidence = score[:, :25, 9] - score[:, :25, 4]   # for the top decile, against decile 5
    top, middle = evidence[z == 9], evidence[z == 4]
    for m in range(25):
        d = np.subtract.outer(top[:, m], middle[:, m])
        top_v_middle[m] += ((d > 0).mean() + 0.5 * (d == 0).mean()) / REPEATS

print(f"{r.n} authors with 25+ papers, year out, deciles of the average\n")
print("first n papers   authors   right decile   right or one off   top v decile 5")
for m in (1, 2, 3, 5, 10, 25, 50, 75, 100):
    easy = f"{100 * top_v_middle[m - 1]:14.1f}%" if m <= 25 else ""
    print(f"{m:14d}{authors_with[m - 1]:10d}{100 * right[m - 1]:14.1f}%{100 * near[m - 1]:18.1f}%{easy}")
