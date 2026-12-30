"""What ten groups look like when authors are sorted by surname, and by average citations.

    uv run code/groups.py data [--json results/groups.json]

Authors with 25+ papers, year out, ten groups of equal size. For each group: the share of
its papers with at most 8 citations and with 33 or more, and the average. Then the numbers
of footnote 6 of the post (one big hit and four uncited papers, or five papers with 100+).
"""
# /// script
# requires-python = ">=3.11"
# dependencies = ["polars", "numpy"]
# ///
import argparse
import json

import numpy as np

import m4m

parser = argparse.ArgumentParser()
parser.add_argument("data")
parser.add_argument("--json")
args = parser.parse_args()

K = 10
a = m4m.load(args.data, norm="year")
r = m4m.records(a, 25)
rng = np.random.default_rng(1)
c = r.c.astype(int)
surname = np.array([float(ord(x)) for x in r.initial])
average = np.bincount(r.i, c, r.n) / r.N
sortings = {"surname": m4m.deciles(surname, K, rng), "average": m4m.deciles(average, K, rng)}

edges = np.append(m4m.EDGES, 1025)                     # one more class at the top, for the figure
cls = np.searchsorted(edges, c, "right") - 1
print(f"{r.n} authors with 25+ papers, {len(c)} author-papers, year out\n")
out = dict(lo=edges[:-1].tolist(), hi=(edges[1:] - 1).tolist(), authors=r.n, papers=len(c))
for name, z in sortings.items():
    counts = np.bincount(z[r.i] * len(edges) + cls, minlength=K * len(edges)).reshape(K, len(edges))
    share = 100 * counts / counts.sum(1, keepdims=True)
    mean = np.bincount(z[r.i], c, K) / np.bincount(z[r.i], minlength=K)
    shared = np.minimum(share[0], share[-1]).sum()
    print(f"sorted by {name}" + (": initials " + ", ".join(
        (lambda l: l[0] if l[0] == l[-1] else f"{l[0]}-{l[-1]}")(sorted(r.initial[z == g])) for g in range(K))
        if name == "surname" else ""))
    print("   group                      " + "".join(f"{g + 1:7d}" for g in range(K)))
    print("   % of papers with 0-8       " + "".join(f"{x:7.1f}" for x in share[:, :5].sum(1)))
    print("   % of papers with 33+       " + "".join(f"{x:7.1f}" for x in share[:, 7:].sum(1)))
    print("   citations per paper        " + "".join(f"{x:7.1f}" for x in mean))
    print(f"   distributions of group 1 and group 10 overlap by {shared:.0f}%\n")
    out[name] = dict(share=share[:, :-1].round(4).tolist(), mean=mean.round(1).tolist(),
                     low=share[:, :5].sum(1).round(2).tolist(), high=share[:, 7:].sum(1).round(2).tolist())

# Footnote 6: five papers drawn at random from all papers of these authors, each paper once
x = r.c[np.unique(r.paper, return_index=True)[1]]
none, hundred, five_hundred = (x == 0).mean(), (x >= 100).mean(), (x >= 500).mean()
one_hit, five_good = 5 * five_hundred * none**4, hundred**5
print(f"{len(x)} papers. No citations: 1 in {1 / none:.1f}; 100+: 1 in {1 / hundred:.1f}; "
      f"500+: 1 in {1 / five_hundred:.0f} ({(x >= 500).sum()} papers)")
print(f"five random papers: one with 500+ and four with none: 1 in {1 / one_hit:,.0f}; "
      f"five with 100+: 1 in {1 / five_good:,.0f}; ratio {one_hit / five_good:.1f}")
if args.json:
    json.dump(out, open(args.json, "w"))
