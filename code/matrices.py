"""The test of the measures (the matrix figure of the post), under any choice of data.

    uv run code/matrices.py data                          # the post: year out, 25+ papers
    uv run code/matrices.py data --norm none              # plain counts
    uv run code/matrices.py data --norm t100              # year and topic out
    uv run code/matrices.py data --window all             # all citations, not the first five years
    uv run code/matrices.py data --authors name           # authors by name, not by id
    uv run code/matrices.py data --no-self-citations
    uv run code/matrices.py data --credit                 # papers weighted by the author's credit

Authors are sorted into ten groups by a measure (row). Bayes, with a flat prior, says from
the whole record how likely each group is (column); the groups' citation distributions are
built from other authors. A measure is good when authors end up where it had put them.

Printed per measure
    diagonal    of 100 authors, how many end up in their own group (10 = chance); in
                brackets the standard deviation over 20 random splits
    next door   how many end up in a neighbouring group
    S           the number used in 2006: entropy of the rows / log2(10), lower is better
    by group    the diagonal for groups 1 to 10
"""
# /// script
# requires-python = ">=3.11"
# dependencies = ["polars", "numpy"]
# ///
import argparse
import json

import numpy as np
import polars as pl

import m4m

parser = argparse.ArgumentParser()
parser.add_argument("data")
parser.add_argument("--norm", default="year")
parser.add_argument("--min-papers", type=int, default=25)
parser.add_argument("--window", default="5", help="years of citations counted, or 'all'")
parser.add_argument("--authors", default="id", choices=["id", "name"])
parser.add_argument("--no-self-citations", action="store_true")
parser.add_argument("--credit", action="store_true", help="needs shares.parquet (build_shares.py)")
parser.add_argument("--json", help="write the matrices here")
args = parser.parse_args()

window = None if args.window == "all" else float(args.window)
last = m4m.LAST_DATE if window is None else m4m.LAST_DATE + 5 - window
a = m4m.load(args.data, norm=None if args.norm == "none" else args.norm, window=window, last=last,
             authors=args.authors, self_citations=not args.no_self_citations)
if args.credit:
    shares = pl.read_parquet(f"{args.data}/shares.parquet")
    a = a.join(shares, on=["paper", "author"], how="left", maintain_order="left")

r = m4m.records(a, args.min_papers)
M = m4m.measures(r)
tests = {name: (r.X, v) for name, v in M.items()}
if args.credit:
    # A paper counts in proportion to the author's credit for it, in the record that Bayes
    # reads and in the average alike. Weights are scaled so that an author's papers still
    # add up to their number.
    share = a.filter(pl.col("author").is_in(r.ids))["share"].to_numpy()
    tests = {"Average": tests["Average"]}
    for name, w in (("Average, papers weighted 1/authors", 1 / r.nau), ("Average, papers weighted by share", share)):
        w = w * (r.N / np.bincount(r.i, w, r.n))[r.i]
        tests[name] = (m4m.class_counts(r.i, r.b, r.n, w), np.bincount(r.i, r.c * w, r.n) / r.N)

print(f"counts: {args.norm}; citations: {args.window} years; authors by {args.authors}; "
      f"self-citations {'out' if args.no_self_citations else 'in'}")
print(f"{r.n} authors with {args.min_papers}+ papers, {len(r.c)} author-papers\n")
print(f"{'':36s}{'diagonal':>9s}{'(sd)':>7s}{'next door':>11s}{'S':>8s}   by group")
out = []
for name, (X, v) in tests.items():
    s = m4m.summarise(m4m.test_measure(X, v))
    print(f"{name:36s}{100 * s['diagonal']:9.1f}{100 * s['diagonal_sd']:7.1f}{100 * s['next']:11.1f}{s['S']:8.3f}   "
          + " ".join(f"{100 * x:3.0f}" for x in np.diag(s["T"])))
    out.append(dict(name=name, T=(100 * s["T"]).round(2).tolist(), diagonal=round(100 * s["diagonal"], 1),
                    next=round(100 * s["next"], 1), S=round(s["S"], 3)))
if args.json:
    json.dump(dict(measures=out, authors=r.n, papers=len(r.c)), open(args.json, "w"))
