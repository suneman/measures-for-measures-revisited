"""Hirsch's test of predictive power (PNAS 2007), on our data.

    uv run code/hirsch.py data

His test: 50 physicists who started around 1980. Measure them after 12 years; then look at
the papers they wrote in years 13-24, with citations counted at the end of year 24. He
found a correlation of 0.60 between h and the (square root of the) citations to the later
papers, 0.46 for the number of papers, 0.21 for citations per paper; and 0.23 between
citations per paper early and late.

Here: everyone in high-energy theory (articles, at most ten authors) whose first paper is
from 1970 to mid-1997 and who wrote ten or more papers in the first 12 years. Plain counts
from all of INSPIRE at the end of year 12 and of year 24, as in his paper.

Sections
    1  everyone
    2  everyone, every quantity measured against those who started within a year
       (the field grows, so people who start later have more citations early AND late)
    3  only those who started 1978-82, as his sample: the numbers quoted in the post
    4  five-year citations with the year taken out, and with year and topic taken out
    5  how often would a sample of 50 give what he saw?
    6  the s-index (count the papers) against h

In the tables: correlation, and rank correlation in brackets. "(5+)" = only those with five
or more later papers.
"""
# /// script
# requires-python = ">=3.11"
# dependencies = ["polars", "numpy"]
# ///
import sys

import numpy as np
import polars as pl

import m4m

data = sys.argv[1]
rng = np.random.default_rng(0)
EARLY = {"h": "h", "Nc": "citations", "Np": "papers", "nc": "average", "med": "median", "ml": "mean log"}
LATER = (("citations to later papers, sqrt", "Nc_2", False),
         ("number of later papers", "Np_2", False),
         ("average of later papers (5+)", "nc_2", True),
         ("median of later papers (5+)", "med_2", True),
         ("mean log of later papers (5+)", "ml_2", True))


def cohort():
    """One row per (author, paper) of the first 24 years, with citations at years 12 and 24."""
    papers = pl.read_parquet(f"{data}/papers.parquet")
    theory = papers.filter(pl.col("theory") & pl.col("article") & (pl.col("nau") <= 10)).select(paper="id", t="t")
    a = (pl.read_parquet(f"{data}/authorships.parquet").drop_nulls("author").select("paper", "author").unique()
           .join(theory, on="paper"))
    a = (a.with_columns(t0=pl.col("t").min().over("author"))
          .filter((pl.col("t0") >= 1970) & (pl.col("t0") <= 1997.5))
          .with_columns(age=pl.col("t") - pl.col("t0")).filter(pl.col("age") < 24))
    a = a.filter((pl.col("age") < 12).sum().over("author") >= 10)
    cites = (pl.scan_parquet(f"{data}/refs.parquet")
               .join(a.lazy().select("paper", "author", "t0", "age"), left_on="cited", right_on="paper")
               .join(papers.lazy().select(citing="id", tc="t"), on="citing")
               .group_by("author", "cited")
               .agg(c12=(pl.col("tc") < pl.col("t0") + 12).sum(), c24=(pl.col("tc") < pl.col("t0") + 24).sum())
               .collect())
    return (a.join(cites, left_on=["author", "paper"], right_on=["author", "cited"], how="left")
             .with_columns(pl.col("c12").fill_null(0).cast(pl.Int64), pl.col("c24").fill_null(0).cast(pl.Int64)))


def indicators(a, c):
    """Per author, from the citation column c: h, sqrt of citations, papers, average, median, mean log."""
    ranked = a.sort(c, descending=True).with_columns(k=pl.int_range(pl.len()).over("author") + 1)
    return ranked.group_by("author").agg(
        h=(pl.col(c) >= pl.col("k")).sum().cast(pl.Float64), Nc=pl.col(c).sum().cast(pl.Float64).sqrt(),
        Np=pl.len().cast(pl.Float64), nc=pl.col(c).mean().cast(pl.Float64), med=pl.col(c).median(),
        ml=(pl.col(c) + 1).log().mean())


def early_and_late(a, c_early, c_late):
    """Indicators from years 1-12, and (suffix _2) from the papers of years 13-24."""
    return (indicators(a.filter(pl.col("age") < 12), c_early)
            .join(indicators(a.filter(pl.col("age") >= 12), c_late), on="author", how="left", suffix="_2")
            .join(a.group_by("author").agg(t0=pl.col("t0").first()), on="author").sort("author"))


def corr(x, y):
    return np.corrcoef(x, y)[0, 1]


def rank(v):
    return np.argsort(np.argsort(v + 1e-9 * rng.random(len(v)))).astype(float)


def table(z, title, within_start_year=False):
    def column(name):
        return z[name].fill_null(0).to_numpy()      # no later papers: zero

    t0 = column("t0")

    def against_peers(v):                           # minus the mean of those who started within a year
        order = np.argsort(t0)
        total = np.r_[0, np.cumsum(v[order])]
        lo, hi = np.searchsorted(t0[order], t0 - 1), np.searchsorted(t0[order], t0 + 1, "right")
        return v - (total[hi] - total[lo]) / (hi - lo)

    adjust = against_peers if within_start_year else (lambda v: v)
    kept_on = column("Np_2") >= 5
    everyone = np.ones(len(z), bool)
    print(f"\n{title}: {len(z)} scientists, {kept_on.sum()} with 5+ later papers")
    print(f"   {'measured after 12 years ->':36s}" + "".join(f"{v:>14s}" for v in EARLY.values()))
    for label, target, only_kept_on in LATER:
        who = kept_on if only_kept_on else everyone
        y = adjust(column(target))[who]
        cells = []
        for q in EARLY:
            x = adjust(column(q))[who]
            cells.append(f"{corr(x, y):.2f} ({corr(rank(x), rank(y)):.2f})")
        print(f"   {label:36s}" + "".join(f"{s:>14s}" for s in cells))


a = cohort()
z = early_and_late(a, "c12", "c24")
table(z, "1. Everyone")
table(z, "2. Everyone, against those who started within a year", within_start_year=True)
his = z.filter((pl.col("t0") >= 1978) & (pl.col("t0") < 1983))
table(his, "3. Started 1978-82, as his sample")
for norm, label in (("year", "year out"), ("t100", "year and topic out")):
    five_year = m4m.load(data, norm=norm).select("author", "paper", "c")
    b = a.join(five_year, on=["author", "paper"], how="inner")
    table(early_and_late(b, "c", "c"), f"4. Everyone, five-year citations, {label}")

print("\n5. Samples of 50 from those who started 1978-82 (5,000 samples)")
col = lambda name: his[name].fill_null(0).to_numpy()
samples = [rng.choice(len(his), 50, replace=False) for _ in range(5000)]
for label, x, y, his_number in (("h -> later citations", "h", "Nc_2", 0.60),
                                ("average -> later citations", "nc", "Nc_2", 0.21),
                                ("papers -> later citations", "Np", "Nc_2", 0.46),
                                ("average -> later average", "nc", "nc_2", 0.23),
                                ("h -> later h", "h", "h_2", 0.61)):
    v = np.array([corr(col(x)[w], col(y)[w]) for w in samples])
    print(f"   {label:28s} all {len(his)}: {corr(col(x), col(y)):.2f}; samples of 50: median {np.median(v):.2f}, "
          f"95% [{np.quantile(v, .025):.2f}, {np.quantile(v, .975):.2f}]; Hirsch found {his_number:.2f}; "
          f"at or below that in {np.mean(v <= his_number):.0%}")
on = col("Np_2") >= 5
print(f"   average -> later average among the {on.sum()} with 5+ later papers: {corr(col('nc')[on], col('nc_2')[on]):.2f}")

print("\n6. The s-index (number of papers) against h")
rng = np.random.default_rng(0)
G = lambda name: z[name].fill_null(0).to_numpy()
started = np.flatnonzero((G("t0") >= 1978) & (G("t0") < 1983))
for label, who in (("started 1978-82", started), ("everyone", np.arange(len(z)))):
    r = {q: corr(G(q)[who], G("Nc_2")[who]) for q in ("h", "Np", "Nc", "nc")}
    print(f"   {label}, {len(who)}: later citations against h {r['h']:.2f}, papers {r['Np']:.2f}, "
          f"citations {r['Nc']:.2f}, average {r['nc']:.2f}; later papers against h "
          f"{corr(G('h')[who], G('Np_2')[who]):.2f}, papers {corr(G('Np')[who], G('Np_2')[who]):.2f}")
pairs = np.array([(corr(G("h")[w], G("Nc_2")[w]), corr(G("Np")[w], G("Nc_2")[w]))
                  for w in (rng.choice(started, 50, replace=False) for _ in range(4000))])
gap = pairs[:, 0] - pairs[:, 1]
print(f"   4,000 samples of 50 from 1978-82: h beats papers in {np.mean(gap > 0):.0%}; "
      f"by Hirsch's margin (0.14) or more in {np.mean(gap >= .14):.0%}")
