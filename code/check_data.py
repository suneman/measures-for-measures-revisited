"""Checks of the data: citation counts, self-citations, and who is who.

    uv run code/check_data.py data
"""
# /// script
# requires-python = ">=3.11"
# dependencies = ["polars", "numpy"]
# ///
import sys

import polars as pl

import m4m

data = sys.argv[1]
papers = pl.read_parquet(f"{data}/papers.parquet")
refs = pl.read_parquet(f"{data}/refs.parquet")
authorships = pl.read_parquet(f"{data}/authorships.parquet")
a = authorships.drop_nulls("author").select("paper", "author").unique()
ours = papers.filter(pl.col("theory") & pl.col("article") & (pl.col("nau") <= 10))

print("1. The data")
theory = papers.filter("theory")
print(f"   INSPIRE records: {len(papers):,}; tagged Theory-HEP: {len(theory):,}; of these articles with at most "
      f"ten authors: {len(ours):,}; dated before mid-2021: {(ours['t'] < m4m.LAST_DATE).sum():,}")
print(f"   theory articles with more than ten authors (left out): {(theory['article'] & (theory['nau'] > 10)).sum():,}")
print(f"   citations (reference -> INSPIRE record): {len(refs):,}")
rec = m4m.records(m4m.load(data), 1)
print(f"   authors with a paper in the analysis: {rec.n:,}; with 10+ papers: {(rec.N >= 10).sum():,}; "
      f"25+: {(rec.N >= 25).sum():,}; 50+: {(rec.N >= 50).sum():,}; 100+: {(rec.N >= 100).sum():,}")

print("\n2. Do citation counts rebuilt from reference lists agree with INSPIRE's own?")
to_ours = (refs.join(ours.select(cited="id", t0="t"), on="cited")
               .join(papers.select(citing="id", t1="t", citing_theory="theory"), on="citing", how="left"))
rebuilt = ours.join(to_ours.group_by("cited").agg(n=pl.len()), left_on="id", right_on="cited", how="left").with_columns(pl.col("n").fill_null(0))
diff = rebuilt["n"] - rebuilt["cc"]
print(f"   equal for {(diff == 0).mean():.1%} of papers, within one for {(diff.abs() <= 1).mean():.1%}; "
      f"totals {rebuilt['n'].sum():,} (rebuilt) and {rebuilt['cc'].sum():,} (INSPIRE)")
print(f"   citations dated more than a year BEFORE the cited paper: {(to_ours['t1'] - to_ours['t0'] < -1).mean():.2%}")

print("\n3. Who cites, and self-citations")
five = to_ours.filter((pl.col("t1") - pl.col("t0") <= 5) & (pl.col("t0") < m4m.LAST_DATE))
print(f"   citations within five years: {len(five):,}; from theory papers: {five['citing_theory'].mean():.1%}")
from_theory = five.filter("citing_theory").select("citing", "cited").with_row_index("k")
self_cites = (from_theory.join(a, left_on="citing", right_on="paper")
                         .join(a, left_on=["cited", "author"], right_on=["paper", "author"]).select("k").n_unique())
print(f"   of those from theory papers, citing and cited paper share an author: {self_cites / len(from_theory):.1%}")
print(f"   INSPIRE's own share of self-citations, all years and all citers: {1 - ours['ccx'].sum() / ours['cc'].sum():.1%}")

print("\n4. Who is who")
print(f"   authorships on theory papers: {len(authorships):,}; without an INSPIRE author id: {authorships['author'].null_count()}")
ids = authorships.drop_nulls("author")
keys_per_id = ids.group_by("author").agg(k=pl.col("name_key").n_unique())["k"]
ids_per_key = ids.group_by("name_key").agg(k=pl.col("author").n_unique(), n=pl.len())
print(f"   author ids: {len(keys_per_id):,}; names (surname + first initial): {len(ids_per_key):,}")
print(f"   ids written under more than one name: {(keys_per_id > 1).mean():.1%}")
print(f"   names shared by more than one id: {(ids_per_key['k'] > 1).mean():.1%} of names, "
      f"{ids_per_key.filter(pl.col('k') > 1)['n'].sum() / len(ids):.1%} of authorships")
by_id, by_name = m4m.records(m4m.load(data), 25), m4m.records(m4m.load(data, authors="name"), 25)
print(f"   'authors' with 25+ papers: {by_id.n:,} by id, {by_name.n:,} by name")
main_key = (ids.group_by("author", "name_key").len().sort("len", descending=True).unique("author", keep="first")
               .filter(pl.col("author").is_in(by_id.ids)))
merged = main_key.join(ids_per_key, on="name_key").filter(pl.col("k") > 1)
print(f"   of the {by_id.n:,} by id, {len(merged) / by_id.n:.1%} have a name that is also used by another id")
