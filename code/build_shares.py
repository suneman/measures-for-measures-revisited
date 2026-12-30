"""Who gets the credit for a paper with several authors? Shares after Shen & Barabasi
(PNAS 2014).

    uv run code/build_shares.py data          ->  data/shares.parquet (paper, author, share)

The idea: the papers that cite paper p also cite other work by p's authors; the author whose
other work is cited along with p most often is the one the field connects with p.

    credit of author i for paper p  =  sum, over the papers q that cite p within five years,
                                       of sum, over the theory papers j by i that q cites,
                                       of 1 / (number of authors of j)

p itself is one of the papers j. Shares are the credits divided by their sum over p's
authors; when nobody cites p, the authors share evenly. Only theory papers can be papers j:
authors of other records were not downloaded.
"""
# /// script
# requires-python = ">=3.11"
# dependencies = ["polars", "numpy"]
# ///
import sys

import polars as pl

import m4m

data = sys.argv[1]
a = m4m.load(data, norm=None).select("paper", "author", "nau")
papers = pl.scan_parquet(f"{data}/papers.parquet")
dates = papers.select("id", "t")
refs = pl.scan_parquet(f"{data}/refs.parquet").unique()

# citations to our papers within five years
citations = (refs.join(a.lazy().select(cited="paper").unique(), on="cited")
                 .join(dates.rename(dict(id="citing", t="t1")), on="citing")
                 .join(dates.rename(dict(id="cited", t="t0")), on="cited")
                 .filter(pl.col("t1") - pl.col("t0") <= 5).select("citing", "cited").collect())

# for every citing paper q and author i: sum over the papers j by i that q cites, of 1 / authors(j)
by_author = (pl.scan_parquet(f"{data}/authorships.parquet").drop_nulls("author").select("paper", "author").unique()
               .join(a.lazy().select("author").unique(), on="author")
               .join(papers.select(paper="id", weight=1 / pl.col("nau")), on="paper"))
cocited = (refs.join(citations.lazy().select("citing").unique(), on="citing")
               .join(by_author, left_on="cited", right_on="paper")
               .group_by("citing", "author").agg(weight=pl.col("weight").sum()).collect())

credit = (citations.lazy().join(a.lazy().select(cited="paper", author="author"), on="cited")
                   .join(cocited.lazy(), on=["citing", "author"])
                   .group_by("cited", "author").agg(credit=pl.col("weight").sum()).collect())

shares = (a.join(credit, left_on=["paper", "author"], right_on=["cited", "author"], how="left")
           .with_columns(pl.col("credit").fill_null(0))
           .with_columns(share=pl.when(pl.col("credit").sum().over("paper") > 0)
                                 .then(pl.col("credit") / pl.col("credit").sum().over("paper"))
                                 .otherwise(1 / pl.len().over("paper"))))
shares.select("paper", "author", "share").write_parquet(f"{data}/shares.parquet")

together = shares.filter(pl.col("nau") > 1)
ratio = together["share"] * together["nau"]
print(f"{len(shares)} author-papers, {(shares['nau'] > 1).mean():.0%} with co-authors. Among those, share / even share: "
      f"10%, 50%, 90% of author-papers = {ratio.quantile(.1):.2f}, {ratio.quantile(.5):.2f}, {ratio.quantile(.9):.2f}; "
      f"within 10% of an even share: {((ratio - 1).abs() < .1).mean():.0%}")
print("authors per paper (author-papers): " + ", ".join(
    f"{k}: {v:.0%}" for k, v in zip(("1", "2", "3", "4-10"),
    (shares["nau"].clip(upper_bound=4).value_counts().sort("nau")["count"] / len(shares)).to_list())))
