"""Topics, for taking the subfield out of citation counts.

    uv run code/build_topics.py data          ->  data/topics.parquet (id, t20, t100, t400)

A paper's topic comes from what it CITES, never from the citations it receives:
  1. matrix of theory articles x cited papers (cited by five or more of them);
     references to the authors' own papers are dropped, so that a topic is not a person
  2. tf-idf weights, rows of length one, 50 dimensions (truncated SVD)
  3. k-means with 20, 100 and 400 groups
Papers without usable references get their INSPIRE category as topic (labels after the
k-means ones). INSPIRE categories alone are too coarse: more than half of the papers carry
only "Theory-HEP".

The deposited topics.parquet was made with this script. SVD and k-means are seeded, but the
last digits can depend on the linear-algebra library, so a rerun elsewhere may move a few
papers between topics.
"""
# /// script
# requires-python = ">=3.11"
# dependencies = ["polars", "numpy", "scipy", "scikit-learn"]
# ///
import sys

import numpy as np
import polars as pl
import scipy.sparse as sp
from sklearn.cluster import MiniBatchKMeans
from sklearn.utils.extmath import randomized_svd

import m4m

data = sys.argv[1]
papers = m4m.load(data, norm=None).unique("paper").select("paper").sort("paper")
authors = pl.read_parquet(f"{data}/authorships.parquet").drop_nulls("author").select("paper", "author").unique()

refs = pl.scan_parquet(f"{data}/refs.parquet").join(papers.lazy().select(citing="paper"), on="citing", how="semi").unique().collect()
own = (refs.join(authors.rename(dict(paper="citing")), on="citing")
           .join(authors.rename(dict(paper="cited")), on=["cited", "author"], how="semi")
           .select("citing", "cited").unique())
kept = refs.join(own, on=["citing", "cited"], how="anti")
kept = kept.filter(pl.len().over("cited") >= 5)
print(f"{len(refs)} references from {len(papers)} papers; {len(own) / len(refs):.1%} to own papers, dropped; {len(kept)} kept")

ids = papers["paper"].to_numpy()
row = np.searchsorted(ids, kept["citing"].to_numpy())
_, col = np.unique(kept["cited"].to_numpy(), return_inverse=True)
M = sp.csr_matrix((np.ones(len(row), np.float32), (row, col)), (len(ids), col.max() + 1))
M = M @ sp.diags(np.log(len(ids) / np.bincount(col)).astype(np.float32))            # idf
length = np.sqrt(np.asarray(M.multiply(M).sum(1)).ravel())
placed = length > 0
M = sp.diags(1 / np.where(placed, length, 1)) @ M

U, S, _ = randomized_svd(M, 50, n_iter=4, random_state=0)
V = U * S
length = np.linalg.norm(V, axis=1)
placed &= length > 1e-6
V = (V / np.where(placed, length, 1)[:, None]).astype(np.float32)

categories = (papers.join(pl.read_parquet(f"{data}/categories.parquet"), left_on="paper", right_on="id", how="left")
                    .sort("paper")["cat"].list.sort().list.join("|").fill_null("").to_numpy())
_, category = np.unique(categories.astype(str), return_inverse=True)

out = dict(id=ids)
for K in (20, 100, 400):
    topic = K + category
    topic[placed] = MiniBatchKMeans(K, random_state=0, batch_size=8192, n_init=3).fit_predict(V[placed])
    out[f"t{K}"] = topic.astype(np.int32)
    sizes = np.bincount(topic[placed])
    print(f"{K} topics: {placed.mean():.1%} of papers placed by their references; "
          f"sizes min {sizes.min()}, median {np.median(sizes):.0f}, max {sizes.max()}")
pl.DataFrame(out).write_parquet(f"{data}/topics.parquet")
