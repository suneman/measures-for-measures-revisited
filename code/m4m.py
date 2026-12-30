"""Shared pieces of the analysis: loading records, taking the year (and topic) out of
citation counts, citation classes, the measures, and the Bayesian test of a measure.

Words used throughout
    record     the papers of one author, each with a citation count
    class      citation counts are sorted into 12 classes that double in width:
               0, 1, 2, 3-4, 5-8, 9-16, ... , 257-512, 513+
    group      authors are sorted by a measure and cut into ten groups of equal size (deciles)
"""
from types import SimpleNamespace

import numpy as np
import polars as pl

EDGES = np.array([0, 1, 2, 3, 5, 9, 17, 33, 65, 129, 257, 513])   # lower edge of each class
N_CLASSES = len(EDGES)
LAST_DATE = 2021.5      # papers after mid-2021 had not had five years to be cited at download


# ----------------------------------------------------------------------------------------
# Taking the year, or the year and the topic, out of citation counts
# ----------------------------------------------------------------------------------------

def year_windows(t, least=500):
    """Window number per paper: calendar years, early years joined until a window has
    `least` papers. An unfinished last window joins the one before it."""
    year = np.floor(t).astype(int)
    years, sizes = np.unique(year, return_counts=True)
    window_of, window, filled = {}, 0, 0
    for y, size in zip(years, sizes):
        window_of[y] = window
        filled += size
        if filled >= least:
            window, filled = window + 1, 0
    z = np.array([window_of[y] for y in year])
    return np.minimum(z, window - 1 if filled else window)


def year_out(papers, how, seed=0):
    """Citation counts with the year taken out.

    how = "year"       rank a paper among the papers of its year (ties in random order) and
                       give it the count that this rank has when all years are pooled
    how = "year+team"  the same among papers of the same year and number of authors
                       (1, 2, 3, 4-10)
    how = "ratio"      count / mean of the year * overall mean (a cited paper stays cited)
    """
    rng = np.random.default_rng(seed)
    c = papers["c"].to_numpy().astype(float)
    z = year_windows(papers["t"].to_numpy())
    if how == "ratio":
        window_mean = np.bincount(z, c) / np.bincount(z)
        return np.where(c > 0, np.maximum(c / window_mean[z] * c.mean(), 1), 0)
    if how == "year+team":
        z = z * 4 + np.minimum(papers["nau"].to_numpy(), 4).astype(int) - 1
    return _rank_to_pooled_count(c, z, np.sort(c), rng.random(len(c)), rng.random(len(c)))


def _rank_to_pooled_count(c, z, pool, tie_break, jitter):
    """Quantile of c within its window z, read off the pooled distribution `pool`."""
    order = np.lexsort((tie_break, c, z))
    zs = z[order]
    start = np.searchsorted(zs, zs)
    size = np.bincount(z)[zs]
    quantile = (np.arange(len(c)) - start + jitter) / size
    out = np.empty(len(c))
    out[order] = pool[np.minimum((quantile * len(c)).astype(int), len(c) - 1)]
    return out


def topic_out(papers, topic, seed=0, least=100):
    """Year AND topic taken out: the year-adjusted count is ranked once more, among papers
    of the same topic from neighbouring years (windows of `least` papers or more)."""
    rng = np.random.default_rng(seed + 99)
    c = year_out(papers, "year", seed) + rng.random(len(topic)) * 0.5
    order = np.lexsort((papers["t"].to_numpy(), topic))
    ts = topic[order]
    start = np.searchsorted(ts, ts)
    size = np.bincount(ts)[ts]
    position = np.arange(len(ts)) - start
    window = np.empty(len(ts), int)
    window[order] = np.minimum(position // least, np.maximum(size // least, 1) - 1)
    z = np.unique(np.stack([topic, window], 1), axis=0, return_inverse=True)[1].ravel()

    pool = np.sort(np.floor(c))
    order = np.lexsort((c, z))
    zs = z[order]
    position = np.arange(len(c)) - np.searchsorted(zs, zs)
    quantile = (position + rng.random(len(c))) / np.bincount(z)[zs]
    out = np.empty(len(c))
    out[order] = pool[np.minimum((quantile * len(c)).astype(int), len(c) - 1)]
    return out


# ----------------------------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------------------------

def load(data, norm="year", window=5, last=LAST_DATE, authors="id", self_citations=True, seed=0):
    """One row per (author, paper), sorted by author and date.

    Papers: INSPIRE records tagged Theory-HEP, of type article, with at most ten authors,
    dated before `last`. Citations: from every INSPIRE record, within `window` years of the
    paper (window=None: all citations up to the download).

    norm    None          plain counts
            "year", "year+team", "ratio"       see year_out
            "t20", "t100", "t400"              year and topic out; topics from build_topics.py
            "cat"                              year and INSPIRE category out
            "placebo100"                       as t100, topic labels shuffled within the year
    authors "id"          INSPIRE author ids (authorships without an id are dropped)
            "name"        name_key: surname and first initial, as before author ids existed
    self_citations=False  drops a citation when citing and cited paper share an author id.
                          Only possible when the citing paper is a theory paper: authors of
                          other records were not downloaded.

    Columns: author, paper, initial, t (date), nau (authors), c (citations), b (class of c).
    """
    papers = pl.read_parquet(f"{data}/papers.parquet")
    dates = papers.lazy().select("id", "t")
    refs = pl.scan_parquet(f"{data}/refs.parquet")
    if not self_citations:
        refs = refs.join(_self_citations(data, papers), on=["citing", "cited"], how="anti")
    cites = (refs.join(dates.rename(dict(id="citing", t="t1")), on="citing")
                 .join(dates.rename(dict(id="cited", t="t0")), on="cited"))
    if window is not None:
        cites = cites.filter(pl.col("t1") - pl.col("t0") <= window)
    cites = cites.group_by("cited").agg(c=pl.len()).collect()

    papers = (papers.filter(pl.col("theory") & pl.col("article") & (pl.col("nau") <= 10) & (pl.col("t") < last))
                    .join(cites, left_on="id", right_on="cited", how="left")
                    .with_columns(pl.col("c").fill_null(0)).sort("id"))

    if norm in ("t20", "t100", "t400", "cat", "placebo100"):
        papers = papers.with_columns(c=pl.Series(topic_out(papers, _topic_labels(data, papers, norm, seed), seed)))
    elif norm is not None:
        papers = papers.with_columns(c=pl.Series(year_out(papers, norm, seed)))

    a = pl.read_parquet(f"{data}/authorships.parquet")
    a = a.with_columns(author=pl.col("name_key")) if authors == "name" else a.drop_nulls("author")
    a = (a.unique(["paper", "author"], keep="first", maintain_order=True)
          .join(papers.select(paper="id", c="c", t="t", nau="nau"), on="paper")
          .sort("author", "t", "paper"))
    return a.with_columns(b=pl.Series(citation_class(a["c"].to_numpy())))


def _topic_labels(data, papers, norm, seed):
    if norm == "cat":
        cats = papers.join(pl.read_parquet(f"{data}/categories.parquet"), on="id", how="left", maintain_order="left")
        text = cats["cat"].list.sort().list.join("|").fill_null("").to_numpy().astype(str)
        return np.unique(text, return_inverse=True)[1]
    column = norm.replace("placebo", "t")
    topics = papers.join(pl.read_parquet(f"{data}/topics.parquet"), on="id", how="left", maintain_order="left")
    labels = topics[column].fill_null(9999).to_numpy().astype(int)   # 9999: no identified author
    if norm.startswith("placebo"):                                   # deal the labels again within the year
        rng = np.random.default_rng(seed + 7)
        year = np.floor(papers["t"].to_numpy())
        shuffled, in_order = np.lexsort((rng.random(len(year)), year)), np.argsort(year, kind="stable")
        dealt = labels.copy()
        dealt[shuffled] = labels[in_order]
        labels = dealt
    return labels


def _self_citations(data, papers):
    """(citing, cited) pairs that share an author id. Both are theory papers."""
    theory = papers.lazy().filter("theory").select("id")
    a = pl.scan_parquet(f"{data}/authorships.parquet").drop_nulls("author").select("paper", "author").unique()
    refs = (pl.scan_parquet(f"{data}/refs.parquet")
              .join(theory.rename(dict(id="citing")), on="citing", how="semi")
              .join(theory.rename(dict(id="cited")), on="cited", how="semi"))
    return (refs.join(a.rename(dict(paper="citing")), on="citing")
                .join(a.rename(dict(paper="cited")), on=["cited", "author"], how="semi")
                .select("citing", "cited").unique())


def citation_class(c):
    return np.searchsorted(EDGES, c, "right") - 1


# ----------------------------------------------------------------------------------------
# Authors and measures
# ----------------------------------------------------------------------------------------

def records(a, min_papers=1, credit=None):
    """Arrays for the authors with at least `min_papers` papers.

    Per paper (rows sorted by author, then date): i = author number, c, b, t.
    Per author: start (first row), N (papers), X (papers per citation class), initial.
    """
    author = a["author"].to_numpy()
    _, i, N = np.unique(author, return_inverse=True, return_counts=True)
    keep = N[i] >= min_papers
    a = a.filter(pl.Series(keep))
    ids, start, i, N = np.unique(a["author"].to_numpy(), return_index=True, return_inverse=True, return_counts=True)
    r = SimpleNamespace(ids=ids, n=len(ids), i=i, start=start, N=N,
                        c=a["c"].to_numpy().astype(float), b=a["b"].to_numpy(), t=a["t"].to_numpy(),
                        nau=a["nau"].to_numpy(), paper=a["paper"].to_numpy(),
                        initial=a["initial"].to_numpy()[start])
    r.X = class_counts(r.i, r.b, r.n)
    return r


def measures(r):
    """The measures of the post, one number per author."""
    c_sorted = r.c[np.lexsort((r.c, r.i))]                  # citations, ascending within author
    position = np.arange(len(r.i)) - r.start[r.i]

    def quantile(q):
        lo = r.start + np.floor(q * (r.N - 1)).astype(int)
        hi = r.start + np.ceil(q * (r.N - 1)).astype(int)
        return 0.5 * (c_sorted[lo] + c_sorted[hi])

    career_years = np.maximum.reduceat(r.t, r.start) - np.minimum.reduceat(r.t, r.start) + 1
    h = np.bincount(r.i, c_sorted >= r.N[r.i] - position, r.n)
    return {
        "Surname": np.array([float(ord(x)) for x in r.initial]),
        "Papers per year": r.N / career_years,
        "h-index": h,
        "Best paper": quantile(1.0),
        "Average": np.bincount(r.i, r.c, r.n) / r.N,
        "Median": quantile(0.5),
        "h / career years": h / career_years,
    }


# ----------------------------------------------------------------------------------------
# The Bayesian test
# ----------------------------------------------------------------------------------------

def class_counts(i, b, n, weights=None):
    """X[author, class] = number of the author's papers in the class."""
    return np.bincount(i * N_CLASSES + b, weights=weights, minlength=n * N_CLASSES).reshape(n, N_CLASSES).astype(float)


def baseline(X):
    """Share of all papers in each class (with half a paper added to every class)."""
    return (X.sum(0) + 0.5) / (X.sum() + 0.5 * N_CLASSES)


def group_distributions(X, membership, q, strength=5.0):
    """P(class | group): the papers of a group's members, pulled towards the baseline q by
    `strength` papers so that no class has probability zero."""
    C = membership.T @ X
    return (C + strength * q) / (C.sum(1, keepdims=True) + strength)


def posterior(X, D, prior):
    """P(group | record) for every author: prior * product over papers of P(class | group)."""
    log_p = X @ np.log(D).T + np.log(prior + 1e-300)
    p = np.exp(log_p - log_p.max(1, keepdims=True))
    return p / p.sum(1, keepdims=True)


def deciles(v, K, rng):
    """Cut authors into K groups of equal size by v. Ties are broken at random."""
    order = np.lexsort((rng.random(len(v)), v))
    z = np.empty(len(v), int)
    z[order] = np.arange(len(v)) * K // len(v)
    return z


def split(n, K, v, rng, folds=10):
    """One random split: the decile of every author, and the fold that hides them."""
    z = deciles(v, K, rng)
    fold = rng.permutation(n) % folds
    return z, fold


def distributions_without(X, z, fold, f, K):
    """P(class | group), groups built WITHOUT the authors of fold f."""
    others = fold != f
    return group_distributions(X[others], np.eye(K)[z[others]], baseline(X[others]))


def test_measure(X, v, K=10, repeats=20):
    """Sort authors into K groups by v. For every author, Bayes with a flat prior says how
    likely each group is, given the whole record and group distributions built from OTHER
    authors (ten folds). T[r, g] = average probability of group g among authors of group r.
    Folds and ties are drawn `repeats` times; returns one T per draw."""
    n = len(v)
    Ts = []
    for rep in range(repeats):
        rng = np.random.default_rng(rep)
        z, fold = split(n, K, v, rng)
        P = np.empty((n, K))
        for f in range(10):
            hidden = fold == f
            P[hidden] = posterior(X[hidden], distributions_without(X, z, fold, f, K), np.full(K, 1 / K))
        member = np.eye(K)[z]
        Ts.append(member.T @ P / member.sum(0)[:, None])
    return np.stack(Ts)


def summarise(Ts):
    """diagonal: of 100 authors, how many end up in the group they came from. next: in a
    neighbouring group. S: entropy of the rows / log2(K), the number used in 2006 (lower is
    better)."""
    K = Ts.shape[1]
    T = Ts.mean(0)
    neighbours = np.abs(np.subtract.outer(np.arange(K), np.arange(K))) == 1
    diagonal = np.trace(Ts, axis1=1, axis2=2) / K
    S = -(Ts * np.log2(Ts + 1e-300)).sum((1, 2)) / K / np.log2(K)
    return dict(T=T, diagonal=float(diagonal.mean()), diagonal_sd=float(diagonal.std()),
                next=float((T * neighbours).sum() / K), S=float(S.mean()))
