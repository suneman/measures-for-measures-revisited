"""Turn the downloaded INSPIRE records into the tables that the analysis reads.

    uv run code/build_tables.py RAWDIR data

RAWDIR is the folder that fetch_inspire.py wrote to (RAWDIR/theory and RAWDIR/rest).

    papers.parquet       one row per INSPIRE record
                         id, date, year, t (decimal year), prec (length of the date string),
                         article, theory, cc / ccx (INSPIRE's citation counts with / without
                         self-citations), nau (authors), nref (references), nlink (references
                         that point to an INSPIRE record)
    authorships.parquet  one row per (theory paper, author)
                         paper, author (INSPIRE author id), initial, name_key
    refs.parquet         one row per citation: citing, cited
    categories.parquet   theory papers: id, cat (INSPIRE categories), arx (arXiv categories)

Author names are not written. Two things derived from the name are kept:
    initial   first letter of the name as INSPIRE writes it ("Surname, Given"), upper case
    name_key  a number shared by all authorships with the same surname and first given
              initial (case and accents ignored). It stands in for the name strings that
              identified authors before author ids existed.

A date known only to the year or to the month is placed in the middle of it.
"""
# /// script
# requires-python = ">=3.11"
# dependencies = ["polars", "numpy"]
# ///
import array
import glob
import gzip
import json
import os
import sys
import unicodedata

import numpy as np
import polars as pl


def decimal_year(date):
    if not date[:4].isdigit():
        return None, None
    year = int(date[:4])
    if len(date) < 7:                       # YYYY
        return year, year + 0.5
    month = int(date[5:7])
    if len(date) < 10:                      # YYYY-MM
        return year, year + (month - 0.5) / 12
    return year, year + ((month - 1) / 12 + (int(date[8:10]) - 0.5) / 372)


def initial(name):
    return next((ch for ch in str(name).upper() if ch.isalpha()), "?")


def name_string(name):
    """'Surname, Given Names' -> 'surname g', without accents."""
    plain = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode().lower()
    surname, _, given = plain.partition(",")
    first = next((ch for ch in given if ch.isalpha()), "")
    return f"{' '.join(surname.split())} {first}".strip()


def main(raw, out):
    os.makedirs(out, exist_ok=True)
    papers, authorships, categories = [], [], []
    citing, cited = array.array("i"), array.array("i")
    seen = set()
    for path in sorted(glob.glob(f"{raw}/*/*.jsonl.gz")):
        with gzip.open(path, "rt") as lines:
            for line in lines:
                r = json.loads(line)
                if r["id"] in seen:
                    continue
                seen.add(r["id"])
                date = r["date"] or ""
                year, t = decimal_year(date)
                theory = "Theory-HEP" in r["cat"]
                papers.append((r["id"], date, year, t, len(date), "article" in r["type"], theory,
                               r["cc"], r["ccx"], r["nau"], r["nref"], len(r["ref"])))
                for author, name in zip(r.get("au", []), r.get("nm", [])):
                    authorships.append((r["id"], author, initial(name), name_string(name)))
                if theory:
                    categories.append((r["id"], r["cat"], r["arx"]))
                citing.extend([r["id"]] * len(r["ref"]))
                cited.extend(r["ref"])

    p = pl.DataFrame(papers, orient="row", schema=dict(
        id=pl.Int32, date=pl.String, year=pl.Int32, t=pl.Float64, prec=pl.Int8, article=pl.Boolean,
        theory=pl.Boolean, cc=pl.Int32, ccx=pl.Int32, nau=pl.Int32, nref=pl.Int32, nlink=pl.Int32))
    a = pl.DataFrame(authorships, orient="row", schema=dict(
        paper=pl.Int32, author=pl.Int32, initial=pl.String, name=pl.String))
    keys = a.select("name").unique().sort("name").with_row_index("name_key")
    a = (a.join(keys, on="name", how="left", maintain_order="left").drop("name")
          .with_columns(pl.col("name_key").cast(pl.Int32)))
    c = pl.DataFrame(dict(citing=np.frombuffer(citing, np.int32), cited=np.frombuffer(cited, np.int32)))
    k = pl.DataFrame(categories, orient="row",
                     schema=dict(id=pl.Int32, cat=pl.List(pl.String), arx=pl.List(pl.String)))

    for name, table in dict(papers=p, authorships=a, refs=c, categories=k).items():
        table.write_parquet(f"{out}/{name}.parquet")
        size = os.path.getsize(f"{out}/{name}.parquet") / 1e6
        print(f"{name:12s} {table.height:>10,} rows  {size:5.0f} MB")

    theory = p.filter("theory")
    print(f"\ntheory records: {theory.height:,}; without a date: {theory['year'].null_count()}")
    print(f"authorships: {a.height:,}; without an author id: {a['author'].null_count()}; "
          f"author ids: {a['author'].n_unique():,}; name keys: {a['name_key'].n_unique():,}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
