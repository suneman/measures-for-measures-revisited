# Data

The tables are not in git. Download them from Zenodo, https://doi.org/10.5281/zenodo.25790092, and put them here.

Source: the INSPIRE literature database, https://inspirehep.net, downloaded through its public
API from 24 December 2026 with `code/fetch_inspire.py`. INSPIRE's metadata is CC0, and so are these
tables.

| File | Rows | What |
|---|---|---|
| `papers.parquet` | 1,913,104 | every INSPIRE record: `id`, `date`, `year`, `t` (decimal year), `prec` (length of the date string), `article`, `theory`, `cc` and `ccx` (INSPIRE's citation counts with and without self-citations), `nau` (authors), `nref` (references), `nlink` (references that point to a record) |
| `refs.parquet` | 45,745,387 | every citation between records: `citing`, `cited` |
| `authorships.parquet` | 540,741 | authors of the records tagged Theory-HEP: `paper`, `author` (INSPIRE author id), `initial`, `name_key` |
| `categories.parquet` | 239,604 | Theory-HEP records: `id`, `cat` (INSPIRE categories), `arx` (arXiv categories) |
| `topics.parquet` | 156,603 | topic of each paper in the analysis, from its references: `id`, `t20`, `t100`, `t400` (`code/build_topics.py`) |
| `shares.parquet` | 340,578 | credit shares after Shen & Barabasi: `paper`, `author`, `share` (`code/build_shares.py`) |

No names. `initial` is the first letter of the surname. `name_key` is a number shared by all
authorships with the same surname and first given initial; it is used for one robustness check.
Author ids are INSPIRE's public identifiers: `https://inspirehep.net/authors/<id>`.
