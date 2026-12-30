"""Download INSPIRE literature records, keeping only what the project needs. Standard library only.

  python3 -I code/fetch_inspire.py theory  TMPDIR      # every record tagged Theory-HEP, all years
  python3 -I code/fetch_inspire.py rest    TMPDIR      # everything else (to count citations from all of INSPIRE)

The set is split by record number (recid) into ranges of at most 1000 hits, so each query is one page and nothing can be
lost or doubled between pages. Every range is written to TMPDIR/<set>/<from>-<to>.jsonl.gz when complete; a rerun resumes.
Optional FROM TO limit a run to part of the recid range; three such runs side by side stay under half the API limit. API limit: 15 requests per 5 s. Metadata is CC0; abstracts, keywords and emails are not requested.

One line per record: id, date (earliest_date: YYYY, YYYY-MM or YYYY-MM-DD), type, cat (INSPIRE categories), arx (arXiv
categories), cc / ccx (citation counts by INSPIRE, with / without self-citations), nau (author count), au (author ids),
nm (author names), ref (cited record ids, in order, duplicates removed), nref (number of references, linked or not).
For `rest`, au and nm are left out: big collaborations would dominate the download."""
import gzip, json, os, sys, time, urllib.error, urllib.parse, urllib.request
which, tmp = sys.argv[1], sys.argv[2]; lo, hi = (int(sys.argv[3]), int(sys.argv[4])) if len(sys.argv) > 4 else (1, None)
if len(sys.argv) not in (3, 5): sys.exit('give no range, or FROM and TO as two arguments')
BASE = "https://inspirehep.net/api/literature"
FIELDS = ("control_number,earliest_date,document_type,inspire_categories.term,arxiv_eprints.categories,citation_count,"
          "citation_count_without_self_citations,author_count,references.record,references.reference.label")
if which == "theory": Q, FIELDS = "inspire_categories.term:Theory-HEP", FIELDS + ",authors.record,authors.full_name"
elif which == "rest": Q = "not inspire_categories.term:Theory-HEP"
else: sys.exit("theory or rest")
out = os.path.join(tmp, which); os.makedirs(out, exist_ok=True)

def get(q, size, fields, sort=None):
    p = dict(q=q, size=size, fields=fields)
    if sort: p["sort"] = sort
    url = BASE + "?" + urllib.parse.urlencode(p)
    for k in range(12):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"Accept": "application/json"}), timeout=45) as r:
                return json.load(r)["hits"]
        except (urllib.error.URLError, TimeoutError, ConnectionError, ValueError, KeyError) as e:
            print(f"  retry {k + 1}: {type(e).__name__} {e}", flush=True); time.sleep(min(60, 5 * 2 ** k) if k else 1)
    sys.exit("gave up on " + q)
rid = lambda o: int(o["record"]["$ref"].rsplit("/", 1)[1])
def slim(h):
    m = h["metadata"]; refs = m.get("references", [])
    d = dict(id=int(m["control_number"]), date=m.get("earliest_date"), type=m.get("document_type", []),
             cat=sorted({c["term"] for c in m.get("inspire_categories", []) if "term" in c}),
             arx=[c for e in m.get("arxiv_eprints", []) for c in e.get("categories", [])],
             cc=m.get("citation_count"), ccx=m.get("citation_count_without_self_citations"), nau=m.get("author_count"),
             ref=list(dict.fromkeys(rid(r) for r in refs if "record" in r)), nref=len(refs))
    if which == "theory":
        a = m.get("authors", []); d["au"] = [rid(x) if "record" in x else None for x in a]; d["nm"] = [x.get("full_name") for x in a]
    return d

total = get(Q, 1, "control_number")["total"]
top = 1 + max(int(h["metadata"]["control_number"]) for q in ("recid 3000000->99999999",)
              for h in get(q, 1000, "control_number", "mostrecent")["hits"]) + 200000   # margin; the final count is checked below
top = min(top, hi) if hi else top
done = {}
for f in os.listdir(out):
    if f.endswith(".jsonl.gz"): a, b = map(int, f.split(".")[0].split("-")); done[a] = b
print(f"{which}: INSPIRE reports {total} records; recids up to about {top}; {len(done)} ranges already here; this run covers {lo}-{top}", flush=True)
a, width, n, t0 = lo, 2000, 0, time.time()
while a <= top:
    if a in done: a = done[a] + 1; continue
    b = min(a + width - 1, top); h = get(f"{Q} and recid {a}->{b}", 1000, FIELDS)
    if h["total"] > 1000 or len(h["hits"]) != h["total"]:
        if a == b: sys.exit(f"cannot split {a}")
        width = max(1, int((b - a + 1) * min(.5, 700 / max(h["total"], 1)))); time.sleep(.5); continue
    f = os.path.join(out, f"{a}-{b}.jsonl.gz")
    with gzip.open(f + ".part", "wt") as g:
        for x in h["hits"]: g.write(json.dumps(slim(x), separators=(",", ":")) + "\n")
    os.rename(f + ".part", f); n += h["total"]
    print(f"{time.time() - t0:6.0f}s  {a}-{b}: {h['total']}  (this run {n} of {total})", flush=True)
    a = b + 1; width = int(min(200000, max(50, width * min(4, 800 / max(h["total"], 1))))); time.sleep(.5)
ids = set(); rows = 0
for f in os.listdir(out):
    if f.endswith(".jsonl.gz"):
        with gzip.open(os.path.join(out, f), "rt") as g:
            for l in g: rows += 1; ids.add(json.loads(l)["id"])
print(f"DONE{f' part {lo}-{top}, all files so far' if hi else ''}: {rows} rows, {len(ids)} distinct records, INSPIRE reported {total}", flush=True)
