"""The robustness table of the SI, read from results/matrices_*.txt.

    uv run code/si_tables.py results si/table_choices.tex
"""
# /// script
# requires-python = ">=3.11"
# ///
import sys

results, out = sys.argv[1], sys.argv[2]
COLUMNS = ["Surname", "Papers per year", "h / career years", "h-index", "Best paper", "Median", "Average"]
ROWS = [("year", "As in the post"), None,
        ("none", "Plain counts"), ("ratio", "Count / mean of the year"), ("year+team", "Year and team size out"), None,
        ("t100", "Year and topic out (100 topics)"), ("placebo100", "Same, topics dealt at random"), None,
        ("all_citations", "All citations to date"), ("ten_years", "First ten years"),
        ("no_self_citations", "Self-citations out$^{*}$"), None,
        ("names", "Authors by name, not id"), None,
        ("10_papers", "10+ papers"), ("50_papers", "50+ papers")]


def read(name):
    lines = open(f"{results}/matrices_{name}.txt").read().splitlines()
    authors = int(lines[1].split()[0])
    table = {}
    for line in lines[4:]:
        label, numbers = line[:36].strip(), line[36:].split()
        table[label] = (float(numbers[0]), float(numbers[1]), float(numbers[2]), float(numbers[3]))
    return authors, table


tex = ["\\begin{tabular}{lr" + "r" * len(COLUMNS) + "}", "\\toprule",
       " & Authors & Surname & Papers & $h$ / career & $h$ & Best & Median & Average \\\\",
       " & & & per year & years & & paper & & \\\\", "\\midrule"]
for row in ROWS:
    if row is None:
        tex.append("\\addlinespace")
        continue
    authors, table = read(row[0])
    tex.append(f"{row[1]} & {authors:,} & " + " & ".join(f"{table[c][0]:.1f}" for c in COLUMNS) + " \\\\")
tex += ["\\bottomrule", "\\end{tabular}"]
open(out, "w").write("\n".join(tex).replace(",", "{,}") + "\n")

authors, table = read("year")
tex = ["\\begin{tabular}{lrrrr}", "\\toprule", " & Own decile & Next door & Further away & $S$ \\\\", "\\midrule"]
for c in COLUMNS:
    d, sd, nxt, S = table[c]
    tex.append(f"{c.replace('h-index', '$h$-index').replace('h / career', '$h$ / career')} & {d:.1f} & {nxt:.1f} & {100 - d - nxt:.1f} & {S:.3f} \\\\")
tex += ["\\bottomrule", "\\end{tabular}"]
open(out.replace("choices", "main"), "w").write("\n".join(tex) + "\n")

_, table = read("credit")
tex = ["\\begin{tabular}{lrrr}", "\\toprule", " & Own decile & Next door & $S$ \\\\", "\\midrule"]
for label, (d, sd, nxt, S) in table.items():
    tex.append(f"{label} & {d:.1f} & {nxt:.1f} & {S:.3f} \\\\")
tex += ["\\bottomrule", "\\end{tabular}"]
open(out.replace("choices", "credit"), "w").write("\n".join(tex) + "\n")
