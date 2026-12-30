# Measures for measures, revisited

Data, code and supplementary information for the blog post
[Nostalgia, citations, and the h-index](https://sunelehmann.com/blog/measures-for-measures/)
(Sune Lehmann, December 2026). The post revisits Lehmann, Jackson & Lautrup,
[Measures for measures](https://doi.org/10.1038/4441003a) (*Nature*, 2006), on new data.

## The question

Scientists are ranked by single numbers computed from their citation records. Which numbers
deserve it? The 2006 idea: a measure is only worth something if scientists with different values
have different citation records. That can be tested without deciding what quality is.

## The method

1. Sort the scientists by a measure and cut them into ten groups of equal size.
2. For each group, find how its members' papers are cited: the probability that a paper lands in
   each citation class.
3. For each scientist, use Bayes' theorem to ask how likely it is that their whole record was
   drawn from each of the ten groups (built from *other* scientists).
4. A good measure is one where the records put people back in the group the measure chose.
   The score is how many of 100 scientists end up in their own group. Chance is 10.

## The data

The tables are on Zenodo: [10.5281/zenodo.25790092](https://doi.org/10.5281/zenodo.25790092).

Every record in [INSPIRE](https://inspirehep.net) as of 24 December 2026: 1.9 million records and
45.7 million citations. The analysis uses 156,669 articles in high-energy theory with at most ten
authors, and the 3,086 authors with 25 or more of them. A paper's citations are counted for its
first five years, from all of INSPIRE, and each paper is ranked against the papers of its own year.

## The results

| Measure | Own group, of 100 | Own or neighbouring group |
|---|---|---|
| Surname (control) | 10 | 27 |
| Papers per year | 14 | 35 |
| h-index | 29 | 60 |
| Best paper | 41 | 75 |
| Median | 53 | 92 |
| Average | 55 | 92 |

![The ten groups, sorted by surname and by average](figures/groups.png)

Sorted by surname, the ten groups have the same citation distribution. Sorted by average, they fan
out.

![Where Bayes puts the authors of each decile](figures/matrices.png)

- **The ranking of 2006 holds.** Average and median are tied at the top. The h-index is closer to
  papers per year than to the average. It separates the two ends and cannot tell the middle apart:
  in deciles 4–8, between 12 and 17 of 100 end up in their own group.
- **It takes many papers.** From the first ten papers of a career, the right decile is found 27% of
  the time. From 50 papers it is 49%, and 89% within one decile.
- **Hirsch's test.** Hirsch (2007) showed that h after 12 years predicts the citations to the
  papers of the next 12 (correlation 0.60) and that the average does not (0.21). On 523 theorists
  who started when his 50 physicists did, we find the same for h (0.61). But counting papers does
  as well (0.60): the test rewards writing a lot. And the average early predicts the average
  later (0.44; 0.59 among those who kept publishing).
- **It does not hinge on the choices.** Plain counts, another way of taking the year out, all
  citations instead of five years, no self-citations, credit shared between co-authors, authors
  told apart by name instead of identifier: the order of the measures stays. Taking the topic out
  costs the best measures about a fifth of what they pick up, and the order stays.

What this does not say: that citations measure quality; anything about fields with large teams; or
that a scientist belongs to one decile for life, which the test assumes. Details and all
robustness checks are in the [supplementary information](si/si.pdf), which also traces every number
in the post to a file in `results/`.

## Run it

Needs [uv](https://docs.astral.sh/uv/); each script declares its own dependencies.

```
# 1. get the tables (about 200 MB) from https://doi.org/10.5281/zenodo.25790092 into data/
# 2. every number and figure, in about a minute:
make
```

| | |
|---|---|
| `code/m4m.py` | loading, taking the year out, the measures, the Bayesian test |
| `code/matrices.py` | the test of the measures, under any choice of data |
| `code/groups.py` | the ten groups by surname and by average |
| `code/how_many_papers.py` | how many papers it takes to place a scientist |
| `code/one_physicist.py` | one career, paper by paper |
| `code/hirsch.py` | Hirsch's test of predictive power |
| `code/check_data.py` | checks of counts, self-citations and author identifiers |
| `code/fetch_inspire.py`, `build_tables.py`, `build_topics.py`, `build_shares.py` | from INSPIRE to the tables |
| `results/` | the output of every script, as committed |
| `si/` | the supplementary information |

`make tables` downloads INSPIRE afresh and rebuilds the tables. That takes hours, and INSPIRE
changes daily, so the numbers will then differ slightly from the ones here.

## Licence

Code: MIT. Text and figures: CC BY 4.0. Data: CC0, as INSPIRE's metadata.

The analysis and the code were written together with Claude (Anthropic).
