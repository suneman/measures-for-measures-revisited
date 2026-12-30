# make            every number and figure, from the tables in data/
# make tables     the tables themselves, from a fresh download (hours; see data/README.md)
# make si         the supplementary information (needs LaTeX)

RUN = uv run -q
D = data
M = $(RUN) code/matrices.py $(D)

all: results figures

results:
	$(RUN) code/check_data.py $(D)                    > results/check_data.txt
	$(RUN) code/groups.py $(D) --json results/groups.json > results/groups.txt
	$(RUN) code/how_many_papers.py $(D)               > results/how_many_papers.txt
	$(RUN) code/one_physicist.py $(D)                 > results/one_physicist.txt
	$(M) --json results/matrices_year.json            > results/matrices_year.txt
	$(M) --norm none                                  > results/matrices_none.txt
	$(M) --norm ratio                                 > results/matrices_ratio.txt
	$(M) --norm year+team                             > results/matrices_year+team.txt
	$(M) --norm t100                                  > results/matrices_t100.txt
	$(M) --norm placebo100                            > results/matrices_placebo100.txt
	$(M) --window all                                 > results/matrices_all_citations.txt
	$(M) --window 10                                  > results/matrices_ten_years.txt
	$(M) --authors name                               > results/matrices_names.txt
	$(M) --no-self-citations                          > results/matrices_no_self_citations.txt
	$(M) --min-papers 10                              > results/matrices_10_papers.txt
	$(M) --min-papers 50                              > results/matrices_50_papers.txt
	$(M) --credit                                     > results/matrices_credit.txt
	$(RUN) code/hirsch.py $(D)                        > results/hirsch.txt

figures:
	$(RUN) code/figures.py results figures

# From scratch. RAW is where the download goes (about 200 MB).
RAW = raw
tables:
	python3 code/fetch_inspire.py theory $(RAW)
	python3 code/fetch_inspire.py rest $(RAW)
	$(RUN) code/build_tables.py $(RAW) $(D)
	$(RUN) code/build_topics.py $(D)                  > results/build_topics.txt
	$(RUN) code/build_shares.py $(D)                  > results/build_shares.txt

si: 
	$(RUN) code/si_tables.py results si/table_choices.tex
	cd si && latexmk -pdf -quiet si.tex && latexmk -c -quiet si.tex

.PHONY: all results figures tables si
