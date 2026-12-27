# LLM Report Summariser with Guardrails

**Rajesh Reddy - Data Analyst portfolio project 3**
Python (pandas, numpy, matplotlib) - SQL equivalents included - synthetic data only

## Business problem

Every month someone turns a KPI table into a short summary for managers.
A language model can draft that summary in seconds, but it can also
invent a number, reverse a direction, or confidently explain a cause
that is not in the data. In reporting, one wrong number destroys trust
in the whole pack.

This project shows the safe pattern: the model never touches raw tables
and never decides what the numbers are. Python computes the facts first,
the summariser may only write from those facts, and a separate validator
checks the draft before a human analyst signs it off.

## How it works

1. **KPI table.** 24 months of synthetic monthly KPIs (Jan 2025 to
   Dec 2026): orders, revenue, average order value, conversion rate,
   cancellation rate and online revenue share. Equivalent warehouse SQL
   is in `sql/kpi_fact_pack_queries.sql`.
2. **Fact pack.** For each month, Python computes a small checked set of
   facts: current value, previous value, month-on-month change,
   year-on-year change where available, direction, and the top 3 movers.
   This fact pack is the only source of truth (`output/fact_packs.json`).
3. **Summariser.** Two modes share the same fact pack and validator:
   - Template mode (used for every result in this repo): deterministic
     wording built only from fact-pack values. No API key needed and
     fully reproducible.
   - LLM API mode (designed and documented, not run for these results):
     `build_prompt()` in `summariser.py` returns the exact system and
     user prompts an LLM would receive, with rules such as "every number
     must appear in the fact pack" and "never explain why a metric
     moved". See `prompts/example_prompt.txt`. No live API call is
     claimed anywhere in this project.
4. **Validator (the guardrails).** Every draft is checked for:
   - ungrounded numbers: any number not in the fact pack fails;
   - causal claims: phrases like "because", "due to" and "driven by"
     fail, because the fact pack contains no causes;
   - wrong direction: "rose" next to a metric that fell fails;
   - missing sections: Headline, What moved, Watch-outs and Next check
     are all required;
   - length: drafts over the word limit fail.
5. **Human review.** The summary itself ends with a next-check line, and
   nothing is sent without an analyst confirming the largest movers
   against source data. AI drafts, a human verifies.

## Verified results (from the actual run, 27 Dec 2026)

- 23 monthly summaries generated (Feb 2025 to Dec 2026).
- 23 of 23 clean summaries passed every guardrail check.
- Mean summary length 72 words, and every summary named all 3 of its
  top movers (100% top-mover coverage).
- Adversarial test: each clean summary was deliberately corrupted in
  four ways (invented number, invented cause, wrong direction, missing
  section), giving 92 corrupted drafts plus 23 clean controls, 115
  tests in total. The validator made the correct pass or fail decision
  on 115 of 115 tests: every corrupted draft was caught, and no clean
  draft was wrongly blocked.

Latest example (December 2026):

> Headline: December 2026 revenue was GBP 230,950, +10.2% versus the
> previous month (GBP 209,580).
> What moved: Revenue rose +10.2% to GBP 230,950; Cancellation rate fell
> -7.2% to 4.62%; Average order value rose +6.9% to GBP 245.17.
> Watch-outs: Cancellation rate was 4.62% (-7.2% month on month). The
> fact pack contains no cause, so none is stated here.
> Next check: A human analyst should confirm the largest movers against
> source data before this summary is shared.

## Honest limitations

- The published results use template mode, not a live LLM. The value
  being demonstrated is the guardrail design around the model: fact
  pack in, validator out, human sign-off. Wiring `build_prompt()` to an
  API is a small step, but it has not been run or measured here, so no
  LLM quality claim is made.
- The adversarial tests are corruptions I designed, so 115 of 115 shows
  the validator catches these known failure types. It does not prove it
  catches every possible hallucination. A real deployment would add
  tests from actual model outputs and keep the human review step.
- The validator checks numbers, direction words, causal phrases,
  sections and length. It cannot judge whether the chosen emphasis is
  the right business story. That judgement stays with the analyst.
- All data is synthetic. No employer or customer data was used.

## Files

- `summariser.py` - data generation, fact packs, prompt builder,
  template summariser, validator, evaluation and charts.
- `data/kpi_monthly.csv` - the synthetic KPI table (24 rows).
- `data_dictionary.csv` - every column explained.
- `DATA_PROVENANCE.md` - source, seed, checksums and reproduction steps.
- `sql/kpi_fact_pack_queries.sql` - warehouse SQL equivalents.
- `prompts/example_prompt.txt` - exact prompts for LLM API mode.
- `output/summaries.md` - all 23 generated summaries.
- `output/fact_packs.json` - the checked facts behind each summary.
- `output/evaluation.csv` - guardrail pass, length and coverage per month.
- `output/guardrail_tests.csv` - all 115 adversarial test results.
- `output/summary.json` - headline results.
- `output/linkedin-*.png` - charts of the work.

## Reproduce

```bash
python3 summariser.py
```

Requires Python with pandas, numpy and matplotlib. The run regenerates
the data from the fixed seed, so outputs match the checksums in
`DATA_PROVENANCE.md`.

## AI assistance

This project was built with AI assistance and verified by running the
code and checking the outputs above. The design point of the project is
exactly that split: AI helps draft, deterministic checks and a human
analyst verify.
