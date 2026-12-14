# CS950 — Transfer fee premiums and player adaptation in the Premier League

## Final analysis (Python)

Use Python 3.11 or 3.12, from the repository root:

```sh
python -m pip install -r requirements.txt
python scripts/statistical_analysis.py
jupyter lab
```

The script writes the results JSON, influence and residual tables, and vector figures. Open **03_statistical_analysis.ipynb** for the guided analysis. It also runs the analysis and checks its point estimates against the independently recalculated reference in report/diagnostics_verified.json. The reference was generated directly from the published cohort and original valuation extract; it is retained as an audit cross-check, not an input to estimation. Bootstrap draws are fixed (1,000 draws, destination clubs sampled within Big Six and other groups). All analysis is now in Python.

## Data exploration and reconstruction (optional)

01_data_exploration.ipynb describes the original exploration. 02_data_preparation.ipynb is the revised preparation pipeline, requiring the original local appearances.csv that exceeds GitHub's per-file limit. The final archived analytical cohort (data/processed/analysis_cohort_revised.csv) and raw dated valuations are sufficient for all final analyses without that large appearance file. The exact original Kaggle export date/version is not known; do not assume a newer rolling release reproduces this cohort. The committed raw snapshots have stable Git blob IDs: transfers.csv f0a216960ab91a5aec148e44679b90ce99477d50 (175,165 records); player_valuations.csv a9bb5f19329142dbcb27cbbd0c9986db5fa18bf4 (656,301 records); analytical cohort e0d8a262f50b86d1bfe23e55291f55368f9e3090 (378 rows). These are provenance identifiers, not a claim about a Kaggle version.

## Data audit

- Correcting the 2020 international window (5 October) recovers nine arrivals including Thomas Partey and Raphinha; six effective-date exceptions remain in window_review.csv. Transfer dates are not necessarily registration dates. The analysis labels the nine recovered arrivals using the official summer register; 133 other transfers remain unmarked.
- Reviewed aliases include Łukasz Fabiański, Sokratis and Valentino Livramento. Missing ratings are not imputed. The rating_minutes_review.csv lists remaining cases for inspection.
- Nicolas Pépé's zero-minute contradiction was corrected to 2,010 from the independent Arsenal 2019/20 league statistics. A rapid subsequent transfer within 30 days flags loan-back or other early exits, e.g. William Saliba. Recorded zero fees are not necessarily free transfers.
- 378 arrivals represent 341 players and 27 destinations. Five-year follow-up is not implied: the second-year comparison concerns only same-destination players with all required ratings, through 2023/24.
- The earlier analysis snapshots and superseded notebooks are under archive/. They are not part of the final run order.

## Methods and interpretation

The positive fee difference survives outlier exclusion, Huber regression and earlier-valuation 2SLS. The data disfavour unit elasticity, but IV depends on unverified exclusion/error-independence assumptions. Club-bootstrap intervals are approximate because only six clubs are in the Big Six; repeated players are also considered in alternative standard errors. Origin-league comparisons are exploratory (Holm correction provided), and the residual-performance analysis is retrospective rather than causal.

## Sources

- [Transfermarkt-derived Player Scores](https://www.kaggle.com/datasets/davidcariboo/player-scores) and [source pipeline](https://github.com/dcaribou/transfermarkt-datasets).
- [SofaScore seasonal ratings](https://www.kaggle.com/datasets/akshankrithick/sofascore-seasonwise-ratings-football-soccer).
- [Premier League summer 2020 register](https://www.premierleague.com/en/news/1674059); additional source URLs are in the original verification table and preparation notebook.
- [FBref Arsenal 2019/20](https://fbref.com/en/squads/18bb7c10/2019-2020/c9/Arsenal-Stats-Premier-League).

The final assessment PDF and LaTeX source are distributed separately to avoid publishing the student ID or assessed report in this public repository. The statistical results and vector figures are committed here. The complete Python script and the executed notebook were independently verified on GitHub Actions ([successful reproduction run](https://github.com/sjav96/cs950-coursework/actions/runs/49387623824); [publication run](https://github.com/sjav96/cs950-coursework/actions/runs/49387630422)). File paths and commands are intentionally confined to this documentation.
