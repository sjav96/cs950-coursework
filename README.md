# Transfer fee premiums and player adaptation in the Premier League

CS950 – Foundations of Computational Data Analytics. The study covers eligible summer arrivals from the five major European leagues during 2018/19–2023/24.

## Reproduce the reported statistics

The archived analytical cohort is sufficient to reproduce the statistical analysis without downloading any large source datasets. From the repository root, with Node.js 20 or newer (no external Node dependencies):

```sh
node scripts/revised_analysis.mjs
```

The script regenerates `report/revised_results.json`. It includes the 1,000-draw destination-club bootstrap, group-held-out five-fold prediction, fee-model specification sensitivity (estimated versus unit valuation elasticity), alternate sample restrictions, integrity checks, and per-transfer residuals. Random seeds are fixed. The analysis uses recorded positive fees, not an estimate of total financial costs. The analysis is retrospective and observational.

For independent Python point-estimate verification and figures:

```sh
python -m pip install -r requirements.txt
jupyter lab
```

Open `06_revised_research_questions.ipynb` with the working directory at the repository root, and run all cells. The notebook reads the archived cohort and the results JSON, independently checks point estimates and regenerates figures. The bootstrap intervals are produced by the Node script.

## Rebuild the analytical cohort from raw data (optional)

The raw inputs are Transfermarkt-derived Player Scores and SofaScore seasonal ratings. The repository contains the raw extracts that fit GitHub's file limits and the official-transfer audit, plus the archived analytical cohort. The original large `appearances.csv` extract is intentionally not tracked. Obtain the matching source snapshot (not necessarily the current rolling Kaggle release) from the original project data and place it in the Transfermarkt data directory. A newer snapshot may contain revisions and will not necessarily regenerate the same cohort.

Run `05_revised_data_preparation.ipynb` from the repository root to rebuild the cohort. The earlier notebooks 01–04 and the provisional cohort are retained for traceability, not required for reproducing the final results. Do not run the old preparation notebook as a replacement for the revised one.

The nine October 2020 arrivals have additional transfer-type labels applied in the revised analysis script and Python verification notebook, so the unlabelled records in the preparation output are not an inconsistency. Source: [Premier League summer 2020 register](https://www.premierleague.com/en/news/1674059) and [deadline-day register](https://www.premierleague.com/en/news/1850822). The remaining 133 unmarked arrivals are intentionally not treated as confirmed permanent transfers. The six effective-date exceptions remain outside the analysed cohort.

## Sources

- [Transfermarkt-derived Player Scores (Kaggle)](https://www.kaggle.com/datasets/davidcariboo/player-scores); [source pipeline](https://github.com/dcaribou/transfermarkt-datasets).
- [SofaScore Football Player Ratings 2017–2024 (Kaggle)](https://www.kaggle.com/datasets/akshankrithick/sofascore-seasonwise-ratings-football-soccer).
- Premier League summer registers and window announcements; individual URLs are retained in the transfer audit and preparation notebook.
- [FBref Arsenal 2019/20 playing time](https://fbref.com/en/squads/18bb7c10/2019-2020/c9/Arsenal-Stats-Premier-League) for the independently corrected Nicolas Pépé league-minute value.

## Interpretation and limitations

The estimated log-fee model gives a +30.6% Big Six fee difference, but fixing valuation elasticity to one yields −2.0% with an interval spanning zero. These are distinct specifications. The first-season origin association remains negative with a higher playing-time threshold; the second-season follow-up is a selected same-destination sample. The residual correlations are weak; the model for participation has limited out-of-fold predictive accuracy. Missing ratings and unobserved contract terms, wages, injuries and team quality limit the conclusions. Six Big Six destination clusters and repeated player arrivals also constrain uncertainty estimates.

The report is a separate PDF for assessment. File paths and execution details are deliberately confined to this repository documentation.
