# Make this project genuinely yours (do not skip)

> v1.1 state (Dec 2026): soil-moisture/saturation features, live 7-day
> forecast CLI + API endpoint, English/Urdu alert messages, and a generated
> results report with charts are built and verified (7 tests passing,
> test PR-AUC 0.1941). The checklist below is what remains *yours* to do —
> especially running it yourself and adding one original contribution.

A scholarship committee — and any interview — will test whether you understand
your own portfolio. An AI-assisted scaffold only becomes your work when you can
explain, modify, and extend it. Complete these before linking it in an
application:

## Must do

- [ ] Run ingestion, training, tests, API, and dashboard yourself. Fix at least
      one error you hit and note what it taught you.
- [ ] Choose the final location list yourself and write 2–3 sentences in the
      README on why those places matter (your city/region is a strength).
- [ ] Check the heavy-rain threshold against the actual rainfall distribution
      in your data. Keep 25 mm or change it — either way, document the reason.
- [ ] Read `artifacts/metrics.json`. Write the real results into the README:
      rows, years, positive rate, validation/test PR-AUC, precision, recall.
      Never copy numbers you did not produce.
- [ ] Add one original contribution, e.g.:
  - a new data source (river gauge, soil moisture, population),
  - an Urdu/English risk-message layer,
  - a calibration or threshold analysis,
  - an error analysis of the worst missed heavy-rain days.
- [ ] Record a 90-second demo video explaining the problem, pipeline, one
      result, and one limitation.
- [ ] Make your own commits with meaningful messages as you do the above.

## Interview questions you must be able to answer

1. Why is heavy rain only a proxy for flood risk? What data would fix that?
2. How did you prevent data leakage? Why split by time instead of shuffling?
3. Why PR-AUC instead of accuracy for rare heavy-rain days?
4. What does a false negative cost here vs a false positive?
5. Why compare a dummy baseline and logistic regression before boosting?
6. What are the limits of reanalysis weather data vs rain gauges?
7. How would this scale to all districts with daily scheduled ingestion?
8. Which DEAI courses/track would help you build v2, and how exactly?

## CV bullet template (fill with your measured numbers only)

> Built a reproducible heavy-rain risk data platform for [N] Pakistani
> locations: Python ETL from Open-Meteo into SQLite/PostgreSQL schema,
> data-quality validation, leakage-safe time-series features, and temporal-split
> model comparison (dummy vs logistic regression vs gradient boosting),
> achieving test PR-AUC [X] and recall [Y] for next-day ≥25 mm rainfall;
> served via FastAPI with a Streamlit dashboard. [GitHub link]

## Motivation-letter angle

Local problem → scattered data → what you built → what the results/limitations
taught you → the specific DEAI track and courses that address those limits →
the system you want to research/build next. Specific beats generic every time.
