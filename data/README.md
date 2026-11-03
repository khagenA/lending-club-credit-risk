# Data provenance and restrictions

The original repository cites the historical LendingClub data mirror at:
https://www.kaggle.com/datasets/wordsforthewise/lending-club

No original CSV or borrower-level data is distributed in this prepared project.
The provided archival data contained only issue dates Oct-Dec 2015. Before
publication, verify the original source, licensing/redistribution permissions,
release snapshot date, and feature availability at underwriting time.

Place the original `accepted_2007_to_2018Q4.csv` locally under `data/`, or
pass an absolute path using `--data`. This folder's CSV files are gitignored.

Historical outcomes in this specific snapshot are incomplete. The baseline
excludes unresolved loans; as a consequence it is not a deployable prospective
credit underwriting predictor.
