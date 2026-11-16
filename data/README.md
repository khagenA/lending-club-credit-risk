# Data sources and provenance

## Primary dataset

The local source used for this project is the Kaggle mirror [All Lending Club loan data](https://www.kaggle.com/datasets/wordsforthewise/lending-club), particularly `accepted_2007_to_2018Q4.csv.gz`. The records originated from LendingClub's historical public loan performance data; its former [loan data download page](https://www.lendingclub.com/info/download-data.action) now redirects to LendingClub's current site, so the original archive and its contemporaneous terms could not be verified here.

The original analysis used a local subset with **121,746 records** issued between October and December 2015. The v0.2 pipeline profiles the broader 2007–2018 collection and extracts the existing 2012–2014 resolved-loan cohort. The recorded profile and cohort reports document this input; the original cohort rules remain unchanged.

The Kaggle dataset page lists the mirror as “CC0: Public Domain.” Its publisher says the data originated with LendingClub and notes that LendingClub's terms of service may impose restrictions. The Kaggle designation does not establish that LendingClub independently authorized CC0 licensing, and the upstream rights and restrictions remain unverified. This repository does not redistribute raw or processed loan-level data.

## Local layout

Store downloaded files locally under `data/raw/`:

```text
data/
├── README.md
└── raw/
    └── accepted_2007_to_2018Q4.csv.gz
```

For the original v0.1 baseline, place its input CSV at a local path and pass that file path to `--data`. The v0.1 baseline loader has a separate schema and is not the v0.2 chronological cohort pipeline.

## Validation record

For each dataset version, record the source URL, access date, filename, SHA-256 hash, row count, schema summary, origination dates, outcome-status distribution, and known data restrictions. A label-maturity assessment is required before chronological modeling.

## Key caveats

Historical `loan_status` describes outcomes observed by a particular data snapshot. Recently issued loans may not have reached a final outcome. Excluding them can bias a study of default risk. Fields updated during servicing or repayment must not be used as origination-time predictors.
