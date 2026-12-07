-- Companies, filings and reported XBRL values. Applied once, in file-name order, by db/database.py.

CREATE TABLE companies (
    cik              TEXT PRIMARY KEY,
    ticker           TEXT NOT NULL UNIQUE,
    name             TEXT,
    sic_description  TEXT,
    fiscal_year_end  TEXT,
    facts_loaded_at  TEXT,          -- when XBRL facts were last imported
    years_json       TEXT,          -- fiscal years with a 10-K, as a JSON list
    years_fetched_at TEXT
);

-- One parsed 10-K per row; payload is the FilingDetail JSON the parser produced.
CREATE TABLE filings (
    accession    TEXT PRIMARY KEY,
    ticker       TEXT NOT NULL,
    fiscal_year  INTEGER,
    filing_date  TEXT,
    report_date  TEXT,
    payload      TEXT NOT NULL,
    stored_at    TEXT NOT NULL
);
CREATE INDEX filings_by_company_year ON filings (ticker, fiscal_year);

-- One row per value a company reported in XBRL. period_start is '' for point-in-time values
-- (balance sheet items) so the uniqueness rule below also covers them.
CREATE TABLE facts (
    cik                  TEXT NOT NULL,
    taxonomy             TEXT NOT NULL,
    tag                  TEXT NOT NULL,
    unit                 TEXT NOT NULL,
    period_start         TEXT NOT NULL DEFAULT '',
    period_end           TEXT NOT NULL,
    value                REAL NOT NULL,
    accession            TEXT NOT NULL,
    form                 TEXT NOT NULL,
    fiscal_year_reported INTEGER,
    fiscal_period        TEXT,
    filed                TEXT,
    UNIQUE (cik, taxonomy, tag, unit, period_start, period_end, accession)
);
CREATE INDEX facts_lookup ON facts (cik, tag, period_end);

-- One metric for every company in a period (SEC "frames"), for ranking a company against all filers.
CREATE TABLE frames (
    taxonomy     TEXT NOT NULL,
    tag          TEXT NOT NULL,
    unit         TEXT NOT NULL,
    period       TEXT NOT NULL,
    cik          TEXT NOT NULL,
    entity_name  TEXT,
    value        REAL NOT NULL,
    accession    TEXT,
    PRIMARY KEY (taxonomy, tag, unit, period, cik)
);

-- Text embeddings, keyed by a hash of model and text, so each passage is embedded once.
CREATE TABLE embeddings (
    key     TEXT PRIMARY KEY,
    model   TEXT NOT NULL,
    dims    INTEGER NOT NULL,
    vector  BLOB NOT NULL
);
