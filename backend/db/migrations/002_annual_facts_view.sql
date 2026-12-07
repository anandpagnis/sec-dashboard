-- The latest-filed annual value of each metric for each fiscal year (the year the period ends).
-- Annual means a 10-K value covering 300 to 380 days, or a point-in-time value. When several filings
-- report the same year (restatements), the window function keeps the newest one.

CREATE VIEW annual_facts AS
SELECT c.ticker      AS company,
       f.taxonomy,
       f.tag,
       f.unit,
       f.fiscal_year,
       NULLIF(f.period_start, '') AS period_start,
       f.period_end,
       f.value,
       f.accession,
       f.form,
       f.filed,
       'xbrl:' || f.taxonomy || ':' || f.tag || ':FY' || f.fiscal_year AS locator
FROM (
    SELECT facts.*,
           CAST(strftime('%Y', period_end) AS INTEGER) AS fiscal_year,
           ROW_NUMBER() OVER (
               PARTITION BY cik, taxonomy, tag, unit, strftime('%Y', period_end)
               ORDER BY period_end DESC, COALESCE(filed, '') DESC, (form = '10-K') DESC
           ) AS newest
    FROM facts
    WHERE form IN ('10-K', '10-K/A')
      AND (period_start = '' OR julianday(period_end) - julianday(period_start) BETWEEN 300 AND 380)
) AS f
JOIN companies AS c ON c.cik = f.cik
WHERE f.newest = 1;
