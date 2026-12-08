"""SQLite database for companies, filings, XBRL facts, frames and embeddings.

One file (default ~/.sec-dashboard/sec.db, or SEC_DASHBOARD_DB). Schema changes live in numbered SQL
files under db/migrations and are applied once, in order. Every method opens its own short-lived
connection, which keeps the class safe to use from async code and worker threads.
"""

import json
import os
import re
import sqlite3
import time
from array import array
from collections.abc import Iterator
from contextlib import closing, contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

from models import FilingDetail

MIGRATIONS = Path(__file__).parent / "migrations"
QUERY_TABLES = {"annual_facts", "facts", "companies"}  # what the read-only query tool may read
STORED_FORMS = ("10-K", "10-K/A", "10-Q", "10-Q/A")     # annual and quarterly reports; others are skipped


def default_db_path() -> Path:
    return Path(os.getenv("SEC_DASHBOARD_DB") or Path.home() / ".sec-dashboard" / "sec.db")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _fresh(stamp: Optional[str], max_age_hours: float) -> bool:
    if not stamp:
        return False
    return datetime.now(timezone.utc) - datetime.fromisoformat(stamp) < timedelta(hours=max_age_hours)


class Database:
    def __init__(self, path: Optional[Path | str] = None):
        self.path = Path(path) if path else default_db_path()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.migrate()

    # -- connections and migrations ---------------------------------------

    @contextmanager
    def connect(self, readonly: bool = False) -> Iterator[sqlite3.Connection]:
        if readonly:
            conn = sqlite3.connect(f"file:{self.path}?mode=ro", uri=True)
        else:
            conn = sqlite3.connect(self.path, timeout=30)
            conn.execute("PRAGMA journal_mode=WAL")
        conn.row_factory = sqlite3.Row
        with closing(conn):
            yield conn

    def migrate(self) -> list[str]:
        applied_now = []
        with self.connect() as conn:
            conn.execute("CREATE TABLE IF NOT EXISTS schema_migrations (version TEXT PRIMARY KEY, applied_at TEXT NOT NULL)")
            done = {row["version"] for row in conn.execute("SELECT version FROM schema_migrations")}
            for script in sorted(MIGRATIONS.glob("*.sql")):
                if script.stem in done:
                    continue
                conn.executescript(f"BEGIN;\n{script.read_text()}\nCOMMIT;")
                conn.execute("INSERT INTO schema_migrations VALUES (?, ?)", (script.stem, _now()))
                conn.commit()
                applied_now.append(script.stem)
        return applied_now

    def size_bytes(self) -> int:
        return self.path.stat().st_size if self.path.exists() else 0

    # -- companies -----------------------------------------------------------

    def upsert_company(self, cik: str, ticker: str, **fields: Any) -> None:
        allowed = {"name", "sic_description", "fiscal_year_end"}
        values = {k: v for k, v in fields.items() if k in allowed and v is not None}
        with self.connect() as conn:
            conn.execute("DELETE FROM companies WHERE ticker = ? AND cik != ?", (ticker.upper(), cik))
            conn.execute("INSERT INTO companies (cik, ticker) VALUES (?, ?) ON CONFLICT (cik) DO UPDATE SET ticker = excluded.ticker",
                         (cik, ticker.upper()))
            for column, value in values.items():
                conn.execute(f"UPDATE companies SET {column} = ? WHERE cik = ?", (value, cik))
            conn.commit()

    def company(self, ticker: str) -> Optional[sqlite3.Row]:
        with self.connect() as conn:
            return conn.execute("SELECT * FROM companies WHERE ticker = ?", (ticker.upper(),)).fetchone()

    def cached_years(self, ticker: str, max_age_hours: float = 24) -> Optional[list[int]]:
        row = self.company(ticker)
        if row is None or not _fresh(row["years_fetched_at"], max_age_hours):
            return None
        return json.loads(row["years_json"])

    def save_years(self, cik: str, ticker: str, years: list[int]) -> None:
        self.upsert_company(cik, ticker)
        with self.connect() as conn:
            conn.execute("UPDATE companies SET years_json = ?, years_fetched_at = ? WHERE cik = ?", (json.dumps(years), _now(), cik))
            conn.commit()

    # -- filings ---------------------------------------------------------------

    def save_filing(self, filing: FilingDetail, fiscal_year: Optional[int]) -> None:
        with self.connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO filings (accession, ticker, fiscal_year, filing_date, report_date, payload, stored_at)"
                " VALUES (?, ?, ?, ?, ?, ?, ?)",
                (filing.accession_number, filing.ticker.upper(), fiscal_year, filing.filing_date, filing.report_date,
                 filing.model_dump_json(), _now()),
            )
            conn.commit()

    def load_filing(self, ticker: str, fiscal_year: int) -> Optional[FilingDetail]:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT payload FROM filings WHERE ticker = ? AND fiscal_year = ? ORDER BY filing_date DESC LIMIT 1",
                (ticker.upper(), fiscal_year),
            ).fetchone()
        return FilingDetail.model_validate_json(row["payload"]) if row else None

    def load_filing_by_accession(self, accession: str) -> Optional[FilingDetail]:
        with self.connect() as conn:
            row = conn.execute("SELECT payload FROM filings WHERE accession = ?", (accession,)).fetchone()
        return FilingDetail.model_validate_json(row["payload"]) if row else None

    # -- facts: import ---------------------------------------------------------

    def facts_fresh(self, cik: str, max_age_hours: float = 24) -> bool:
        with self.connect() as conn:
            row = conn.execute("SELECT facts_loaded_at FROM companies WHERE cik = ?", (cik,)).fetchone()
        return bool(row) and _fresh(row["facts_loaded_at"], max_age_hours)

    def load_facts(self, cik: str, ticker: str, companyfacts: dict) -> int:
        """Import an SEC companyfacts payload in one transaction. Re-importing skips rows already stored."""
        rows = []
        for taxonomy, concepts in (companyfacts.get("facts") or {}).items():
            for tag, concept in concepts.items():
                for unit, entries in (concept.get("units") or {}).items():
                    for e in entries:
                        if e.get("form") not in STORED_FORMS or e.get("val") is None or not e.get("end"):
                            continue
                        rows.append((cik, taxonomy, tag, unit, e.get("start") or "", e["end"], float(e["val"]),
                                     e.get("accn", ""), e["form"], e.get("fy"), e.get("fp"), e.get("filed")))
        self.upsert_company(cik, ticker, name=companyfacts.get("entityName"))
        with self.connect() as conn:
            before = conn.total_changes
            conn.executemany(
                "INSERT OR IGNORE INTO facts (cik, taxonomy, tag, unit, period_start, period_end, value, accession, form,"
                " fiscal_year_reported, fiscal_period, filed) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                rows,
            )
            conn.execute("UPDATE companies SET facts_loaded_at = ? WHERE cik = ?", (_now(), cik))
            conn.commit()
            return conn.total_changes - before - 1

    # -- facts: queries --------------------------------------------------------

    def units(self, cik: str, taxonomy: str, tag: str) -> list[str]:
        with self.connect() as conn:
            return [r["unit"] for r in conn.execute(
                "SELECT DISTINCT unit FROM facts WHERE cik = ? AND taxonomy = ? AND tag = ?", (cik, taxonomy, tag))]

    def tags(self, cik: str) -> list[str]:
        with self.connect() as conn:
            return [r["tag"] for r in conn.execute("SELECT DISTINCT tag FROM facts WHERE cik = ? ORDER BY tag", (cik,))]

    def annual_value(self, cik: str, taxonomy: str, tag: str, unit: str, fiscal_year: int) -> Optional[sqlite3.Row]:
        """Latest-filed annual 10-K value for the fiscal year (the calendar year its period ends)."""
        sql = """
            WITH candidates AS (
                SELECT *, ROW_NUMBER() OVER (
                           ORDER BY period_end DESC, COALESCE(filed, '') DESC, (form = '10-K') DESC) AS newest
                FROM facts
                WHERE cik = :cik AND taxonomy = :taxonomy AND tag = :tag AND unit = :unit
                  AND form IN ('10-K', '10-K/A')
                  AND CAST(strftime('%Y', period_end) AS INTEGER) = :year
                  AND (period_start = '' OR julianday(period_end) - julianday(period_start) BETWEEN 300 AND 380)
            )
            SELECT * FROM candidates WHERE newest = 1"""
        with self.connect() as conn:
            return conn.execute(sql, {"cik": cik, "taxonomy": taxonomy, "tag": tag, "unit": unit, "year": fiscal_year}).fetchone()

    def yearly_series(self, ticker: str, taxonomy: str, tag: str, unit: str, first_year: int, last_year: int) -> list[dict]:
        """One row per fiscal year with the year-over-year change, computed with LAG()."""
        sql = """
            SELECT fiscal_year, value, accession, locator,
                   value - LAG(value) OVER (ORDER BY fiscal_year) AS change,
                   (value - LAG(value) OVER (ORDER BY fiscal_year)) * 100.0
                       / NULLIF(ABS(LAG(value) OVER (ORDER BY fiscal_year)), 0) AS pct_change
            FROM annual_facts
            WHERE company = ? AND taxonomy = ? AND tag = ? AND unit = ? AND fiscal_year BETWEEN ? AND ?
            ORDER BY fiscal_year"""
        with self.connect() as conn:
            return [dict(r) for r in conn.execute(sql, (ticker.upper(), taxonomy, tag, unit, first_year, last_year))]

    def recent_quarters(self, cik: str, taxonomy: str, tag: str, unit: str, limit: int = 4) -> list[dict]:
        """Latest three-month values from 10-Q reports (fourth quarters are only in 10-K annual totals)."""
        sql = """
            SELECT period_start, period_end, value, accession, fiscal_period, filed
            FROM (SELECT *, ROW_NUMBER() OVER (PARTITION BY period_end ORDER BY COALESCE(filed, '') DESC) AS newest
                  FROM facts
                  WHERE cik = ? AND taxonomy = ? AND tag = ? AND unit = ? AND form IN ('10-Q', '10-Q/A')
                    AND period_start != '' AND julianday(period_end) - julianday(period_start) BETWEEN 80 AND 100)
            WHERE newest = 1 ORDER BY period_end DESC LIMIT ?"""
        with self.connect() as conn:
            return [dict(r) for r in conn.execute(sql, (cik, taxonomy, tag, unit, limit))]

    def facts_page(self, cik: str, tag: Optional[str], limit: int, offset: int) -> tuple[list[dict], int]:
        where, params = "cik = ?", [cik]
        if tag:
            where, params = where + " AND tag = ?", params + [tag]
        with self.connect() as conn:
            total = conn.execute(f"SELECT COUNT(*) FROM facts WHERE {where}", params).fetchone()[0]
            rows = conn.execute(
                f"SELECT taxonomy, tag, unit, NULLIF(period_start, '') AS period_start, period_end, value, accession, form, filed"
                f" FROM facts WHERE {where} ORDER BY period_end DESC, tag LIMIT ? OFFSET ?", params + [limit, offset])
            return [dict(r) for r in rows], total

    # -- frames: every company's value for one metric and period ---------------

    def save_frames(self, taxonomy: str, tag: str, unit: str, period: str, frames: dict) -> int:
        rows = [(taxonomy, tag, unit, period, str(d.get("cik")), d.get("entityName"), float(d["val"]), d.get("accn"))
                for d in frames.get("data", []) if d.get("val") is not None]
        with self.connect() as conn:
            conn.execute("DELETE FROM frames WHERE taxonomy = ? AND tag = ? AND unit = ? AND period = ?", (taxonomy, tag, unit, period))
            conn.executemany("INSERT OR REPLACE INTO frames VALUES (?, ?, ?, ?, ?, ?, ?, ?)", rows)
            conn.commit()
        return len(rows)

    def frames_count(self, taxonomy: str, tag: str, unit: str, period: str) -> int:
        with self.connect() as conn:
            return conn.execute("SELECT COUNT(*) FROM frames WHERE taxonomy = ? AND tag = ? AND unit = ? AND period = ?",
                                (taxonomy, tag, unit, period)).fetchone()[0]

    def frame_rank(self, taxonomy: str, tag: str, unit: str, period: str, cik: str, neighbors: int = 3) -> Optional[dict]:
        """Where a company ranks among all filers for one metric, and the companies just above and below it."""
        sql = """
            WITH ranked AS (
                SELECT cik, entity_name, value,
                       RANK() OVER (ORDER BY value DESC) AS position,
                       PERCENT_RANK() OVER (ORDER BY value) AS percentile,
                       COUNT(*) OVER () AS total
                FROM frames WHERE taxonomy = ? AND tag = ? AND unit = ? AND period = ?
            )
            SELECT * FROM ranked
            WHERE position BETWEEN (SELECT position FROM ranked WHERE cik = ?) - ?
                               AND (SELECT position FROM ranked WHERE cik = ?) + ?
            ORDER BY position"""
        with self.connect() as conn:
            rows = [dict(r) for r in conn.execute(sql, (taxonomy, tag, unit, period, cik, neighbors, cik, neighbors))]
        me = next((r for r in rows if r["cik"] == cik), None)
        if me is None:
            return None
        return {"position": me["position"], "total": me["total"], "percentile": round(me["percentile"] * 100, 1),
                "value": me["value"], "nearby": [r for r in rows if r["cik"] != cik]}

    # -- read-only queries for the agent ---------------------------------------

    def run_readonly_query(self, sql: str, max_rows: int = 100, timeout_seconds: float = 3.0) -> tuple[list[str], list[dict]]:
        """Run a single SELECT on the allowed tables. The connection is read-only, an authorizer rejects
        anything except reading allowed tables, long queries are stopped, and rows are capped."""
        query = sql.strip().rstrip(";").strip()
        if not re.match(r"(?is)^(select|with)\b", query):
            raise ValueError("Only SELECT queries are allowed.")

        def authorizer(action, arg1, arg2, _db, _source):
            if action == sqlite3.SQLITE_READ:
                return sqlite3.SQLITE_OK if arg1 in QUERY_TABLES else sqlite3.SQLITE_DENY
            if action in (sqlite3.SQLITE_SELECT, sqlite3.SQLITE_RECURSIVE):
                return sqlite3.SQLITE_OK
            if action == sqlite3.SQLITE_FUNCTION:
                return sqlite3.SQLITE_DENY if (arg2 or "").lower() == "load_extension" else sqlite3.SQLITE_OK
            return sqlite3.SQLITE_DENY

        deadline = time.monotonic() + timeout_seconds
        with self.connect(readonly=True) as conn:
            conn.set_authorizer(authorizer)
            conn.set_progress_handler(lambda: int(time.monotonic() > deadline), 10_000)
            try:
                cursor = conn.execute(f"SELECT * FROM ({query}) LIMIT {int(max_rows)}")
            except sqlite3.DatabaseError as exc:
                raise ValueError(f"Query rejected: {exc}") from exc
            columns = [d[0] for d in cursor.description]
            return columns, [dict(r) for r in cursor.fetchall()]


class EmbeddingStore:
    """Persistent embedding cache for FilingRAG: vectors stored as 32-bit floats."""

    def __init__(self, db: Database):
        self.db = db

    def get_many(self, keys: list[str]) -> dict[str, list[float]]:
        if not keys:
            return {}
        out = {}
        with self.db.connect() as conn:
            for start in range(0, len(keys), 500):
                chunk = keys[start:start + 500]
                marks = ",".join("?" * len(chunk))
                for row in conn.execute(f"SELECT key, vector FROM embeddings WHERE key IN ({marks})", chunk):
                    out[row["key"]] = array("f", row["vector"]).tolist()
        return out

    def put_many(self, model: str, vectors: dict[str, list[float]]) -> None:
        rows = [(k, model, len(v), array("f", v).tobytes()) for k, v in vectors.items() if v]
        with self.db.connect() as conn:
            conn.executemany("INSERT OR REPLACE INTO embeddings VALUES (?, ?, ?, ?)", rows)
            conn.commit()
