"""Data access for the dashboard.

By default the dashboard reads a Parquet snapshot in data/, so the deployed
app never connects to a database. Set DATABASE_URL in the environment (or a
.env file) to read the live Postgres tables instead, for local work.

Refresh the snapshot with export_snapshot.py.
"""

from __future__ import annotations

import os
from pathlib import Path

import duckdb
from dotenv import load_dotenv

load_dotenv()

DATA_DIR = Path(__file__).parent / "data"

# Only the columns the dashboard reads. The export writes exactly these.
TABLES = {
    "silver.jobs_cleaned": (
        "job_id, title, company, location, role_category, seniority, "
        "country, date_posted, url"
    ),
    "gold.skills_extracted": "job_id, required_skills, preferred_skills",
}


def snapshot_path(table: str) -> Path:
    return DATA_DIR / f"{table.split('.', 1)[1]}.parquet"


def connect_postgres(dsn: str) -> duckdb.DuckDBPyConnection:
    """Open DuckDB with Postgres attached read-only as the default catalog."""
    conn = duckdb.connect()
    conn.execute("INSTALL postgres; LOAD postgres;")
    conn.execute(f"ATTACH '{dsn}' AS pg (TYPE postgres, READ_ONLY)")
    conn.execute("USE pg")
    return conn


def connect_snapshot() -> duckdb.DuckDBPyConnection:
    """Load the Parquet snapshot into in-memory tables with the Postgres names."""
    conn = duckdb.connect()
    for table in TABLES:
        path = snapshot_path(table)
        if not path.exists():
            raise RuntimeError(
                f"{path} is missing. Run export_snapshot.py with DATABASE_URL set, "
                "or set DATABASE_URL to read Postgres directly."
            )
        schema = table.split(".", 1)[0]
        conn.execute(f"CREATE SCHEMA IF NOT EXISTS {schema}")
        conn.execute(f"CREATE TABLE {table} AS SELECT * FROM read_parquet(?)", [str(path)])
    return conn


def connect() -> duckdb.DuckDBPyConnection:
    dsn = os.getenv("DATABASE_URL")
    return connect_postgres(dsn) if dsn else connect_snapshot()
