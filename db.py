"""Read-only Postgres connection for the dashboard.

DuckDB attaches the database named by DATABASE_URL and runs the dashboard SQL
against it. Locally that variable comes from the environment or a .env file.
On Streamlit Community Cloud, put it in secrets.toml:

    DATABASE_URL = "postgresql://user:password@host:5432/job_intelligence"
"""

from __future__ import annotations

import os

import duckdb
from dotenv import load_dotenv

load_dotenv()


def get_dsn() -> str:
    dsn = os.getenv("DATABASE_URL")
    if not dsn:
        try:
            import streamlit as st

            dsn = st.secrets.get("DATABASE_URL")
        except Exception:
            dsn = None
    if not dsn:
        raise RuntimeError(
            "DATABASE_URL is required (environment variable, .env, or Streamlit secret)"
        )
    return dsn


def connect() -> duckdb.DuckDBPyConnection:
    """Open DuckDB with Postgres attached as the default catalog."""
    conn = duckdb.connect()
    conn.execute("INSTALL postgres; LOAD postgres;")
    conn.execute(f"ATTACH '{get_dsn()}' AS pg (TYPE postgres)")
    conn.execute("USE pg")
    return conn
