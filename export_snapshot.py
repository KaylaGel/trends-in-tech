"""Write the Parquet snapshot the deployed dashboard reads.

Reads the two dashboard tables from the Postgres named by DATABASE_URL and
writes only the columns the dashboard uses to data/. Commit data/ and push to
publish the new snapshot.

    DATABASE_URL=postgresql://... python export_snapshot.py
"""

from __future__ import annotations

import os
import sys

from db import DATA_DIR, TABLES, connect_postgres, snapshot_path


def main() -> int:
    dsn = os.getenv("DATABASE_URL")
    if not dsn:
        print("Set DATABASE_URL to the Postgres to export from.", file=sys.stderr)
        return 1
    DATA_DIR.mkdir(exist_ok=True)
    conn = connect_postgres(dsn)
    for table, columns in TABLES.items():
        path = snapshot_path(table)
        conn.execute(
            f"COPY (SELECT {columns} FROM {table} ORDER BY job_id) "
            f"TO '{path}' (FORMAT parquet, COMPRESSION zstd)"
        )
        rows = conn.execute("SELECT COUNT(*) FROM read_parquet(?)", [str(path)]).fetchone()[0]
        size_kb = path.stat().st_size / 1024
        print(f"{table}: {rows} rows -> {path.relative_to(DATA_DIR.parent)} ({size_kb:.0f} KB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
