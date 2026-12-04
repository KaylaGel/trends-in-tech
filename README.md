# Tool trends

Dashboard for skill demand in Data Engineering and AI / ML job postings. It reads two tables, `silver.jobs_cleaned` and `gold.skills_extracted`. The pipeline that fills them is a separate private repo.

The dashboard reads a Parquet snapshot of those tables from `data/`. It does not connect to the database unless `DATABASE_URL` is set, so the deployed app has no access to it.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py                    # reads data/
DATABASE_URL=postgresql://... streamlit run app.py   # reads Postgres live
```

## Refresh the snapshot

```bash
DATABASE_URL=postgresql://user:password@localhost:5433/job_intelligence python export_snapshot.py
git add data/ && git commit -m "Refresh data snapshot" && git push
```

The export writes only the columns the dashboard uses. Community Cloud redeploys on push.

## Publish on Streamlit Community Cloud

1. In [Streamlit Community Cloud](https://share.streamlit.io), create an app from this repo, branch `main`, file `app.py`.
2. Add no secrets. Do not set `DATABASE_URL` there.

The repo is public, so everything in `data/` is public too, including the job titles, companies, locations and URLs that the postings table shows.
