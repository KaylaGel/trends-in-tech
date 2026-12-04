# Tool trends

Dashboard for skill demand in Data Engineering and AI / ML job postings. It only reads two Postgres tables, `silver.jobs_cleaned` and `gold.skills_extracted`. The pipeline that fills them is a separate private repo.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export DATABASE_URL=postgresql://user:password@host:5432/job_intelligence
streamlit run app.py
```

## Publish on Streamlit Community Cloud

The free tier deploys from a **public** GitHub repo. This repo is the one to make public. The ETL repo stays private.

1. Push this repo to GitHub.
2. In [Streamlit Community Cloud](https://share.streamlit.io), create an app from `app.py`.
3. Add the secret `DATABASE_URL` (see `.streamlit/secrets.toml.example`).

The database has to be reachable from the internet. A Postgres instance on `localhost` will not work from Community Cloud. Use a hosted Postgres and give the dashboard a read-only user.

The app needs `SELECT` on `silver.jobs_cleaned` and `gold.skills_extracted` only.
