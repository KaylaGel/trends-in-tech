# Trends in Tech (Tools & Technologies)

Dashboard for skill demand across engineering domains. It reads two tables from job listings and derived tools and technologies. 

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
