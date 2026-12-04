"""
Tool-trend dashboard.

Reads silver.jobs_cleaned and gold.skills_extracted (a Parquet snapshot in
data/, or Postgres when DATABASE_URL is set; see db.py) and shows how
often Data Engineering and AI / ML postings mention each tool. Share is
recomputed here so it stays correct when filters span countries, seniorities,
or skill types. Raw counts track scrape volume, so the charts use share.

The ETL that fills those tables lives in a separate private repo.

Run:
  streamlit run app.py
"""

from __future__ import annotations

from datetime import date, timedelta

from dotenv import load_dotenv

load_dotenv()

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from db import connect
from trends import (
    FOCUS_ROLES,
    aggregate_mentions,
    attach_share,
    contrast,
    dense_series,
    half_changes,
    mover_slice,
    order_roles,
    role_totals,
    top_skills,
)

SILVER = "silver.jobs_cleaned"
SKILLS = "gold.skills_extracted"

WINDOWS = (
    ("Last 8 weeks", 56),
    ("Last 12 weeks", 84),
    ("Last 6 months", 183),
    ("All postings", None),
)
GRAINS = {"Week": "week", "Month": "month"}
SKILL_PALETTE = list(px.colors.qualitative.Dark24)
ROLE_COLORS = {
    "Data Engineering": "#1d4e89",
    "AI / ML": "#c2410c",
}
THIN_SAMPLE = 30


@st.cache_resource
def get_db():
    return connect()


def _in_clause(values: list[str]) -> str:
    return ", ".join(["?"] * len(values))


def _job_filters(
    roles: list[str],
    countries: list[str],
    seniorities: list[str],
    title_kw: str,
) -> tuple[str, list]:
    clauses = [
        "date_posted IS NOT NULL",
        f"role_category IN ({_in_clause(roles)})",
        f"country IN ({_in_clause(countries)})",
        f"seniority IN ({_in_clause(seniorities)})",
        "(? = '' OR title ILIKE ?)",
    ]
    params: list = [*roles, *countries, *seniorities, title_kw, f"%{title_kw}%"]
    return " AND ".join(clauses), params


@st.cache_data(ttl=300)
def load_filter_options() -> dict:
    db = get_db()
    countries = db.execute(
        f"SELECT DISTINCT country FROM {SILVER} WHERE country IS NOT NULL ORDER BY 1"
    ).df()["country"].tolist()
    roles = db.execute(
        f"SELECT DISTINCT role_category FROM {SILVER} WHERE role_category IS NOT NULL ORDER BY 1"
    ).df()["role_category"].tolist()
    seniorities = db.execute(
        f"SELECT DISTINCT seniority FROM {SILVER} WHERE seniority IS NOT NULL ORDER BY 1"
    ).df()["seniority"].tolist()
    return {
        "countries": countries,
        "roles": order_roles(roles),
        "seniorities": seniorities,
    }


@st.cache_data(ttl=300)
def load_bounds(
    roles: tuple[str, ...],
    countries: tuple[str, ...],
    seniorities: tuple[str, ...],
    title_kw: str,
) -> tuple[date | None, date | None]:
    where, params = _job_filters(list(roles), list(countries), list(seniorities), title_kw)
    row = get_db().execute(
        f"SELECT MIN(date_posted), MAX(date_posted) FROM {SILVER} WHERE {where}",
        params,
    ).fetchone()
    return row[0], row[1]


@st.cache_data(ttl=300)
def load_mentions(
    roles: tuple[str, ...],
    countries: tuple[str, ...],
    seniorities: tuple[str, ...],
    title_kw: str,
    skill_type: str,
    grain: str,
    start: str,
    end: str,
) -> pd.DataFrame:
    grain_sql = GRAINS[grain]
    where, params = _job_filters(list(roles), list(countries), list(seniorities), title_kw)
    sql = f"""
        WITH job_skills AS (
            SELECT job_id, lower(trim(skill)) AS skill, skill_type
            FROM (
                SELECT job_id, unnest(required_skills) AS skill, 'required' AS skill_type
                FROM {SKILLS}
                UNION ALL
                SELECT job_id, unnest(preferred_skills) AS skill, 'preferred' AS skill_type
                FROM {SKILLS}
            )
            WHERE skill IS NOT NULL AND trim(skill) != ''
        ),
        jobs AS (
            SELECT job_id, date_posted, role_category
            FROM {SILVER}
            WHERE {where}
              AND date_posted BETWEEN CAST(? AS DATE) AND CAST(? AS DATE)
        )
        SELECT
            j.role_category AS role,
            CAST(date_trunc('{grain_sql}', j.date_posted) AS DATE) AS period,
            s.skill,
            COUNT(DISTINCT j.job_id) AS mentions
        FROM jobs j
        JOIN job_skills s USING (job_id)
        WHERE (? = 'all' OR s.skill_type = ?)
        GROUP BY 1, 2, 3
    """
    kind = skill_type.lower()
    frame = get_db().execute(sql, [*params, start, end, kind, kind]).df()
    if frame.empty:
        return pd.DataFrame(columns=["role", "period", "skill", "mentions"])
    frame["period"] = pd.to_datetime(frame["period"])
    frame["mentions"] = frame["mentions"].astype(int)
    return frame


@st.cache_data(ttl=300)
def load_volume(
    roles: tuple[str, ...],
    countries: tuple[str, ...],
    seniorities: tuple[str, ...],
    title_kw: str,
    grain: str,
    start: str,
    end: str,
) -> pd.DataFrame:
    grain_sql = GRAINS[grain]
    where, params = _job_filters(list(roles), list(countries), list(seniorities), title_kw)
    frame = get_db().execute(
        f"""
        SELECT
            role_category AS role,
            CAST(date_trunc('{grain_sql}', date_posted) AS DATE) AS period,
            COUNT(*) AS jobs
        FROM {SILVER}
        WHERE {where}
          AND date_posted BETWEEN CAST(? AS DATE) AND CAST(? AS DATE)
        GROUP BY 1, 2
        ORDER BY 2, 1
        """,
        [*params, start, end],
    ).df()
    if frame.empty:
        return pd.DataFrame(columns=["role", "period", "jobs"])
    frame["period"] = pd.to_datetime(frame["period"])
    frame["jobs"] = frame["jobs"].astype(int)
    return frame


@st.cache_data(ttl=300)
def load_title_counts(
    roles: tuple[str, ...],
    countries: tuple[str, ...],
    seniorities: tuple[str, ...],
    title_kw: str,
    start: str,
    end: str,
) -> pd.DataFrame:
    """Postings per actual job title within each role category."""
    where, params = _job_filters(list(roles), list(countries), list(seniorities), title_kw)
    return get_db().execute(
        f"""
        SELECT role_category AS role, title, COUNT(*) AS postings
        FROM {SILVER}
        WHERE {where}
          AND date_posted BETWEEN CAST(? AS DATE) AND CAST(? AS DATE)
          AND title IS NOT NULL
        GROUP BY 1, 2
        ORDER BY 1, 3 DESC, 2
        """,
        [*params, start, end],
    ).df()


@st.cache_data(ttl=300)
def load_jobs(
    roles: tuple[str, ...],
    countries: tuple[str, ...],
    seniorities: tuple[str, ...],
    title_kw: str,
    start: str,
    end: str,
) -> pd.DataFrame:
    where, params = _job_filters(list(roles), list(countries), list(seniorities), title_kw)
    return get_db().execute(
        f"""
        SELECT title, company, location, role_category, seniority, country, date_posted, url
        FROM {SILVER}
        WHERE {where}
          AND date_posted BETWEEN CAST(? AS DATE) AND CAST(? AS DATE)
        ORDER BY date_posted DESC NULLS LAST
        LIMIT 200
        """,
        [*params, start, end],
    ).df()


def _theme() -> str:
    try:
        return "plotly_dark" if st.context.theme.type == "dark" else "plotly_white"
    except Exception:
        return "plotly_white"


def _style(fig: go.Figure, height: int, bottom: int = 48) -> go.Figure:
    fig.update_layout(
        template=_theme(),
        height=height,
        margin=dict(l=8, r=16, t=56, b=bottom),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, title=None),
        font=dict(size=13),
    )
    fig.update_xaxes(automargin=True)
    fig.update_yaxes(automargin=True)
    return fig


def _role_color(role: str, index: int) -> str:
    return ROLE_COLORS.get(role, SKILL_PALETTE[index % len(SKILL_PALETTE)])


def _skill_colors(skills: list[str]) -> dict[str, str]:
    return {skill: SKILL_PALETTE[i % len(SKILL_PALETTE)] for i, skill in enumerate(sorted(skills))}


def _fmt_day(value) -> str:
    ts = pd.Timestamp(value)
    return ts.strftime("%-d %b %Y")


def _as_dates(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    if "period" in out.columns:
        out["period"] = pd.to_datetime(out["period"])
    return out


def _time_axis(fig: go.Figure, grain: str) -> None:
    fig.update_xaxes(
        type="date",
        tickformat="%b %Y" if grain == "Month" else "%d %b",
        nticks=8,
        tickangle=-35,
    )


def _window_start(min_date: date, max_date: date, days: int | None) -> date:
    if days is None:
        return min_date
    return max(min_date, max_date - timedelta(days=days))


def chart_share_ranking(totals: pd.DataFrame, skills: list[str]) -> go.Figure | None:
    part = totals[totals["skill"].isin(skills)].copy()
    if part.empty:
        return None
    part["role"] = pd.Categorical(part["role"], order_roles(part["role"].unique().tolist()), ordered=True)
    colors = {role: _role_color(role, i) for i, role in enumerate(order_roles(part["role"].unique().tolist()))}
    fig = px.bar(
        part,
        x="share",
        y="skill",
        color="role",
        barmode="group",
        orientation="h",
        color_discrete_map=colors,
        custom_data=["mentions", "jobs"],
    )
    fig.update_traces(
        hovertemplate="%{y}<br>%{fullData.name}: %{x:.1f}% (%{customdata[0]} of %{customdata[1]} postings)<extra></extra>"
    )
    fig.update_layout(
        xaxis_title="Share of postings (%)",
        yaxis_title=None,
        yaxis={"categoryorder": "total ascending"},
        bargap=0.25,
    )
    fig.update_xaxes(ticksuffix="%")
    return _style(fig, max(340, 32 * part["skill"].nunique() + 120))


def chart_volume(volume: pd.DataFrame, grain: str) -> go.Figure | None:
    if volume.empty:
        return None
    plot = _as_dates(volume).sort_values("period")
    colors = {role: _role_color(role, i) for i, role in enumerate(order_roles(plot["role"].unique().tolist()))}
    fig = px.bar(
        plot,
        x="period",
        y="jobs",
        color="role",
        barmode="group",
        color_discrete_map=colors,
    )
    fig.update_traces(hovertemplate="%{x|%d %b %Y}<br>%{fullData.name}: %{y} postings<extra></extra>")
    fig.update_layout(xaxis_title=None, yaxis_title="Postings", bargap=0.25)
    _time_axis(fig, grain)
    return _style(fig, 280, bottom=64)


def chart_trends(
    series: pd.DataFrame,
    skills_by_role: dict[str, list[str]],
    grain: str,
) -> go.Figure | None:
    if series.empty or not any(skills_by_role.values()):
        return None
    series = _as_dates(series)
    roles = [role for role in order_roles(series["role"].unique().tolist()) if skills_by_role.get(role)]
    if not roles:
        return None
    colors = _skill_colors(sorted({skill for skills in skills_by_role.values() for skill in skills}))
    height = 340 * len(roles) + 80
    fig = make_subplots(
        rows=len(roles),
        cols=1,
        shared_xaxes=True,
        # About 100px between panels. A fixed fraction breaks plotly's limit past 8 roles.
        vertical_spacing=100 / height if len(roles) > 1 else 0.08,
        subplot_titles=[
            f"{role} · {int(series.loc[series['role'] == role].drop_duplicates('period')['jobs'].sum())} postings"
            for role in roles
        ],
    )
    seen: set[str] = set()
    for row, role in enumerate(roles, start=1):
        part = series[series["role"] == role]
        for skill in skills_by_role.get(role, []):
            skill_rows = part[part["skill"] == skill].copy()
            if skill_rows.empty or int(skill_rows["mentions"].sum()) == 0:
                continue
            skill_rows["share"] = pd.to_numeric(skill_rows["share"], errors="coerce")
            if skill_rows["share"].notna().sum() == 0:
                continue
            fig.add_trace(
                go.Scatter(
                    x=skill_rows["period"],
                    y=skill_rows["share"],
                    name=skill,
                    mode="lines+markers",
                    legendgroup=skill,
                    showlegend=skill not in seen,
                    line=dict(color=colors[skill], width=2.4),
                    marker=dict(size=8, color=colors[skill]),
                    customdata=skill_rows[["mentions", "jobs"]],
                    hovertemplate=(
                        f"{skill}<br>%{{x|%d %b %Y}}: %{{y:.1f}}%"
                        "<br>%{customdata[0]} of %{customdata[1]} postings<extra></extra>"
                    ),
                    connectgaps=False,
                ),
                row=row,
                col=1,
            )
            seen.add(skill)
        fig.update_yaxes(title_text="Share (%)", ticksuffix="%", rangemode="tozero", row=row, col=1, range=[0, 100])
        _time_axis(fig, grain)
    if not seen:
        return None
    return _style(fig, height, bottom=64)


def chart_movers(moves: pd.DataFrame) -> go.Figure | None:
    if moves.empty:
        return None
    plot = moves.sort_values("change_pp")
    colors = ["#15803d" if value > 0 else "#b91c1c" for value in plot["change_pp"]]
    fig = go.Figure(go.Bar(
        x=plot["change_pp"],
        y=plot["skill"],
        orientation="h",
        marker_color=colors,
        customdata=plot[["earlier_share", "recent_share", "earlier_mentions", "earlier_jobs", "recent_mentions", "recent_jobs"]],
        hovertemplate=(
            "%{y}: %{x:+.1f} pp<br>"
            "earlier %{customdata[0]:.1f}% (%{customdata[2]} of %{customdata[3]})<br>"
            "later %{customdata[1]:.1f}% (%{customdata[4]} of %{customdata[5]})"
            "<extra></extra>"
        ),
    ))
    fig.update_layout(xaxis_title="Change in share (percentage points)", yaxis_title=None)
    fig.add_vline(x=0, line_width=1, line_color="rgba(128,128,128,0.6)")
    return _style(fig, max(280, 28 * len(plot) + 100))


def chart_contrast(gaps: pd.DataFrame, role_a: str, role_b: str) -> go.Figure | None:
    if gaps.empty:
        return None
    plot = gaps.sort_values("gap_pp")
    colors = ["#1d4e89" if value >= 0 else "#c2410c" for value in plot["gap_pp"]]
    fig = go.Figure(go.Bar(
        x=plot["gap_pp"],
        y=plot["skill"],
        orientation="h",
        marker_color=colors,
        customdata=plot[["share_a", "share_b", "mentions_a", "jobs_a", "mentions_b", "jobs_b"]],
        hovertemplate=(
            "%{y}<br>"
            + f"{role_a}: "
            + "%{customdata[0]:.1f}% (%{customdata[2]} of %{customdata[3]})<br>"
            + f"{role_b}: "
            + "%{customdata[1]:.1f}% (%{customdata[4]} of %{customdata[5]})"
            + "<extra></extra>"
        ),
    ))
    fig.update_layout(
        xaxis_title="Percentage-point gap",
        yaxis_title=None,
    )
    fig.add_vline(x=0, line_width=1, line_color="rgba(128,128,128,0.6)")
    return _style(fig, max(360, 28 * len(plot) + 110))


MAX_ROLE_CARDS = 4
TITLES_SHOWN = 3


def _role_summary(roles: list[str], volume: pd.DataFrame, totals: pd.DataFrame, titles: pd.DataFrame) -> None:
    """One card per role when few are selected; totals and a table when many are."""
    jobs_by_role = volume.groupby("role")["jobs"].sum() if not volume.empty else pd.Series(dtype=int)
    distinct_tools = totals["skill"].nunique() if not totals.empty else 0

    def _leader(role: str):
        hit = totals[totals["role"] == role].head(1)
        return None if hit.empty else hit.iloc[0]

    def _titles(role: str) -> tuple[str, int]:
        """The most common actual titles behind a category, and how many distinct titles it holds."""
        part = titles[titles["role"] == role] if not titles.empty else titles
        if part.empty:
            return "", 0
        top = ", ".join(f"{row.title} ({row.postings})" for row in part.head(TITLES_SHOWN).itertuples())
        more = len(part) - TITLES_SHOWN
        return (f"{top}, +{more} more" if more > 0 else top), len(part)

    if len(roles) <= MAX_ROLE_CARDS:
        cols = st.columns(len(roles) + 1)
        for col, role in zip(cols, roles):
            jobs = int(jobs_by_role.get(role, 0))
            leader = _leader(role)
            help_text = None
            if leader is not None:
                help_text = f"Most mentioned: {leader['skill']} in {leader['share']:.0f}% of postings"
            col.metric(role, f"{jobs:,} postings", help=help_text, border=True)
            common, _ = _titles(role)
            if common:
                col.caption(f"Titles: {common}")
            if 0 < jobs < THIN_SAMPLE:
                col.caption(f"Thin sample — shares will jump around with {jobs} postings.")
        cols[-1].metric("Distinct tools", f"{distinct_tools:,}", border=True)
        return

    thin = [role for role in roles if 0 < int(jobs_by_role.get(role, 0)) < THIN_SAMPLE]
    cols = st.columns(4)
    cols[0].metric("Postings", f"{int(jobs_by_role.sum()):,}", border=True)
    cols[1].metric("Roles", f"{len(roles):,}", border=True)
    cols[2].metric("Distinct tools", f"{distinct_tools:,}", border=True)
    cols[3].metric(
        "Thin-sample roles",
        f"{len(thin):,}",
        help=f"Roles with fewer than {THIN_SAMPLE} postings. Their shares will jump around.",
        border=True,
    )
    rows = []
    for role in roles:
        jobs = int(jobs_by_role.get(role, 0))
        leader = _leader(role)
        common, distinct = _titles(role)
        rows.append({
            "Role": role,
            "Postings": jobs,
            "Common titles": common,
            "Distinct titles": distinct,
            "Top tool": None if leader is None else leader["skill"],
            "Top tool share": None if leader is None else float(leader["share"]),
            "Sample": "Thin" if 0 < jobs < THIN_SAMPLE else "",
        })
    table = pd.DataFrame(rows).sort_values("Postings", ascending=False)
    st.dataframe(
        table,
        hide_index=True,
        width="stretch",
        column_config={
            "Postings": st.column_config.ProgressColumn(
                "Postings", format="%d", min_value=0, max_value=max(int(table["Postings"].max()), 1),
            ),
            "Common titles": st.column_config.TextColumn(
                "Common titles", width="large",
                help="Actual posting titles behind the role category, most frequent first, with posting counts.",
            ),
            "Top tool share": st.column_config.NumberColumn("Top tool share", format="%.0f%%"),
        },
    )


def _ranking_table(totals: pd.DataFrame, share: pd.DataFrame, volume: pd.DataFrame, changes: pd.DataFrame) -> pd.DataFrame:
    if totals.empty:
        return totals
    periods = sorted(pd.to_datetime(volume["period"].unique()))
    dense = dense_series(share, volume, totals["skill"].unique().tolist(), min_jobs=1)
    trends = {}
    for (role, skill), part in dense.groupby(["role", "skill"], sort=False):
        by_period = part.set_index("period")["share"]
        trends[(role, skill)] = [
            0.0 if period not in by_period.index or pd.isna(by_period.loc[period]) else round(float(by_period.loc[period]), 1)
            for period in periods
        ]

    def _blank(value) -> float:
        if value is None or pd.isna(value):
            return float("nan")
        return round(float(value), 1)

    change_cols = changes.set_index(["role", "skill"]) if not changes.empty else None
    rows = []
    for record in totals.itertuples(index=False):
        key = (record.role, record.skill)
        earlier = recent = change = float("nan")
        if change_cols is not None and key in change_cols.index:
            hit = change_cols.loc[key]
            earlier = _blank(hit["earlier_share"])
            recent = _blank(hit["recent_share"])
            change = _blank(hit["change_pp"])
        points = trends.get(key, [])
        rows.append({
            "Tool": record.skill,
            "Role": record.role,
            "Share": round(float(record.share), 1),
            "Mentions": int(record.mentions),
            "Postings": int(record.jobs),
            "Earlier": earlier,
            "Later": recent,
            "Change": change,
            "Trend": [0.0 if point is None or pd.isna(point) else float(point) for point in points],
        })
    table = pd.DataFrame(rows)
    if table.empty:
        return table
    table["Role"] = pd.Categorical(table["Role"], order_roles(table["Role"].unique().tolist()), ordered=True)
    return table.sort_values(["Role", "Share"], ascending=[True, False])


def main() -> None:
    st.set_page_config(page_title="Tool trends · reskilled", layout="wide")
    st.title("Tool trends")
    st.caption(
        "Share of postings that mention each tool, for Data Engineering and AI engineering. "
        "AI engineering is the AI / ML category: titles such as AI engineer, ML engineer, and data scientist. "
        "Share uses the postings in that period as the denominator, so a busier scrape week does not look like higher adoption."
    )

    try:
        options = load_filter_options()
    except Exception as exc:
        st.error(
            "Could not read Postgres. Start it with `docker compose up -d postgres` and run the pipeline "
            "so `silver.jobs_cleaned` and `gold.skills_extracted` are loaded."
        )
        st.caption(str(exc))
        return

    if not options["roles"]:
        st.info("No jobs are loaded yet. Run the pipeline, then refresh.")
        return

    default_roles = [role for role in FOCUS_ROLES if role in options["roles"]] or options["roles"][:1]

    with st.sidebar:
        st.header("Filters")
        roles = st.multiselect("Role", options["roles"], default=default_roles)
        window_label = st.radio("History", [label for label, _ in WINDOWS], index=len(WINDOWS) - 1)
        grain = st.segmented_control("Group postings by", list(GRAINS), default="Week") or "Week"
        countries = st.multiselect("Country", options["countries"], default=options["countries"])
        seniorities = st.multiselect("Seniority", options["seniorities"], default=options["seniorities"])
        skill_type = st.radio("Skill type", ["All", "Required", "Preferred"], horizontal=True)
        title_kw = st.text_input("Title contains", placeholder="e.g. analytics engineer")
        hide_generic = st.checkbox("Hide generic terms", value=True, help="Drops non-tools such as agile, communication, and the role name itself.")
        per_role = st.slider("Tools per role", 4, 12, 8)
        min_jobs = st.slider(
            "Minimum postings to plot a point",
            1, 25, 5,
            key="min_postings",
            help="Periods with fewer postings than this are left blank on the trend lines, so one job cannot pin a tool at 100%.",
        )

    if not roles or not countries or not seniorities:
        st.info("Select at least one role, country, and seniority.")
        return

    roles = order_roles(roles)
    window_days = dict(WINDOWS)[window_label]
    try:
        min_date, max_date = load_bounds(tuple(roles), tuple(countries), tuple(seniorities), title_kw)
    except Exception as exc:
        st.error(f"Could not read posting dates. {exc}")
        return
    if min_date is None or max_date is None:
        st.info("No postings match these filters.")
        return

    start = _window_start(min_date, max_date, window_days)
    start_s, end_s = start.isoformat(), max_date.isoformat()
    grain_label = "weeks starting Monday" if grain == "Week" else "calendar months"
    st.caption(
        f"{_fmt_day(start)} – {_fmt_day(max_date)} · {grain_label}. "
        "The window is counted back from the latest posting in this filter, not from today."
    )

    try:
        mentions = aggregate_mentions(
            load_mentions(tuple(roles), tuple(countries), tuple(seniorities), title_kw, skill_type, grain, start_s, end_s),
            hide_generic,
        )
        volume = load_volume(tuple(roles), tuple(countries), tuple(seniorities), title_kw, grain, start_s, end_s)
    except Exception as exc:
        st.error(f"Could not load tool mentions. {exc}")
        return

    volume = volume[volume["role"].isin(roles)]
    if not mentions.empty:
        mentions = mentions[mentions["role"].isin(roles)]
    totals = role_totals(mentions, volume)
    share = attach_share(mentions, volume)
    leaders = top_skills(totals, per_role)

    try:
        titles = load_title_counts(tuple(roles), tuple(countries), tuple(seniorities), title_kw, start_s, end_s)
    except Exception as exc:
        st.warning(f"Could not load job titles. {exc}")
        titles = pd.DataFrame(columns=["role", "title", "postings"])
    _role_summary(roles, volume, totals, titles)

    st.subheader("Which tools show up most")
    st.caption(f"Top {per_role} tools in each selected role, over this window. Length is the percent of postings that mention the tool.")
    if not leaders:
        st.info("No tools were extracted for this filter.")
    else:
        ranking = chart_share_ranking(totals, leaders)
        if ranking is not None:
            st.plotly_chart(ranking, width="stretch")

    st.subheader("How that share moves")
    hide_note = (
        f" Periods with fewer than {min_jobs} postings are left blank, so a handful of jobs cannot read as 100% adoption."
        if min_jobs > 1 else ""
    )
    st.caption(
        "Bars are the postings in each period — the denominator. "
        "Lines are the percent of those postings that mention the tool."
        + hide_note
    )
    volume_chart = chart_volume(volume, grain)
    if volume_chart is not None:
        st.plotly_chart(volume_chart, width="stretch")
    tool_options = totals.sort_values("share", ascending=False)["skill"].drop_duplicates().tolist() if not totals.empty else []
    signature = (tuple(roles), tuple(countries), tuple(seniorities), title_kw, skill_type, grain, start_s, end_s, hide_generic, per_role)
    if st.session_state.get("tool_sig") != signature:
        st.session_state.tool_sig = signature
        st.session_state.chart_mode = "Top tools"
        st.session_state.chosen_tools = leaders
    mode = st.radio("Tools on the trend chart", ["Top tools", "Choose tools"], horizontal=True, key="chart_mode")
    if mode == "Choose tools":
        chosen = st.multiselect(
            "Tools",
            tool_options,
            key="chosen_tools",
            help="The same tools are drawn on every selected role, including roles that barely mention them.",
        )
        skills_by_role = {role: chosen for role in roles}
    else:
        chosen = []
        skills_by_role = {}
        for role in roles:
            role_top = totals.loc[totals["role"] == role].nlargest(per_role, "share")["skill"].tolist()
            skills_by_role[role] = role_top
            for skill in role_top:
                if skill not in chosen:
                    chosen.append(skill)
    if not chosen:
        st.info("Select at least one tool.")
    else:
        series = dense_series(share, volume, chosen, min_jobs)
        trend = chart_trends(series, skills_by_role, grain)
        if trend is None and not series.empty and int(series["mentions"].sum()) > 0:
            st.info('No period has enough postings to plot. Lower "Minimum postings to plot a point" in the sidebar.')
        elif trend is None:
            st.info("None of the selected tools were mentioned in this window.")
        else:
            st.plotly_chart(trend, width="stretch")

    st.subheader("What gained or lost ground")
    changes, meta = half_changes(share, volume)
    earlier_periods = meta.get("earlier_periods") or []
    recent_periods = meta.get("recent_periods") or []
    if not earlier_periods:
        st.info("This window has only one period, so there is no earlier half to compare.")
    else:
        st.caption(
            f"Earlier: {_fmt_day(earlier_periods[0])} – {_fmt_day(earlier_periods[-1])}. "
            f"Later: {_fmt_day(recent_periods[0])} – {_fmt_day(recent_periods[-1])}. "
            "Change is percentage points of postings, and a tool has to clear a small mention floor before it is shown."
        )
        mover_cols = st.columns(len(roles))
        for column, role in zip(mover_cols, roles):
            with column:
                st.markdown(f"**{role}**")
                role_meta = meta.get("roles", {}).get(role, {})
                earlier_jobs = role_meta.get("earlier_jobs", 0)
                recent_jobs = role_meta.get("recent_jobs", 0)
                st.caption(f"{earlier_jobs} postings earlier · {recent_jobs} later")
                if earlier_jobs < 15 or recent_jobs < 15:
                    st.warning("One half of this window is a thin sample. Large swings are a few postings, not a market shift.")
                moves = mover_slice(changes[changes["role"] == role] if not changes.empty else changes)
                figure = chart_movers(moves)
                if figure is None:
                    st.info("Not enough repeat mentions to measure a move.")
                else:
                    st.plotly_chart(figure, width="stretch")

    if len(roles) == 2:
        st.subheader(f"Where {roles[0]} and {roles[1]} differ")
        st.caption(
            f"Positive bars are a larger share of {roles[0]} postings. "
            f"Negative bars are a larger share of {roles[1]} postings. "
            "Tools have to be among the leaders in at least one role."
        )
        gaps = contrast(totals, roles[0], roles[1])
        figure = chart_contrast(gaps, roles[0], roles[1])
        if figure is None:
            st.info("Not enough overlap to compare these roles.")
        else:
            jobs_a = int(volume.loc[volume["role"] == roles[0], "jobs"].sum())
            jobs_b = int(volume.loc[volume["role"] == roles[1], "jobs"].sum())
            if jobs_a < THIN_SAMPLE or jobs_b < THIN_SAMPLE:
                st.warning(
                    f"Sample sizes: {roles[0]} {jobs_a} postings, {roles[1]} {jobs_b} postings. "
                    "Read the gap as a direction when either side is this small."
                )
            st.plotly_chart(figure, width="stretch")
    elif len(roles) > 2:
        st.caption("Select exactly two roles to compare their tool mixes directly.")

    st.subheader("All tools in this window")
    table = _ranking_table(totals, share, volume, changes)
    if table.empty:
        st.info("No tools to list.")
    else:
        query = st.text_input("Filter the table", placeholder="e.g. spark, dbt, pytorch")
        shown = table
        if query.strip():
            shown = table[table["Tool"].str.contains(query.strip(), case=False, na=False)]
        st.dataframe(
            shown,
            hide_index=True,
            height=480,
            width="stretch",
            column_config={
                "Tool": st.column_config.TextColumn("Tool"),
                "Role": st.column_config.TextColumn("Role"),
                "Share": st.column_config.NumberColumn("Share %", format="%.1f"),
                "Mentions": st.column_config.NumberColumn("Mentions"),
                "Postings": st.column_config.NumberColumn("Postings", help="Postings in this role and window. This is the denominator for Share."),
                "Earlier": st.column_config.NumberColumn("Earlier %", format="%.1f"),
                "Later": st.column_config.NumberColumn("Later %", format="%.1f"),
                "Change": st.column_config.NumberColumn("Change (pp)", format="%+.1f"),
                "Trend": st.column_config.LineChartColumn("Share over time", y_min=0),
            },
        )

    with st.expander("Postings in this window"):
        try:
            jobs = load_jobs(tuple(roles), tuple(countries), tuple(seniorities), title_kw, start_s, end_s)
        except Exception as exc:
            st.warning(str(exc))
            jobs = pd.DataFrame()
        if jobs.empty:
            st.info("No postings in this window.")
        else:
            st.caption(f"{len(jobs)} most recent postings (200 max).")
            st.dataframe(
                jobs,
                hide_index=True,
                width="stretch",
                column_config={
                    "title": st.column_config.TextColumn("Title"),
                    "company": st.column_config.TextColumn("Company"),
                    "location": st.column_config.TextColumn("Location"),
                    "role_category": st.column_config.TextColumn("Role"),
                    "seniority": st.column_config.TextColumn("Seniority"),
                    "country": st.column_config.TextColumn("Country"),
                    "date_posted": st.column_config.DateColumn("Posted", format="YYYY-MM-DD"),
                    "url": st.column_config.LinkColumn("Link", display_text="View"),
                },
            )

    with st.expander("How tool names are grouped"):
        st.markdown(
            "A few duplicate extractions are merged before the charts are drawn: "
            "`apache spark` with `spark`, `apache airflow` with `airflow`, `postgres` with `postgresql`, "
            "`data modelling` with `data modeling`, and the same kind of alias for Kafka, Flink, GCP, AWS, "
            "Kubernetes, scikit-learn, Power BI, and CI/CD. "
            "Related but distinct names stay separate — `pyspark` is not folded into `spark`. "
            "Generic terms such as agile and communication are hidden while that filter is on."
        )


if __name__ == "__main__":
    main()
