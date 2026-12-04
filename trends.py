"""Shape skill mentions into adoption shares for the trend dashboard.

Share is distinct postings that mention a tool divided by postings in that
role and period. Raw mention counts move with scrape volume; share does not.
"""

from __future__ import annotations

import math

import pandas as pd

FOCUS_ROLES = ("Data Engineering", "AI / ML")


_TEXT_COLUMNS = {"role", "skill"}


def _empty(columns: list[str]) -> pd.DataFrame:
    """Zero-row frame with real dtypes, so sorting and nlargest still work."""
    return pd.DataFrame({
        col: pd.Series(
            dtype="object" if col in _TEXT_COLUMNS
            else "datetime64[ns]" if col == "period"
            else "float64"
        )
        for col in columns
    })

# Obvious duplicate names left by extraction. Variants that are different
# products (pyspark vs spark, azure databricks vs databricks) stay separate.
SKILL_ALIASES = {
    "apache spark": "spark",
    "apache airflow": "airflow",
    "apache kafka": "kafka",
    "apache flink": "flink",
    "apache beam": "beam",
    "apache iceberg": "iceberg",
    "apache hudi": "hudi",
    "data modelling": "data modeling",
    "data warehouse": "data warehousing",
    "google cloud platform": "gcp",
    "google cloud": "gcp",
    "amazon web services": "aws",
    "postgres": "postgresql",
    "postgre sql": "postgresql",
    "k8s": "kubernetes",
    "sklearn": "scikit-learn",
    "scikit learn": "scikit-learn",
    "powerbi": "power bi",
    "power-bi": "power bi",
    "ci cd": "ci/cd",
    "cicd": "ci/cd",
}

# Terms that show up as "skills" but are not tools or technologies.
GENERIC_SKILLS = frozenset({
    "agile",
    "scrum",
    "kanban",
    "communication",
    "written communication",
    "verbal communication",
    "teamwork",
    "collaboration",
    "leadership",
    "mentoring",
    "coaching",
    "problem solving",
    "stakeholder management",
    "time management",
    "project management",
    "cross-functional",
    "fast learner",
    "english",
    "financial services",
    "data engineering",
    "data engineer",
    "software engineering",
    "computer science",
})


def _with_periods(frame: pd.DataFrame) -> pd.DataFrame:
    """Normalize period to midnight so week/month keys compare equal."""
    if frame.empty or "period" not in frame.columns:
        return frame.copy()
    out = frame.copy()
    periods = pd.to_datetime(out["period"])
    if getattr(periods.dt, "tz", None) is not None:
        periods = periods.dt.tz_convert("UTC").dt.tz_localize(None)
    out["period"] = periods.dt.normalize()
    return out


def order_roles(roles: list[str]) -> list[str]:
    focus = [role for role in FOCUS_ROLES if role in roles]
    rest = sorted(role for role in roles if role not in FOCUS_ROLES)
    return focus + rest


def canonical_skill(skill: str) -> str:
    name = " ".join(str(skill).strip().lower().split())
    return SKILL_ALIASES.get(name, name)


def aggregate_mentions(mentions: pd.DataFrame, hide_generic: bool) -> pd.DataFrame:
    """Collapse aliased names. Columns: role, period, skill, mentions."""
    if mentions.empty:
        return mentions.copy()
    out = mentions.copy()
    out["skill"] = out["skill"].map(canonical_skill)
    if hide_generic:
        out = out[~out["skill"].isin(GENERIC_SKILLS)]
    if out.empty:
        return out.iloc[0:0]
    out = (
        out.groupby(["role", "period", "skill"], as_index=False)["mentions"]
        .sum()
    )
    return out


def attach_share(mentions: pd.DataFrame, volume: pd.DataFrame) -> pd.DataFrame:
    """Add each period's posting count and the share of those postings."""
    if mentions.empty or volume.empty:
        return _empty(["role", "period", "skill", "mentions", "jobs", "share"])
    out = _with_periods(mentions).merge(_with_periods(volume), on=["role", "period"], how="left")
    jobs = out["jobs"].fillna(0)
    out["share"] = (out["mentions"] / jobs.replace(0, pd.NA) * 100).astype(float)
    return out


def role_totals(mentions: pd.DataFrame, volume: pd.DataFrame) -> pd.DataFrame:
    """One row per role and tool for the whole window.

    The denominator is every posting in the role, including periods where the
    tool was never mentioned.
    """
    columns = ["role", "skill", "mentions", "jobs", "share"]
    if mentions.empty or volume.empty:
        return _empty(columns)
    jobs = volume.groupby("role", as_index=False)["jobs"].sum()
    counts = mentions.groupby(["role", "skill"], as_index=False)["mentions"].sum()
    out = counts.merge(jobs, on="role", how="left")
    out["share"] = pd.to_numeric(
        out["mentions"] / out["jobs"].where(out["jobs"] > 0) * 100,
        errors="coerce",
    )
    return out.sort_values(["role", "share", "skill"], ascending=[True, False, True])


def top_skills(totals: pd.DataFrame, per_role: int) -> list[str]:
    """Union of each role's top tools, ordered by the highest share any role has."""
    if totals.empty or per_role <= 0:
        return []
    picked = (
        totals.sort_values(["role", "share"], ascending=[True, False])
        .groupby("role", sort=False)
        .head(per_role)
    )
    order = (
        picked.groupby("skill")["share"].max().sort_values(ascending=False).index.tolist()
    )
    return order


def mention_threshold(jobs: int) -> int:
    """Floor for 'this showed up often enough to call a trend.'"""
    if jobs <= 0:
        return 2
    return max(2, int(math.ceil(jobs * 0.03)))


def half_changes(share: pd.DataFrame, volume: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Compare the earlier half of the window's periods with the later half.

    The split is the same calendar cut for every role. Returns an empty frame
    when the window has fewer than two periods.
    """
    empty = _empty([
        "role", "skill", "earlier_share", "recent_share", "change_pp",
        "earlier_mentions", "recent_mentions", "earlier_jobs", "recent_jobs",
    ])
    if volume.empty:
        return empty, {}
    volume = _with_periods(volume)
    share = _with_periods(share)
    periods = sorted(volume["period"].unique())
    if len(periods) < 2:
        return empty, {"periods": periods}
    mid = len(periods) // 2
    earlier_periods = set(periods[:mid])
    recent_periods = set(periods[mid:])

    def _counts(role: str, period_set: set) -> pd.Series:
        part = share.loc[(share["role"] == role) & (share["period"].isin(period_set))]
        if part.empty:
            return pd.Series(dtype="int64")
        return part.groupby("skill")["mentions"].sum()

    def _jobs(role: str, period_set: set) -> int:
        return int(volume.loc[
            (volume["role"] == role) & (volume["period"].isin(period_set)), "jobs"
        ].sum())

    rows = []
    meta_roles = {}
    for role in order_roles(volume["role"].unique().tolist()):
        earlier_jobs = _jobs(role, earlier_periods)
        recent_jobs = _jobs(role, recent_periods)
        earlier = _counts(role, earlier_periods)
        recent = _counts(role, recent_periods)
        meta_roles[role] = {"earlier_jobs": earlier_jobs, "recent_jobs": recent_jobs}
        threshold = mention_threshold(earlier_jobs + recent_jobs)
        for skill in sorted(set(earlier.index) | set(recent.index)):
            earlier_mentions = int(earlier.get(skill, 0))
            recent_mentions = int(recent.get(skill, 0))
            if earlier_mentions + recent_mentions < threshold:
                continue
            earlier_share = (earlier_mentions / earlier_jobs * 100) if earlier_jobs else float("nan")
            recent_share = (recent_mentions / recent_jobs * 100) if recent_jobs else float("nan")
            rows.append({
                "role": role,
                "skill": skill,
                "earlier_share": earlier_share,
                "recent_share": recent_share,
                "change_pp": recent_share - earlier_share,
                "earlier_mentions": earlier_mentions,
                "recent_mentions": recent_mentions,
                "earlier_jobs": earlier_jobs,
                "recent_jobs": recent_jobs,
            })

    meta = {
        "earlier_periods": periods[:mid],
        "recent_periods": periods[mid:],
        "roles": meta_roles,
    }
    if not rows:
        return empty, meta
    return pd.DataFrame(rows), meta


def contrast(totals: pd.DataFrame, role_a: str, role_b: str, per_role: int = 12) -> pd.DataFrame:
    """Share in role A minus share in role B, for tools that lead either role."""
    columns = ["skill", "share_a", "share_b", "mentions_a", "mentions_b", "jobs_a", "jobs_b", "gap_pp"]
    if totals.empty:
        return _empty(columns)
    frames = []
    leaders = set()
    for role in (role_a, role_b):
        part = totals[totals["role"] == role]
        if part.empty:
            continue
        threshold = mention_threshold(int(part["jobs"].iloc[0]))
        qualified = part[part["mentions"] >= threshold]
        leaders.update(qualified.nlargest(per_role, "share")["skill"])
        frames.append(part)
    if not leaders or len(frames) == 0:
        return _empty(columns)
    both = pd.concat(frames)
    rows = []
    for skill in leaders:
        def _cell(role: str) -> tuple[float, int, int]:
            hit = both[(both["role"] == role) & (both["skill"] == skill)]
            if hit.empty:
                jobs = int(both.loc[both["role"] == role, "jobs"].iloc[0]) if (both["role"] == role).any() else 0
                return 0.0, 0, jobs
            return float(hit["share"].iloc[0]), int(hit["mentions"].iloc[0]), int(hit["jobs"].iloc[0])

        share_a, mentions_a, jobs_a = _cell(role_a)
        share_b, mentions_b, jobs_b = _cell(role_b)
        rows.append({
            "skill": skill,
            "share_a": share_a,
            "share_b": share_b,
            "mentions_a": mentions_a,
            "mentions_b": mentions_b,
            "jobs_a": jobs_a,
            "jobs_b": jobs_b,
            "gap_pp": share_a - share_b,
        })
    out = pd.DataFrame(rows)
    return out.sort_values("gap_pp", ascending=False)


def dense_series(
    share: pd.DataFrame,
    volume: pd.DataFrame,
    skills: list[str],
    min_jobs: int,
) -> pd.DataFrame:
    """Role × period × skill grid. Share is missing when the period is too thin."""
    columns = ["role", "period", "skill", "mentions", "jobs", "share"]
    if volume.empty or not skills:
        return _empty(columns)
    volume = _with_periods(volume)
    share = _with_periods(share)
    roles = order_roles(volume["role"].unique().tolist())
    periods = sorted(volume["period"].unique())
    grid = pd.MultiIndex.from_product([roles, periods, skills], names=["role", "period", "skill"]).to_frame(index=False)
    mentions = (
        share[["role", "period", "skill", "mentions"]]
        if not share.empty
        else _empty(["role", "period", "skill", "mentions"])
    )
    merged = grid.merge(volume, on=["role", "period"], how="left").merge(
        mentions, on=["role", "period", "skill"], how="left",
    )
    merged["jobs"] = merged["jobs"].fillna(0).astype(int)
    merged["mentions"] = merged["mentions"].fillna(0).astype(int)
    merged["share"] = float("nan")
    has_jobs = merged["jobs"] >= max(min_jobs, 1)
    merged.loc[has_jobs, "share"] = merged.loc[has_jobs, "mentions"] / merged.loc[has_jobs, "jobs"] * 100
    return merged


def mover_slice(changes: pd.DataFrame, k: int = 4) -> pd.DataFrame:
    """Up to k gainers and k losers, largest moves first within each direction."""
    if changes.empty or "change_pp" not in changes:
        return changes.iloc[0:0] if not changes.empty else changes
    usable = changes.dropna(subset=["change_pp"])
    usable = usable[usable["change_pp"] != 0]
    up = usable[usable["change_pp"] > 0].nlargest(k, "change_pp")
    down = usable[usable["change_pp"] < 0].nsmallest(k, "change_pp")
    return pd.concat([down, up]).sort_values("change_pp")
