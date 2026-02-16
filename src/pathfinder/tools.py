import json
from pathlib import Path

import httpx


def load_salary_data(path: str = "data-sources/salary_data.json") -> list[dict[str, object]]:
    p = Path(path)
    if not p.exists():
        return []
    return json.loads(p.read_text())


def salary_lookup(role: str, location: str = "Canada") -> dict[str, object]:
    records = load_salary_data()
    role_l = role.lower()
    location_l = location.lower()
    matches = []
    for row in records:
        row_role = str(row.get("role", "")).lower()
        row_location = str(row.get("location", "")).lower()
        if role_l in row_role and (location_l in row_location or not location):
            matches.append(row)
    if not matches:
        return {
            "found": False,
            "message": f"No salary record found for {role} in {location}.",
            "sources": ["local salary dataset"],
        }
    row = matches[0]
    return {
        "found": True,
        "role": row["role"],
        "location": row["location"],
        "median_salary_cad": row["median_salary_cad"],
        "p25_salary_cad": row["p25_salary_cad"],
        "p75_salary_cad": row["p75_salary_cad"],
        "outlook": row.get("outlook", ""),
        "sources": [row.get("source", "local salary dataset")],
    }


def search_jobs(role: str, location: str = "Ontario", limit: int = 3) -> dict[str, object]:
    local_path = Path("data-sources/sample_jobs.json")
    jobs = json.loads(local_path.read_text()) if local_path.exists() else []
    role_l = role.lower()
    location_l = location.lower()
    filtered = []
    for job in jobs:
        title = str(job.get("title", "")).lower()
        loc = str(job.get("location", "")).lower()
        if role_l in title and (location_l in loc or not location):
            filtered.append(job)
    return {
        "count": len(filtered[:limit]),
        "jobs": filtered[:limit],
        "source": "sample jobs dataset",
        "sources": ["sample jobs dataset"],
    }


def fetch_live_jobs_adzuna(
    role: str, location: str = "Canada", app_id: str | None = None, app_key: str | None = None
) -> dict[str, object]:
    if not app_id or not app_key:
        return {"ok": False, "message": "Adzuna credentials not configured.", "jobs": []}
    url = "https://api.adzuna.com/v1/api/jobs/ca/search/1"
    params = {
        "app_id": app_id,
        "app_key": app_key,
        "results_per_page": 3,
        "what": role,
        "where": location,
    }
    response = httpx.get(url, params=params, timeout=10.0)
    response.raise_for_status()
    payload = response.json()
    jobs = []
    for item in payload.get("results", []):
        jobs.append(
            {
                "title": item.get("title"),
                "company": (item.get("company") or {}).get("display_name"),
                "location": (item.get("location") or {}).get("display_name"),
                "url": item.get("redirect_url"),
            }
        )
    return {"ok": True, "jobs": jobs, "source": "Adzuna API", "sources": ["Adzuna API"]}
