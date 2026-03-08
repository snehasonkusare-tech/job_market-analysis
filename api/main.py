"""
FastAPI Backend — REST API for Job Market Intelligence
Run: uvicorn api.main:app --reload
"""

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
import pandas as pd
import sys
import os
from datetime import datetime

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

app = FastAPI(
    title="Job Market Intelligence API",
    description="Real-time job market analytics for data science roles",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Startup: load data ────────────────────────────────────────────────────────
@app.on_event("startup")
async def startup():
    global df, trends
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_path = os.path.join(base, "data/sample/jobs_enriched.csv")
    fallback = os.path.join(base, "data/sample/jobs.csv")
    path = data_path if os.path.exists(data_path) else fallback

    if os.path.exists(path):
        df = pd.read_csv(path)
        for col in ["skills", "extracted_skills"]:
            if col in df.columns:
                df[col] = df[col].apply(
                    lambda x: eval(x) if isinstance(x, str) and x.startswith("[") else []
                )
    else:
        df = pd.DataFrame()

    trends_path = os.path.join(base, "data/sample/skill_trends.csv")
    trends = pd.read_csv(trends_path) if os.path.exists(trends_path) else pd.DataFrame()


df = pd.DataFrame()
trends = pd.DataFrame()


# ── Pydantic Models ───────────────────────────────────────────────────────────

class SalaryRequest(BaseModel):
    skills: List[str]
    city: str = "Remote"
    experience: int = 3
    seniority: str = "mid"
    remote_type: str = "remote"


class SalaryResponse(BaseModel):
    predicted_salary: int
    lower_bound: int
    upper_bound: int
    salary_range: str
    skill_premiums: dict


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/")
def root():
    return {
        "name": "Job Market Intelligence API",
        "version": "1.0.0",
        "endpoints": ["/jobs", "/skills/trending", "/salary/predict", "/market/health", "/cities"],
    }


@app.get("/jobs")
def get_jobs(
    role: Optional[str] = None,
    city: Optional[str] = None,
    remote: Optional[str] = None,
    min_salary: Optional[int] = None,
    limit: int = Query(default=20, le=100),
):
    """Get filtered job listings."""
    result = df.copy()
    if role:
        result = result[result["title_normalized"].str.contains(role, case=False, na=False)]
    if city:
        result = result[result["city"].str.contains(city, case=False, na=False)]
    if remote:
        result = result[result["remote_type"] == remote]
    if min_salary:
        result = result[result["salary_mid"] >= min_salary]

    cols = ["job_id", "title_normalized", "company", "city", "remote_type",
            "salary_min", "salary_max", "posted_date", "source"]
    available = [c for c in cols if c in result.columns]
    return result[available].head(limit).to_dict("records")


@app.get("/skills/trending")
def get_trending_skills(limit: int = 20):
    """Get trending skills with demand and salary data."""
    if df.empty:
        raise HTTPException(status_code=503, detail="Data not loaded")

    skill_col = "extracted_skills" if "extracted_skills" in df.columns else "skills"
    from collections import Counter
    all_skills = []
    for s in df[skill_col]:
        if isinstance(s, list):
            all_skills.extend(s)

    freq = Counter(all_skills).most_common(limit)
    baseline = df["salary_mid"].median() if "salary_mid" in df.columns else 130000

    result = []
    for skill, count in freq:
        mask = df[skill_col].apply(lambda s: skill in s if isinstance(s, list) else False)
        avg_sal = df[mask]["salary_mid"].median() if mask.sum() > 0 else baseline
        result.append({
            "skill": skill,
            "job_count": count,
            "avg_salary": int(avg_sal) if not pd.isna(avg_sal) else int(baseline),
            "salary_premium": int(avg_sal - baseline) if not pd.isna(avg_sal) else 0,
        })

    return {"skills": result, "total_jobs": len(df), "generated_at": datetime.now().isoformat()}


@app.post("/salary/predict", response_model=SalaryResponse)
def predict_salary(request: SalaryRequest):
    """Predict salary for a given skill profile."""
    try:
        from ml.salary_predictor.predictor import SalaryPredictor
        predictor = SalaryPredictor()
        model_path = "ml/salary_predictor/model.pkl"
        if os.path.exists(model_path):
            predictor.load(model_path)
        else:
            if not df.empty:
                predictor.train(df)
            else:
                return {
                    "predicted_salary": 130000,
                    "lower_bound": 114000,
                    "upper_bound": 146000,
                    "salary_range": "$114,000 – $146,000",
                    "skill_premiums": {},
                }

        result = predictor.predict(
            request.skills, request.city,
            request.experience, request.seniority, request.remote_type
        )
        gains = predictor.skill_value_analysis(request.skills, request.city, request.experience)
        result["skill_premiums"] = {g["skill"]: g["salary_gain"] for g in gains[:5]}
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/market/health")
def get_market_health():
    """Get current Job Market Health Index."""
    if df.empty:
        raise HTTPException(status_code=503, detail="Data not loaded")

    from ml.jmhi_calculator.calculator import JMHICalculator
    calculator = JMHICalculator()
    result = calculator.calculate(df)
    return result


@app.get("/cities")
def get_city_stats():
    """Get job statistics by city."""
    if df.empty or "city" not in df.columns:
        return {"cities": []}

    stats = df.groupby("city").agg(
        job_count=("job_id", "count"),
        median_salary=("salary_mid", "median"),
    ).reset_index().sort_values("job_count", ascending=False)

    return {"cities": stats.head(15).to_dict("records")}


@app.get("/health")
def health_check():
    return {"status": "ok", "jobs_loaded": len(df), "timestamp": datetime.now().isoformat()}
