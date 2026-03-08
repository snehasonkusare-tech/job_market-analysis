"""
ML Pipeline Runner — orchestrates all models in sequence
Run: python ml/run_pipeline.py
"""

import sys
import os
import pandas as pd
import json
from loguru import logger
from datetime import datetime

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ml.skill_extractor.extractor import SkillExtractor
from ml.salary_predictor.predictor import SalaryPredictor
from ml.demand_forecaster.forecaster import DemandForecaster
from ml.jmhi_calculator.calculator import JMHICalculator


def run_pipeline(data_path="data/sample/jobs.csv", trends_path="data/sample/skill_trends.csv"):
    logger.info("=" * 60)
    logger.info("🚀 Job Market Intelligence — ML Pipeline")
    logger.info("=" * 60)

    # ── Load Data ─────────────────────────────────────────────────
    if not os.path.exists(data_path):
        logger.warning(f"{data_path} not found — generating sample data first...")
        os.makedirs("data/sample", exist_ok=True)
        exec(open("data/sample/generate_sample_data.py").read())

    logger.info(f"Loading data from {data_path}...")
    df = pd.read_csv(data_path)

    # Parse skills column (stored as string in CSV)
    if "skills" in df.columns and df["skills"].dtype == object:
        df["skills"] = df["skills"].apply(
            lambda x: eval(x) if isinstance(x, str) and x.startswith("[") else []
        )

    logger.info(f"Loaded {len(df)} jobs")

    # ── Step 1: Skill Extraction ───────────────────────────────────
    logger.info("\n[1/4] Running Skill Extractor...")
    extractor = SkillExtractor()
    df = extractor.batch_extract(df, text_col="job_description")

    freq = extractor.skill_frequency(df)
    logger.info(f"Top 10 skills: {dict(list(freq.most_common(10)))}")

    premiums = extractor.skill_salary_premium(df)
    top_premiums = dict(list(premiums.items())[:5])
    logger.info(f"Top salary premiums: {top_premiums}")

    # ── Step 2: Salary Prediction ──────────────────────────────────
    logger.info("\n[2/4] Training Salary Predictor...")
    predictor = SalaryPredictor()
    metrics = predictor.train(df)
    logger.info(f"Salary model: MAE=${metrics['mae']:,.0f} | R²={metrics['r2']:.3f}")

    # Demo prediction
    sample_skills = ["Python", "SQL", "PyTorch", "AWS", "dbt"]
    prediction = predictor.predict(sample_skills, city="New York", experience=4)
    logger.info(f"Sample prediction (Python+SQL+PyTorch+AWS+dbt, NYC): {prediction['salary_range']}")

    gains = predictor.skill_value_analysis(sample_skills, city="New York", experience=4)
    logger.info("Skills that would increase salary most:")
    for g in gains[:3]:
        logger.info(f"  Add '{g['skill']}': +${g['salary_gain']:,}")

    predictor.save("ml/salary_predictor/model.pkl")

    # ── Step 3: Demand Forecasting ─────────────────────────────────
    logger.info("\n[3/4] Running Demand Forecaster...")
    if os.path.exists(trends_path):
        trends = pd.read_csv(trends_path)
    else:
        from data.sample.generate_sample_data import generate_skill_trends
        trends = generate_skill_trends(df)
        trends.to_csv(trends_path, index=False)

    forecaster = DemandForecaster(forecast_horizon=90)
    report = forecaster.skill_demand_report(trends)

    logger.info("Rising skills (next 90 days):")
    for s in report["rising_skills"][:5]:
        logger.info(f"  {s['skill']}: +{s['mom_growth_pct']}% MoM")

    # ── Step 4: JMHI ───────────────────────────────────────────────
    logger.info("\n[4/4] Calculating Job Market Health Index...")
    calculator = JMHICalculator()
    jmhi_result = calculator.calculate(df)
    logger.info(f"JMHI Score: {jmhi_result['jmhi_score']}/100 — {jmhi_result['interpretation']}")

    history = calculator.simulate_history(df, months=12)
    history.to_csv("data/sample/jmhi_history.csv", index=False)

    # ── Save Results ───────────────────────────────────────────────
    os.makedirs("data/sample", exist_ok=True)

    df.to_csv("data/sample/jobs_enriched.csv", index=False)

    results = {
        "pipeline_run_at": datetime.now().isoformat(),
        "total_jobs": len(df),
        "salary_model": metrics,
        "sample_prediction": prediction,
        "top_skill_premiums": top_premiums,
        "trending_skills": report["rising_skills"][:10],
        "jmhi": jmhi_result,
    }
    with open("data/sample/pipeline_results.json", "w") as f:
        json.dump(results, f, indent=2)

    logger.info("\n" + "=" * 60)
    logger.info("✅ Pipeline complete!")
    logger.info("   → data/sample/jobs_enriched.csv")
    logger.info("   → data/sample/pipeline_results.json")
    logger.info("   → ml/salary_predictor/model.pkl")
    logger.info("\nLaunch dashboard: streamlit run dashboard/app.py")
    logger.info("=" * 60)

    return results


if __name__ == "__main__":
    results = run_pipeline()
