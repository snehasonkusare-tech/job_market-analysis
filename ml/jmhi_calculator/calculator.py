"""
Job Market Health Index (JMHI) — Your signature metric
Composite score that measures the overall health of the data science job market
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from loguru import logger


class JMHICalculator:
    """
    Calculates the Job Market Health Index — a composite score (0–100)
    measuring the overall health of the data science job market.

    Components:
    1. Job Velocity (25%)       — rate of new job postings
    2. Salary Growth (25%)      — month-over-month salary trend
    3. Time to Fill Proxy (20%) — how long jobs stay open (longer = harder to fill)
    4. Skill Diversity (15%)    — breadth of skills being demanded
    5. Remote Ratio (15%)       — remote-friendliness as health signal
    """

    WEIGHTS = {
        "job_velocity": 0.25,
        "salary_growth": 0.25,
        "time_to_fill": 0.20,
        "skill_diversity": 0.15,
        "remote_ratio": 0.15,
    }

    def __init__(self):
        self.history = []

    def calculate(self, df, reference_df=None):
        """
        Calculate JMHI for a given snapshot of jobs.
        df: current jobs DataFrame
        reference_df: previous period jobs (for growth calcs)
        """
        components = {}

        # 1. Job Velocity — normalized job count vs reference
        if reference_df is not None and len(reference_df) > 0:
            velocity = len(df) / len(reference_df)
            components["job_velocity"] = min(velocity * 50, 100)
        else:
            components["job_velocity"] = 50.0  # Neutral baseline

        # 2. Salary Growth
        if reference_df is not None:
            curr_salary = df["salary_mid"].median() if "salary_mid" in df.columns else 0
            prev_salary = reference_df["salary_mid"].median() if "salary_mid" in reference_df.columns else 0
            if prev_salary > 0:
                growth = (curr_salary - prev_salary) / prev_salary
                # Map -10% to +10% growth → 0 to 100 score
                components["salary_growth"] = min(max((growth + 0.10) / 0.20 * 100, 0), 100)
            else:
                components["salary_growth"] = 50.0
        else:
            components["salary_growth"] = 50.0

        # 3. Time to Fill Proxy (inversely scored — shorter is healthier)
        if "posted_date" in df.columns:
            df = df.copy()
            df["posted_date"] = pd.to_datetime(df["posted_date"])
            today = pd.Timestamp.now()
            df["days_open"] = (today - df["posted_date"]).dt.days
            avg_days_open = df["days_open"].median()
            # 15 days = very healthy (score 90), 45+ days = unhealthy (score 20)
            ttf_score = max(min((45 - avg_days_open) / 30 * 70 + 20, 100), 0)
            components["time_to_fill"] = ttf_score
        else:
            components["time_to_fill"] = 50.0

        # 4. Skill Diversity — Shannon entropy of skill demand
        if "extracted_skills" in df.columns or "skills" in df.columns:
            skill_col = "extracted_skills" if "extracted_skills" in df.columns else "skills"
            all_skills = []
            for s in df[skill_col]:
                if isinstance(s, list):
                    all_skills.extend(s)
            if all_skills:
                from collections import Counter
                counts = Counter(all_skills)
                total = sum(counts.values())
                probs = [c / total for c in counts.values()]
                entropy = -sum(p * np.log2(p) for p in probs if p > 0)
                # Normalize: entropy of 5 = 50, entropy of 8 = 90
                diversity_score = min(entropy / 8 * 90, 100)
                components["skill_diversity"] = diversity_score
            else:
                components["skill_diversity"] = 50.0
        else:
            components["skill_diversity"] = 50.0

        # 5. Remote Ratio
        if "remote_type" in df.columns:
            remote_count = (df["remote_type"].isin(["remote", "hybrid"])).sum()
            remote_ratio = remote_count / len(df)
            # 50%+ remote = very healthy (100), 10% remote = low score (20)
            components["remote_ratio"] = min(remote_ratio / 0.5 * 80 + 20, 100)
        else:
            components["remote_ratio"] = 50.0

        # Composite JMHI
        jmhi = sum(
            components[k] * self.WEIGHTS[k]
            for k in self.WEIGHTS
        )

        result = {
            "jmhi_score": round(jmhi, 1),
            "components": {k: round(v, 1) for k, v in components.items()},
            "interpretation": self._interpret(jmhi),
            "total_jobs": len(df),
            "calculated_at": datetime.now().isoformat(),
        }

        self.history.append(result)
        return result

    def _interpret(self, score):
        if score >= 80:
            return "🔥 Excellent — Strong hiring market"
        elif score >= 65:
            return "✅ Healthy — Good opportunities available"
        elif score >= 50:
            return "⚠️ Moderate — Selective hiring"
        elif score >= 35:
            return "📉 Weak — Competitive market"
        else:
            return "🚨 Poor — Hiring freeze conditions"

    def simulate_history(self, df, months=12):
        """
        Simulate JMHI history for demo/dashboard purposes.
        Creates realistic looking historical trend.
        """
        today = datetime.now()
        history = []
        base_score = 62.0

        for m in range(months, 0, -1):
            date = today - timedelta(days=30 * m)
            noise = np.random.normal(0, 2.5)
            trend = m * 0.3  # gradual improvement over time
            score = min(max(base_score + trend + noise, 20), 95)

            history.append({
                "date": date.strftime("%Y-%m-%d"),
                "jmhi_score": round(score, 1),
                "job_count": int(len(df) * (0.8 + 0.2 * m / months)),
                "interpretation": self._interpret(score),
            })

        return pd.DataFrame(history)

    def component_breakdown(self, result):
        """Return formatted component breakdown for display."""
        breakdown = []
        component_labels = {
            "job_velocity": ("📊 Job Velocity", "Rate of new postings"),
            "salary_growth": ("💰 Salary Growth", "MoM salary trend"),
            "time_to_fill": ("⏱️ Fill Speed", "How fast roles are filled"),
            "skill_diversity": ("🎯 Skill Diversity", "Breadth of demand"),
            "remote_ratio": ("🌐 Remote Ratio", "Remote-friendliness"),
        }
        for key, (label, desc) in component_labels.items():
            score = result["components"].get(key, 50)
            weight = self.WEIGHTS[key]
            breakdown.append({
                "component": label,
                "description": desc,
                "score": score,
                "weight": f"{int(weight * 100)}%",
                "contribution": round(score * weight, 1),
            })
        return breakdown


if __name__ == "__main__":
    import sys
    sys.path.append(".")
    from data.sample.generate_sample_data import generate_jobs

    df = generate_jobs(500)
    calculator = JMHICalculator()

    # Current snapshot
    result = calculator.calculate(df)
    print(f"\n📊 Job Market Health Index: {result['jmhi_score']}/100")
    print(f"   {result['interpretation']}")
    print(f"\nComponent Breakdown:")
    for comp in calculator.component_breakdown(result):
        bar = "█" * int(comp["score"] / 10)
        print(f"  {comp['component']}: {comp['score']:.0f}/100 {bar}")

    # Historical trend
    history = calculator.simulate_history(df, months=12)
    print(f"\nHistorical JMHI trend (last 12 months):")
    print(history[["date", "jmhi_score"]].to_string(index=False))
