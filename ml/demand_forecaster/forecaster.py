"""
Demand Forecaster — Prophet-based skill demand forecasting
Predicts which skills will be trending 90 days ahead
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from loguru import logger

try:
    from prophet import Prophet
    PROPHET_AVAILABLE = True
except ImportError:
    PROPHET_AVAILABLE = False
    logger.warning("Prophet not installed. Using fallback forecaster.")


class DemandForecaster:
    """
    Forecasts job demand for each skill 90 days ahead.
    Uses Facebook Prophet with custom seasonality.
    """

    def __init__(self, forecast_horizon=90):
        self.forecast_horizon = forecast_horizon
        self.models = {}
        self.forecasts = {}

    def prepare_timeseries(self, trends_df, skill):
        """Prepare Prophet-format dataframe for a single skill."""
        skill_data = trends_df[trends_df["skill"] == skill].copy()
        skill_data["ds"] = pd.to_datetime(skill_data["month"] + "-01")
        skill_data = skill_data.sort_values("ds")
        skill_data = skill_data.rename(columns={"job_count": "y"})
        return skill_data[["ds", "y"]].dropna()

    def forecast_skill(self, df_skill, skill_name):
        """Forecast demand for a single skill."""
        if len(df_skill) < 6:
            return None

        if PROPHET_AVAILABLE:
            model = Prophet(
                yearly_seasonality=True,
                weekly_seasonality=False,
                daily_seasonality=False,
                changepoint_prior_scale=0.1,
                seasonality_prior_scale=10,
                interval_width=0.80,
            )
            model.fit(df_skill, iter=300)

            future = model.make_future_dataframe(
                periods=self.forecast_horizon, freq="D"
            )
            forecast = model.predict(future)

            future_only = forecast[forecast["ds"] > df_skill["ds"].max()].copy()
            future_monthly = (
                future_only.set_index("ds")
                .resample("M")["yhat", "yhat_lower", "yhat_upper"]
                .mean()
                .reset_index()
            )
            future_monthly["skill"] = skill_name
            return future_monthly

        else:
            # Fallback: simple linear trend extrapolation
            return self._fallback_forecast(df_skill, skill_name)

    def _fallback_forecast(self, df_skill, skill_name):
        """Simple trend-based fallback forecast."""
        if len(df_skill) < 3:
            return None

        y = df_skill["y"].values
        x = np.arange(len(y))

        # Fit linear trend
        coeffs = np.polyfit(x, y, 1)
        slope, intercept = coeffs

        future_dates = [
            df_skill["ds"].max() + timedelta(days=30 * i) for i in range(1, 4)
        ]
        future_x = np.arange(len(y), len(y) + 3)
        future_y = slope * future_x + intercept

        result = pd.DataFrame({
            "ds": future_dates,
            "yhat": future_y,
            "yhat_lower": future_y * 0.85,
            "yhat_upper": future_y * 1.15,
            "skill": skill_name,
        })
        return result

    def forecast_all_skills(self, trends_df, top_n=50):
        """Forecast demand for top N skills."""
        top_skills = (
            trends_df.groupby("skill")["job_count"]
            .sum()
            .nlargest(top_n)
            .index.tolist()
        )

        all_forecasts = []
        logger.info(f"Forecasting demand for {len(top_skills)} skills...")

        for i, skill in enumerate(top_skills):
            df_skill = self.prepare_timeseries(trends_df, skill)
            if len(df_skill) >= 4:
                forecast = self.forecast_skill(df_skill, skill)
                if forecast is not None:
                    all_forecasts.append(forecast)
                    self.forecasts[skill] = forecast

            if (i + 1) % 10 == 0:
                logger.info(f"  Forecasted {i + 1}/{len(top_skills)} skills")

        if all_forecasts:
            combined = pd.concat(all_forecasts, ignore_index=True)
            logger.info(f"Forecasting complete for {len(all_forecasts)} skills")
            return combined
        return pd.DataFrame()

    def get_trending_skills(self, trends_df, top_n=20):
        """
        Identify skills with fastest growing demand.
        Returns skills ranked by month-over-month growth rate.
        """
        latest_month = trends_df["month"].max()
        prev_month = (pd.to_datetime(latest_month + "-01") - timedelta(days=30)).strftime("%Y-%m")

        latest = trends_df[trends_df["month"] == latest_month].set_index("skill")["job_count"]
        prev = trends_df[trends_df["month"] == prev_month].set_index("skill")["job_count"]

        common = latest.index.intersection(prev.index)
        growth = ((latest[common] - prev[common]) / prev[common].replace(0, 1) * 100).round(1)
        growth.name = "mom_growth_pct"

        result = pd.DataFrame({
            "skill": growth.index,
            "mom_growth_pct": growth.values,
            "current_demand": latest[common].values,
        }).sort_values("mom_growth_pct", ascending=False)

        return result.head(top_n)

    def get_declining_skills(self, trends_df, top_n=10):
        """Identify skills with declining demand — early warning."""
        trending = self.get_trending_skills(trends_df, top_n=999)
        declining = trending[trending["mom_growth_pct"] < -3].tail(top_n)
        return declining.sort_values("mom_growth_pct")

    def skill_demand_report(self, trends_df):
        """Generate a full skill demand intelligence report."""
        rising = self.get_trending_skills(trends_df, top_n=10)
        declining = self.get_declining_skills(trends_df, top_n=10)

        # Skills with consistent multi-month growth
        monthly_growth = (
            trends_df.groupby("skill")["monthly_growth_rate"]
            .mean()
            .sort_values(ascending=False)
        )

        report = {
            "generated_at": datetime.now().isoformat(),
            "rising_skills": rising.to_dict("records"),
            "declining_skills": declining.to_dict("records"),
            "consistently_growing": monthly_growth.head(10).to_dict(),
            "consistently_declining": monthly_growth.tail(10).to_dict(),
            "forecast_horizon_days": self.forecast_horizon,
        }
        return report


if __name__ == "__main__":
    import sys
    sys.path.append(".")
    from data.sample.generate_sample_data import generate_jobs, generate_skill_trends

    print("Generating data...")
    jobs = generate_jobs(500)
    trends = generate_skill_trends(jobs, months=12)

    print("Running demand forecaster...")
    forecaster = DemandForecaster(forecast_horizon=90)
    report = forecaster.skill_demand_report(trends)

    print("\n🔥 Rising Skills (MoM growth):")
    for s in report["rising_skills"][:5]:
        print(f"  {s['skill']}: +{s['mom_growth_pct']}%")

    print("\n📉 Declining Skills:")
    for s in report["declining_skills"][:5]:
        print(f"  {s['skill']}: {s['mom_growth_pct']}%")
