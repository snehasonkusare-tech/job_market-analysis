"""
Salary Predictor — XGBoost model with SHAP explanations
Predicts salary range given skills, location, experience, seniority
"""

import pandas as pd
import numpy as np
import pickle
import os
from loguru import logger

try:
    import xgboost as xgb
    import shap
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import LabelEncoder
    from sklearn.metrics import mean_absolute_error, r2_score
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    logger.warning("XGBoost/SHAP not installed. Using fallback model.")

# All known skills for feature encoding
ALL_SKILLS = [
    "Python", "R", "SQL", "Scala", "Java", "Go", "Rust",
    "Spark", "Kafka", "Airflow", "dbt", "Flink", "Hadoop",
    "PyTorch", "TensorFlow", "scikit-learn", "Keras", "JAX",
    "XGBoost", "LightGBM", "AWS", "GCP", "Azure", "Databricks",
    "Snowflake", "MLflow", "Kubeflow", "Docker", "Kubernetes",
    "Transformers", "BERT", "LangChain", "GPT", "spaCy",
    "Tableau", "Power BI", "Looker", "Streamlit",
    "Statistics", "A/B Testing", "Bayesian Methods", "Causal Inference",
    "CI/CD", "Git", "Elasticsearch", "MongoDB",
]

CITY_COL_MAP = {
    "San Francisco": 1.0, "New York": 0.95, "Seattle": 0.88,
    "Austin": 0.75, "Boston": 0.82, "Chicago": 0.72,
    "Los Angeles": 0.85, "Denver": 0.70, "Atlanta": 0.68,
    "Remote": 0.90, "Other": 0.72,
}

SENIORITY_MAP = {"entry": 0, "mid": 1, "senior": 2, "lead": 3, "staff": 3}
REMOTE_MAP = {"onsite": 0, "hybrid": 1, "remote": 2, "unknown": 1}


class SalaryPredictor:
    """
    Predicts salary for a given skill/experience profile.
    Outputs point estimate + confidence interval + SHAP explanations.
    """

    def __init__(self, model_path=None):
        self.model = None
        self.feature_names = None
        self.label_encoders = {}
        self.is_trained = False
        if model_path and os.path.exists(model_path):
            self.load(model_path)

    def _build_features(self, df):
        """Engineer features from job dataframe."""
        features = pd.DataFrame()

        # Skill binary flags
        for skill in ALL_SKILLS:
            col = f"skill_{skill.lower().replace(' ', '_').replace('/', '_').replace('-', '_')}"
            if "extracted_skills" in df.columns:
                features[col] = df["extracted_skills"].apply(
                    lambda s: 1 if isinstance(s, list) and skill in s else 0
                )
            elif "skills" in df.columns:
                features[col] = df["skills"].apply(
                    lambda s: 1 if isinstance(s, list) and skill in s else 0
                )
            else:
                features[col] = 0

        # Skill count (breadth signal)
        skill_cols = [c for c in features.columns if c.startswith("skill_")]
        features["skill_count"] = features[skill_cols].sum(axis=1)

        # Experience
        features["experience"] = df.get("experience_required", pd.Series([3] * len(df))).fillna(3)

        # Seniority
        features["seniority_encoded"] = df.get(
            "seniority", pd.Series(["mid"] * len(df))
        ).apply(lambda s: SENIORITY_MAP.get(str(s).lower(), 1))

        # Remote type
        features["remote_encoded"] = df.get(
            "remote_type", pd.Series(["onsite"] * len(df))
        ).apply(lambda s: REMOTE_MAP.get(str(s).lower(), 0))

        # City multiplier
        features["city_multiplier"] = df.get(
            "city", pd.Series(["Other"] * len(df))
        ).apply(lambda c: CITY_COL_MAP.get(c, 0.72))

        # Domain encoding
        domain_dummies = pd.get_dummies(
            df.get("domain", pd.Series(["tech"] * len(df))),
            prefix="domain"
        )
        features = pd.concat([features, domain_dummies], axis=1)

        return features

    def train(self, df, target_col="salary_mid"):
        """Train the salary prediction model."""
        logger.info("Training salary predictor...")

        # Filter valid salaries
        df_valid = df[
            df[target_col].notna() & (df[target_col] > 50000) & (df[target_col] < 500000)
        ].copy()
        logger.info(f"Training on {len(df_valid)} jobs with valid salaries")

        X = self._build_features(df_valid)
        y = df_valid[target_col]
        self.feature_names = X.columns.tolist()

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        if XGBOOST_AVAILABLE:
            self.model = xgb.XGBRegressor(
                n_estimators=300,
                max_depth=6,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                n_jobs=-1,
            )
            self.model.fit(
                X_train, y_train,
                eval_set=[(X_test, y_test)],
                verbose=False,
            )
        else:
            # Fallback: linear model
            from sklearn.ensemble import GradientBoostingRegressor
            self.model = GradientBoostingRegressor(n_estimators=100, random_state=42)
            self.model.fit(X_train, y_train)

        # Evaluate
        y_pred = self.model.predict(X_test)
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        logger.info(f"Model performance — MAE: ${mae:,.0f} | R²: {r2:.3f}")

        self.is_trained = True
        return {"mae": mae, "r2": r2, "n_train": len(X_train), "n_test": len(X_test)}

    def predict(self, skills, city="Remote", experience=3, seniority="mid",
                remote_type="remote", domain="tech"):
        """Predict salary for a given profile."""
        if not self.is_trained:
            return self._fallback_predict(skills, city, experience, seniority)

        row = pd.DataFrame([{
            "extracted_skills": skills,
            "city": city,
            "experience_required": experience,
            "seniority": seniority,
            "remote_type": remote_type,
            "domain": domain,
        }])

        X = self._build_features(row)

        # Align columns
        for col in self.feature_names:
            if col not in X.columns:
                X[col] = 0
        X = X[self.feature_names]

        pred = self.model.predict(X)[0]

        # Confidence interval (±10% as approximation)
        lower = int(pred * 0.88 / 1000) * 1000
        upper = int(pred * 1.12 / 1000) * 1000
        point = int(pred / 1000) * 1000

        return {
            "predicted_salary": point,
            "lower_bound": lower,
            "upper_bound": upper,
            "salary_range": f"${lower:,} – ${upper:,}",
        }

    def explain(self, skills, city="Remote", experience=3, seniority="mid",
                remote_type="remote", domain="tech", top_n=10):
        """Return SHAP explanations for a salary prediction."""
        if not self.is_trained or not XGBOOST_AVAILABLE:
            return []

        row = pd.DataFrame([{
            "extracted_skills": skills,
            "city": city,
            "experience_required": experience,
            "seniority": seniority,
            "remote_type": remote_type,
            "domain": domain,
        }])
        X = self._build_features(row)
        for col in self.feature_names:
            if col not in X.columns:
                X[col] = 0
        X = X[self.feature_names]

        explainer = shap.TreeExplainer(self.model)
        shap_values = explainer.shap_values(X)

        feature_impacts = list(zip(self.feature_names, shap_values[0]))
        feature_impacts.sort(key=lambda x: abs(x[1]), reverse=True)

        return [
            {"feature": f.replace("skill_", "").replace("_", " ").title(),
             "impact": int(v),
             "direction": "+" if v > 0 else "-"}
            for f, v in feature_impacts[:top_n]
        ]

    def skill_value_analysis(self, base_skills, city="New York", experience=5):
        """
        For each skill NOT in the user's profile,
        calculate how much adding it would increase salary.
        Returns ranked list: 'add X to earn $Y more'
        """
        base = self.predict(base_skills, city, experience)["predicted_salary"]
        gains = []

        for skill in ALL_SKILLS:
            if skill not in base_skills:
                new_skills = base_skills + [skill]
                new_pred = self.predict(new_skills, city, experience)["predicted_salary"]
                gain = new_pred - base
                if gain > 0:
                    gains.append({
                        "skill": skill,
                        "salary_gain": gain,
                        "new_salary": new_pred,
                        "pct_increase": round(gain / base * 100, 1),
                    })

        return sorted(gains, key=lambda x: x["salary_gain"], reverse=True)[:10]

    def _fallback_predict(self, skills, city, experience, seniority):
        """Simple rule-based fallback when model not trained."""
        base = 120000
        premiums = {
            "Spark": 15000, "dbt": 18000, "LangChain": 20000,
            "Causal Inference": 22000, "Kubernetes": 14000,
            "JAX": 18000, "Bayesian Methods": 17000,
        }
        premium = sum(premiums.get(s, 2000) for s in skills)
        city_mult = CITY_COL_MAP.get(city, 0.72)
        exp_bonus = experience * 5000
        seniority_bonus = {"entry": 0, "mid": 15000, "senior": 35000, "lead": 55000}.get(seniority, 0)
        pred = int((base + premium + exp_bonus + seniority_bonus) * city_mult)
        return {
            "predicted_salary": pred,
            "lower_bound": int(pred * 0.88),
            "upper_bound": int(pred * 1.12),
            "salary_range": f"${int(pred * 0.88):,} – ${int(pred * 1.12):,}",
        }

    def save(self, path="ml/salary_predictor/model.pkl"):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({"model": self.model, "feature_names": self.feature_names}, f)
        logger.info(f"Model saved to {path}")

    def load(self, path):
        with open(path, "rb") as f:
            data = pickle.load(f)
        self.model = data["model"]
        self.feature_names = data["feature_names"]
        self.is_trained = True
        logger.info(f"Model loaded from {path}")


if __name__ == "__main__":
    from data.sample.generate_sample_data import generate_jobs
    from ml.skill_extractor.extractor import SkillExtractor

    print("Generating data...")
    df = generate_jobs(1000)

    print("Training salary predictor...")
    predictor = SalaryPredictor()
    metrics = predictor.train(df)
    print(f"MAE: ${metrics['mae']:,.0f} | R²: {metrics['r2']:.3f}")

    # Test prediction
    my_skills = ["Python", "SQL", "PyTorch", "AWS", "dbt"]
    result = predictor.predict(my_skills, city="New York", experience=4, seniority="mid")
    print(f"\nYour profile salary: {result['salary_range']}")

    # Skill value analysis
    print("\nTop skills to learn for salary increase:")
    gains = predictor.skill_value_analysis(my_skills, city="New York", experience=4)
    for g in gains[:5]:
        print(f"  Add '{g['skill']}': +${g['salary_gain']:,} ({g['pct_increase']}% increase)")
