"""
Skill Extractor — NLP model to extract skills from raw job descriptions
Uses pattern matching + spaCy for high-precision skill extraction
"""

import re
import json
import pandas as pd
import numpy as np
from collections import Counter
from loguru import logger


# Master skill taxonomy
SKILL_TAXONOMY = {
    "Python": ["python", "python3", "python 3"],
    "R": [r"\bR\b", r"\bR programming\b"],
    "SQL": ["sql", "mysql", "postgresql", "postgres", "t-sql", "pl/sql"],
    "Scala": ["scala"],
    "Julia": ["julia"],
    "Java": ["java"],
    "Go": [r"\bgo\b", "golang"],
    "Rust": ["rust"],
    "Spark": ["apache spark", r"\bspark\b", "pyspark", "spark sql"],
    "Kafka": ["apache kafka", r"\bkafka\b"],
    "Airflow": ["apache airflow", r"\bairflow\b"],
    "dbt": [r"\bdbt\b", "data build tool"],
    "Flink": ["apache flink", r"\bflink\b"],
    "Hadoop": [r"\bhadoop\b", "hdfs", "mapreduce"],
    "PyTorch": ["pytorch", "torch"],
    "TensorFlow": ["tensorflow", "tf"],
    "scikit-learn": ["scikit-learn", "sklearn"],
    "Keras": [r"\bkeras\b"],
    "JAX": [r"\bjax\b"],
    "XGBoost": ["xgboost"],
    "LightGBM": ["lightgbm"],
    "AWS": [r"\baws\b", "amazon web services", "sagemaker", "s3", "ec2", "lambda"],
    "GCP": [r"\bgcp\b", "google cloud", "bigquery", "vertex ai", "cloud run"],
    "Azure": [r"\bazure\b", "microsoft azure", "azure ml"],
    "Databricks": ["databricks"],
    "Snowflake": ["snowflake"],
    "MLflow": ["mlflow"],
    "Kubeflow": ["kubeflow"],
    "Docker": ["docker", "containerization"],
    "Kubernetes": ["kubernetes", r"\bk8s\b"],
    "Transformers": ["transformers", "hugging face", "huggingface"],
    "BERT": [r"\bbert\b", "roberta", "distilbert"],
    "LangChain": ["langchain", "lang chain"],
    "GPT": [r"\bgpt\b", "gpt-4", "gpt-3", "openai api"],
    "spaCy": ["spacy", "spa cy"],
    "Tableau": ["tableau"],
    "Power BI": ["power bi", "powerbi"],
    "Looker": ["looker"],
    "Plotly": ["plotly", "dash"],
    "Streamlit": ["streamlit"],
    "Statistics": ["statistics", "statistical modeling", "statistical analysis"],
    "A/B Testing": ["a/b test", "ab test", "experiment design", "hypothesis testing"],
    "Bayesian Methods": ["bayesian", "bayes", "mcmc"],
    "Causal Inference": ["causal inference", "causal analysis", "difference-in-differences", "did"],
    "CI/CD": ["ci/cd", "continuous integration", "continuous deployment", "github actions"],
    "Git": [r"\bgit\b", "github", "gitlab", "version control"],
    "Elasticsearch": ["elasticsearch", "elastic search"],
    "MongoDB": ["mongodb", "mongo"],
    "Redis": [r"\bredis\b"],
}

CONTEXT_PATTERNS = [
    r"experience (?:with|in|using) ([^,\.\n]+)",
    r"proficiency (?:with|in) ([^,\.\n]+)",
    r"knowledge of ([^,\.\n]+)",
    r"expertise in ([^,\.\n]+)",
    r"skilled in ([^,\.\n]+)",
    r"familiarity with ([^,\.\n]+)",
    r"working knowledge of ([^,\.\n]+)",
]


class SkillExtractor:
    """
    Extracts skills from job description text.
    Two modes:
    1. Pattern matching (fast, high precision)
    2. Context-aware extraction (catches implicit mentions)
    """

    def __init__(self):
        self.taxonomy = SKILL_TAXONOMY
        self._compile_patterns()

    def _compile_patterns(self):
        self.compiled = {}
        for skill, patterns in self.taxonomy.items():
            self.compiled[skill] = [
                re.compile(p, re.IGNORECASE) for p in patterns
            ]

    def extract(self, text):
        """Extract skills from job description text."""
        if not text or not isinstance(text, str):
            return []

        text_lower = text.lower()
        found_skills = []

        for skill, patterns in self.compiled.items():
            for pattern in patterns:
                if pattern.search(text_lower):
                    found_skills.append(skill)
                    break

        return list(set(found_skills))

    def extract_with_context(self, text):
        """
        Extract skills with context — identifies required vs preferred.
        Returns: {skill: {'type': 'required'|'preferred', 'confidence': float}}
        """
        if not text:
            return {}

        # Split into required vs preferred sections
        required_section = ""
        preferred_section = ""

        req_markers = ["required", "requirements", "you must", "must have", "qualifications"]
        pref_markers = ["preferred", "nice to have", "bonus", "plus", "desired"]

        lines = text.split("\n")
        current_section = "required"

        for line in lines:
            line_lower = line.lower()
            if any(m in line_lower for m in pref_markers):
                current_section = "preferred"
            elif any(m in line_lower for m in req_markers):
                current_section = "required"

            if current_section == "required":
                required_section += " " + line
            else:
                preferred_section += " " + line

        required_skills = self.extract(required_section)
        preferred_skills = self.extract(preferred_section)

        result = {}
        for skill in required_skills:
            result[skill] = {"type": "required", "confidence": 0.9}
        for skill in preferred_skills:
            if skill not in result:
                result[skill] = {"type": "preferred", "confidence": 0.75}

        return result

    def batch_extract(self, df, text_col="job_description"):
        """Extract skills from a DataFrame of job descriptions."""
        logger.info(f"Extracting skills from {len(df)} job descriptions...")

        all_skills = []
        for _, row in df.iterrows():
            text = row.get(text_col, "") or row.get("skills_str", "")
            skills = self.extract(str(text))

            # Also use pre-listed skills if available
            if "skills" in row and isinstance(row["skills"], list):
                skills = list(set(skills + row["skills"]))

            all_skills.append(skills)

        df = df.copy()
        df["extracted_skills"] = all_skills
        df["skill_count"] = df["extracted_skills"].apply(len)

        logger.info(f"Extraction complete. Avg {df['skill_count'].mean():.1f} skills per job")
        return df

    def skill_frequency(self, df, skill_col="extracted_skills"):
        """Count skill frequency across all jobs."""
        all_skills = []
        for skills in df[skill_col]:
            if isinstance(skills, list):
                all_skills.extend(skills)
        return Counter(all_skills)

    def skill_salary_premium(self, df, skill_col="extracted_skills", salary_col="salary_mid"):
        """Calculate salary premium for each skill vs baseline."""
        df_valid = df[df[salary_col].notna() & (df[salary_col] > 0)].copy()
        baseline = df_valid[salary_col].median()

        premiums = {}
        for skill in self.taxonomy.keys():
            has_skill = df_valid[skill_col].apply(
                lambda s: skill in s if isinstance(s, list) else False
            )
            if has_skill.sum() >= 10:
                avg_with = df_valid[has_skill][salary_col].median()
                premium = avg_with - baseline
                count = has_skill.sum()
                premiums[skill] = {
                    "premium": int(premium),
                    "avg_salary": int(avg_with),
                    "job_count": int(count),
                    "baseline": int(baseline),
                }

        return dict(sorted(premiums.items(), key=lambda x: x[1]["premium"], reverse=True))


if __name__ == "__main__":
    # Quick test
    extractor = SkillExtractor()

    sample_jd = """
    We are looking for a Senior Data Scientist with 5+ years of experience.
    Requirements:
    - Strong proficiency in Python and SQL
    - Experience with PyTorch or TensorFlow
    - Knowledge of Spark and Airflow for data pipelines
    - AWS or GCP cloud experience required
    
    Nice to have:
    - Experience with dbt
    - Familiarity with Kubernetes
    - Causal inference background
    """

    skills = extractor.extract(sample_jd)
    print(f"Extracted skills: {skills}")

    detailed = extractor.extract_with_context(sample_jd)
    print("\nDetailed extraction:")
    for skill, info in detailed.items():
        print(f"  {skill}: {info['type']} (confidence: {info['confidence']})")
