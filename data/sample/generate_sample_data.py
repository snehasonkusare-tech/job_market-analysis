"""
Sample Data Generator
Generates realistic job market data so you can run the full pipeline
without needing to scrape live sites first.
"""

import pandas as pd
import numpy as np
import json
import os
from datetime import datetime, timedelta
import random

random.seed(42)
np.random.seed(42)

# ── Constants ────────────────────────────────────────────────────────────────

ROLES = [
    "Data Scientist", "Senior Data Scientist", "Staff Data Scientist",
    "Machine Learning Engineer", "Senior ML Engineer", "ML Engineer II",
    "Data Engineer", "Senior Data Engineer", "Analytics Engineer",
    "Data Analyst", "Senior Data Analyst", "Business Intelligence Analyst",
    "AI Engineer", "NLP Engineer", "Computer Vision Engineer",
    "MLOps Engineer", "Data Platform Engineer", "Research Scientist",
]

COMPANIES = [
    ("Google", "large", "tech"), ("Meta", "large", "tech"),
    ("Amazon", "large", "tech"), ("Microsoft", "large", "tech"),
    ("Apple", "large", "tech"), ("Netflix", "large", "tech"),
    ("Stripe", "mid", "fintech"), ("Plaid", "mid", "fintech"),
    ("Databricks", "mid", "data"), ("Snowflake", "mid", "data"),
    ("Airbnb", "large", "tech"), ("Uber", "large", "tech"),
    ("Lyft", "large", "tech"), ("DoorDash", "mid", "tech"),
    ("Robinhood", "mid", "fintech"), ("Coinbase", "mid", "fintech"),
    ("OpenAI", "mid", "ai"), ("Anthropic", "mid", "ai"),
    ("Hugging Face", "small", "ai"), ("Scale AI", "mid", "ai"),
    ("Palantir", "large", "data"), ("Tableau", "large", "data"),
    ("DataRobot", "mid", "data"), ("Weights & Biases", "small", "ai"),
    ("Moderna", "large", "biotech"), ("Pfizer", "large", "biotech"),
    ("JPMorgan", "large", "finance"), ("Goldman Sachs", "large", "finance"),
    ("Spotify", "large", "tech"), ("Twitter/X", "large", "tech"),
]

CITIES = [
    ("San Francisco", "CA", 1.0),
    ("New York", "NY", 0.95),
    ("Seattle", "WA", 0.88),
    ("Austin", "TX", 0.75),
    ("Boston", "MA", 0.82),
    ("Chicago", "IL", 0.72),
    ("Los Angeles", "CA", 0.85),
    ("Denver", "CO", 0.70),
    ("Atlanta", "GA", 0.68),
    ("Remote", "Remote", 0.90),
]

SKILLS_BY_CATEGORY = {
    "languages": ["Python", "R", "SQL", "Scala", "Julia", "Java", "Go", "Rust"],
    "ml_frameworks": ["PyTorch", "TensorFlow", "scikit-learn", "Keras", "JAX", "XGBoost", "LightGBM"],
    "data_engineering": ["Spark", "Kafka", "Airflow", "dbt", "Flink", "Hadoop", "Hive"],
    "cloud": ["AWS", "GCP", "Azure", "Databricks", "Snowflake", "BigQuery", "Redshift"],
    "mlops": ["MLflow", "Kubeflow", "SageMaker", "Vertex AI", "Docker", "Kubernetes", "CI/CD"],
    "databases": ["PostgreSQL", "MySQL", "MongoDB", "Redis", "Elasticsearch", "Cassandra"],
    "visualization": ["Tableau", "Power BI", "Looker", "Plotly", "Streamlit", "D3.js"],
    "nlp": ["Transformers", "HuggingFace", "BERT", "GPT", "LangChain", "spaCy", "NLTK"],
    "stats": ["Statistics", "Hypothesis Testing", "A/B Testing", "Bayesian Methods", "Causal Inference"],
    "soft": ["Communication", "Problem Solving", "Leadership", "Cross-functional", "Stakeholder Management"],
}

# Skill salary premiums (vs baseline)
SKILL_PREMIUMS = {
    "Spark": 15000, "Kafka": 12000, "dbt": 18000, "Kubernetes": 14000,
    "MLflow": 10000, "LangChain": 20000, "JAX": 18000, "Rust": 16000,
    "Causal Inference": 22000, "Bayesian Methods": 17000,
    "PyTorch": 12000, "Kubeflow": 13000, "Vertex AI": 11000,
}

# Trending skills (growth rates per month)
SKILL_TRENDS = {
    "LangChain": 0.35, "JAX": 0.20, "dbt": 0.18, "Rust": 0.15,
    "Kubernetes": 0.12, "MLflow": 0.14, "Causal Inference": 0.16,
    "BERT": -0.05, "Hadoop": -0.12, "Hive": -0.10, "Tableau": -0.03,
    "Python": 0.05, "SQL": 0.03, "PyTorch": 0.10, "Spark": 0.08,
}

# Role-to-skill mappings
ROLE_SKILLS = {
    "Data Scientist": ["Python", "SQL", "scikit-learn", "Statistics", "A/B Testing", "PyTorch"],
    "Machine Learning Engineer": ["Python", "PyTorch", "TensorFlow", "Docker", "AWS", "MLflow"],
    "Data Engineer": ["Python", "SQL", "Spark", "Airflow", "dbt", "Kafka", "AWS"],
    "Analytics Engineer": ["SQL", "dbt", "Python", "Looker", "Snowflake", "Statistics"],
    "Data Analyst": ["SQL", "Python", "Tableau", "Statistics", "A/B Testing", "Excel"],
    "NLP Engineer": ["Python", "Transformers", "BERT", "LangChain", "PyTorch", "spaCy"],
    "MLOps Engineer": ["Python", "Docker", "Kubernetes", "MLflow", "CI/CD", "AWS", "Terraform"],
    "AI Engineer": ["Python", "LangChain", "PyTorch", "GPT", "HuggingFace", "AWS"],
    "Research Scientist": ["Python", "PyTorch", "JAX", "Statistics", "Bayesian Methods", "Causal Inference"],
}

BASE_SALARIES = {
    "Data Scientist": 130000, "Senior Data Scientist": 165000, "Staff Data Scientist": 200000,
    "Machine Learning Engineer": 145000, "Senior ML Engineer": 180000, "ML Engineer II": 160000,
    "Data Engineer": 135000, "Senior Data Engineer": 170000, "Analytics Engineer": 140000,
    "Data Analyst": 95000, "Senior Data Analyst": 120000, "Business Intelligence Analyst": 105000,
    "AI Engineer": 155000, "NLP Engineer": 160000, "Computer Vision Engineer": 155000,
    "MLOps Engineer": 150000, "Data Platform Engineer": 160000, "Research Scientist": 185000,
}

JD_TEMPLATES = [
    """We are looking for a {role} to join our {team} team at {company}.

Responsibilities:
- Build and deploy machine learning models to production
- Collaborate with cross-functional teams to define problem statements
- Analyze large datasets to extract actionable insights
- Present findings to stakeholders and leadership

Requirements:
- {exp} years of experience in data science or related field
- Strong proficiency in {skill1} and {skill2}
- Experience with {skill3} and {skill4}
- Knowledge of {skill5} is a plus
- {education} in Computer Science, Statistics, or related field

Nice to have:
- Experience with {skill6}
- Background in {domain} industry
- Strong communication and stakeholder management skills

We offer competitive compensation of {salary_range} plus equity and benefits.""",

    """Join {company}'s data team as a {role}.

About the role:
You'll work on cutting-edge {domain} problems, leveraging {skill1}, {skill2}, and {skill3}
to build intelligent systems that serve millions of users.

What you'll do:
- Design and implement ML pipelines using {skill4}
- Partner with product and engineering teams
- Own models end to end from research to production
- Drive data-informed decisions across the organization

What we're looking for:
- {exp}+ years hands-on experience
- Expert-level {skill1} skills
- Proficiency in {skill2}, {skill3}
- Familiarity with {skill5} and cloud platforms ({skill6})
- MS or PhD preferred

Compensation: {salary_range} base + bonus + equity""",
]

SOURCES = ["LinkedIn", "Indeed", "Glassdoor", "RemoteOK", "Adzuna"]


def get_role_family(role):
    if "Analyst" in role:
        return "Data Analyst"
    elif "Engineer" in role and "ML" not in role and "AI" not in role and "NLP" not in role:
        return "Data / ML Engineer"
    elif "Scientist" in role or "Research" in role:
        return "Data Scientist"
    else:
        return "ML / AI Engineer"


def generate_salary(role, city_multiplier, skills):
    base = BASE_SALARIES.get(role, 130000)
    premium = sum(SKILL_PREMIUMS.get(s, 0) for s in skills)
    noise = np.random.normal(0, 8000)
    salary = (base + premium) * city_multiplier + noise
    salary_min = int(salary * 0.9 / 1000) * 1000
    salary_max = int(salary * 1.1 / 1000) * 1000
    return salary_min, salary_max, int(salary)


def generate_skills_for_role(role):
    base_role = next((k for k in ROLE_SKILLS if k in role), "Data Scientist")
    core = ROLE_SKILLS.get(base_role, ROLE_SKILLS["Data Scientist"])
    extra = []
    for cat_skills in SKILLS_BY_CATEGORY.values():
        if random.random() < 0.3:
            extra.append(random.choice(cat_skills))
    all_skills = list(set(core + extra))
    random.shuffle(all_skills)
    return all_skills[:random.randint(5, 10)]


def generate_jd(role, company, skills, exp, salary_min, salary_max, domain):
    template = random.choice(JD_TEMPLATES)
    skill_sample = skills + [random.choice(sum(SKILLS_BY_CATEGORY.values(), []))]
    random.shuffle(skill_sample)
    while len(skill_sample) < 7:
        skill_sample.append(random.choice(sum(SKILLS_BY_CATEGORY.values(), [])))
    education = random.choice(["BS", "MS", "MS/PhD", "PhD preferred"])
    salary_range = f"${salary_min:,}–${salary_max:,}"
    team = random.choice(["Applied ML", "Data Platform", "Growth Analytics", "Core ML", "Research"])
    return template.format(
        role=role, company=company, team=team,
        skill1=skill_sample[0], skill2=skill_sample[1],
        skill3=skill_sample[2], skill4=skill_sample[3],
        skill5=skill_sample[4], skill6=skill_sample[5],
        exp=exp, education=education,
        salary_range=salary_range, domain=domain
    )


def generate_jobs(n=2000):
    jobs = []
    today = datetime.now()

    for i in range(n):
        role = random.choice(ROLES)
        company, company_size, domain = random.choice(COMPANIES)
        city, state, city_mult = random.choice(CITIES)
        remote_type = "remote" if city == "Remote" else random.choice(["onsite", "hybrid", "remote"])
        skills = generate_skills_for_role(role)
        exp = random.choice([1, 2, 3, 4, 5, 6, 7, 8])
        salary_min, salary_max, salary_mid = generate_salary(role, city_mult, skills)
        days_ago = random.randint(0, 60)
        posted_date = today - timedelta(days=days_ago)
        is_active = days_ago < 30
        jd = generate_jd(role, company, skills, exp, salary_min, salary_max, domain)
        source = random.choice(SOURCES)

        jobs.append({
            "job_id": f"JOB_{i:05d}",
            "title_raw": role,
            "title_normalized": role,
            "role_family": get_role_family(role),
            "company": company,
            "company_size": company_size,
            "domain": domain,
            "city": city,
            "state": state,
            "remote_type": remote_type,
            "salary_min": salary_min,
            "salary_max": salary_max,
            "salary_mid": salary_mid,
            "experience_required": exp,
            "skills": skills,
            "skills_str": ", ".join(skills),
            "job_description": jd,
            "posted_date": posted_date.strftime("%Y-%m-%d"),
            "is_active": is_active,
            "source": source,
            "seniority": "senior" if "Senior" in role or "Staff" in role else "mid" if exp >= 3 else "entry",
        })

    return pd.DataFrame(jobs)


def generate_skill_trends(jobs_df, months=12):
    today = datetime.now()
    records = []
    all_skills = list(set(sum(jobs_df["skills"].tolist(), [])))

    for skill in all_skills:
        base_count = len([j for j in jobs_df["skills"] if skill in j])
        trend = SKILL_TRENDS.get(skill, random.uniform(-0.05, 0.10))

        for m in range(months):
            date = today - timedelta(days=30 * (months - m))
            growth = (1 + trend) ** m
            noise = np.random.normal(1, 0.08)
            count = max(1, int(base_count * growth * noise * 0.5))
            avg_salary = jobs_df[jobs_df["skills"].apply(lambda s: skill in s)]["salary_mid"].mean()

            records.append({
                "skill": skill,
                "month": date.strftime("%Y-%m"),
                "job_count": count,
                "avg_salary": int(avg_salary) if not np.isnan(avg_salary) else 130000,
                "monthly_growth_rate": trend,
                "trend_direction": "rising" if trend > 0.05 else "declining" if trend < -0.02 else "stable",
            })

    return pd.DataFrame(records)


def main():
    out = os.path.dirname(os.path.abspath(__file__))
    print("🔄 Generating sample job data...")
    jobs = generate_jobs(2000)
    jobs.to_csv(f"{out}/jobs.csv", index=False)
    print(f"  ✅ {len(jobs)} jobs saved to data/sample/jobs.csv")

    print("🔄 Generating skill trend data...")
    trends = generate_skill_trends(jobs)
    trends.to_csv(f"{out}/skill_trends.csv", index=False)
    print(f"  ✅ {len(trends)} skill-month records saved")

    # Summary stats
    print("\n📊 Dataset Summary:")
    print(f"  Roles:     {jobs['title_normalized'].nunique()} unique")
    print(f"  Companies: {jobs['company'].nunique()} unique")
    print(f"  Cities:    {jobs['city'].nunique()} unique")
    print(f"  Skills:    {len(set(sum(jobs['skills'].tolist(), [])))} unique")
    print(f"  Salary:    ${jobs['salary_mid'].mean():,.0f} avg")
    print(f"\n✅ Sample data ready — run: streamlit run dashboard/app.py")


if __name__ == "__main__":
    main()
