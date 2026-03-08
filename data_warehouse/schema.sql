-- ============================================================
-- Job Market Intelligence System — PostgreSQL Schema
-- ============================================================

-- Raw ingestion (append-only log)
CREATE TABLE IF NOT EXISTS raw_jobs (
    id          SERIAL PRIMARY KEY,
    source      VARCHAR(50),
    scraped_at  TIMESTAMP DEFAULT NOW(),
    raw_json    JSONB
);

-- Normalized jobs
CREATE TABLE IF NOT EXISTS dim_jobs (
    job_id          VARCHAR(50) PRIMARY KEY,
    title_raw       VARCHAR(255),
    title_normalized VARCHAR(255),
    role_family     VARCHAR(100),
    company         VARCHAR(255),
    company_size    VARCHAR(50),
    domain          VARCHAR(100),
    city            VARCHAR(100),
    state           VARCHAR(50),
    remote_type     VARCHAR(20),
    salary_min      INTEGER,
    salary_max      INTEGER,
    salary_mid      INTEGER,
    seniority       VARCHAR(20),
    experience_required INTEGER,
    education_required VARCHAR(50),
    posted_date     DATE,
    is_active       BOOLEAN DEFAULT TRUE,
    source          VARCHAR(50),
    url             TEXT,
    job_description TEXT,
    scraped_at      TIMESTAMP DEFAULT NOW()
);

-- Skills dimension
CREATE TABLE IF NOT EXISTS dim_skills (
    skill_id    SERIAL PRIMARY KEY,
    skill_name  VARCHAR(100) UNIQUE,
    category    VARCHAR(50),
    created_at  TIMESTAMP DEFAULT NOW()
);

-- Job ↔ skill relationship
CREATE TABLE IF NOT EXISTS fact_job_skills (
    job_id              VARCHAR(50) REFERENCES dim_jobs(job_id),
    skill_id            INTEGER REFERENCES dim_skills(skill_id),
    skill_type          VARCHAR(20), -- required / preferred
    extraction_method   VARCHAR(20), -- listed / nlp_extracted
    confidence          FLOAT,
    PRIMARY KEY (job_id, skill_id)
);

-- Daily skill demand aggregates (pre-computed for dashboard speed)
CREATE TABLE IF NOT EXISTS skill_demand_daily (
    skill_id        INTEGER REFERENCES dim_skills(skill_id),
    date            DATE,
    job_count       INTEGER,
    avg_salary      INTEGER,
    median_salary   INTEGER,
    remote_count    INTEGER,
    top_cities      JSONB,
    top_companies   JSONB,
    PRIMARY KEY (skill_id, date)
);

-- Skill demand monthly (for trend modeling)
CREATE TABLE IF NOT EXISTS skill_demand_monthly (
    skill_id            INTEGER REFERENCES dim_skills(skill_id),
    month               VARCHAR(7), -- YYYY-MM
    job_count           INTEGER,
    avg_salary          INTEGER,
    mom_growth_rate     FLOAT,  -- month-over-month
    yoy_growth_rate     FLOAT,  -- year-over-year
    trend_direction     VARCHAR(20),
    PRIMARY KEY (skill_id, month)
);

-- ML model outputs — salary predictions
CREATE TABLE IF NOT EXISTS ml_salary_predictions (
    prediction_id   SERIAL PRIMARY KEY,
    job_id          VARCHAR(50),
    predicted_salary INTEGER,
    lower_bound     INTEGER,
    upper_bound     INTEGER,
    model_version   VARCHAR(20),
    predicted_at    TIMESTAMP DEFAULT NOW()
);

-- ML model outputs — demand forecasts
CREATE TABLE IF NOT EXISTS ml_demand_forecasts (
    forecast_id     SERIAL PRIMARY KEY,
    skill_id        INTEGER,
    forecast_date   DATE,
    forecast_count  INTEGER,
    lower_bound     INTEGER,
    upper_bound     INTEGER,
    model_version   VARCHAR(20),
    created_at      TIMESTAMP DEFAULT NOW()
);

-- Job clusters (emerging role families)
CREATE TABLE IF NOT EXISTS ml_job_clusters (
    cluster_id      INTEGER,
    job_id          VARCHAR(50),
    cluster_label   VARCHAR(100),
    cluster_size    INTEGER,
    avg_salary      INTEGER,
    top_skills      JSONB,
    assigned_at     TIMESTAMP DEFAULT NOW()
);

-- Market health index (daily)
CREATE TABLE IF NOT EXISTS market_health_index (
    date                DATE PRIMARY KEY,
    jmhi_score          FLOAT,
    job_velocity        FLOAT,
    salary_growth       FLOAT,
    time_to_fill        FLOAT,
    skill_diversity     FLOAT,
    remote_ratio        FLOAT,
    interpretation      VARCHAR(50)
);

-- Indexes for query performance
CREATE INDEX IF NOT EXISTS idx_jobs_posted_date ON dim_jobs(posted_date);
CREATE INDEX IF NOT EXISTS idx_jobs_role_family ON dim_jobs(role_family);
CREATE INDEX IF NOT EXISTS idx_jobs_city ON dim_jobs(city);
CREATE INDEX IF NOT EXISTS idx_skill_demand_date ON skill_demand_daily(date);
CREATE INDEX IF NOT EXISTS idx_skill_demand_skill ON skill_demand_daily(skill_id);
