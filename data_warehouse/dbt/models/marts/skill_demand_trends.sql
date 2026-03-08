-- dbt model: skill_demand_trends
-- Computes rolling skill demand metrics for dashboard consumption

{{ config(materialized='table') }}

WITH job_skills AS (
    SELECT
        j.job_id,
        j.posted_date,
        j.salary_mid,
        j.city,
        j.remote_type,
        s.skill_name,
        fs.skill_type
    FROM {{ ref('dim_jobs') }} j
    JOIN {{ ref('fact_job_skills') }} fs ON j.job_id = fs.job_id
    JOIN {{ ref('dim_skills') }} s ON fs.skill_id = s.skill_id
    WHERE j.posted_date >= CURRENT_DATE - INTERVAL '365 days'
),

monthly_demand AS (
    SELECT
        skill_name,
        DATE_TRUNC('month', posted_date) AS month,
        COUNT(DISTINCT job_id) AS job_count,
        AVG(salary_mid) AS avg_salary,
        PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY salary_mid) AS median_salary,
        COUNT(CASE WHEN remote_type = 'remote' THEN 1 END) AS remote_count,
        COUNT(DISTINCT city) AS city_diversity
    FROM job_skills
    GROUP BY 1, 2
),

with_growth AS (
    SELECT
        *,
        LAG(job_count, 1) OVER (PARTITION BY skill_name ORDER BY month) AS prev_month_count,
        LAG(job_count, 12) OVER (PARTITION BY skill_name ORDER BY month) AS prev_year_count,
        CASE
            WHEN LAG(job_count, 1) OVER (PARTITION BY skill_name ORDER BY month) > 0
            THEN ROUND(
                (job_count - LAG(job_count, 1) OVER (PARTITION BY skill_name ORDER BY month))::NUMERIC
                / LAG(job_count, 1) OVER (PARTITION BY skill_name ORDER BY month) * 100, 2
            )
            ELSE NULL
        END AS mom_growth_pct,
        AVG(job_count) OVER (
            PARTITION BY skill_name
            ORDER BY month
            ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
        ) AS rolling_3m_avg
    FROM monthly_demand
)

SELECT
    skill_name,
    month,
    job_count,
    ROUND(avg_salary) AS avg_salary,
    ROUND(median_salary) AS median_salary,
    remote_count,
    city_diversity,
    mom_growth_pct,
    CASE
        WHEN mom_growth_pct > 10 THEN 'rising_fast'
        WHEN mom_growth_pct > 0  THEN 'rising'
        WHEN mom_growth_pct < -10 THEN 'declining_fast'
        WHEN mom_growth_pct < 0  THEN 'declining'
        ELSE 'stable'
    END AS trend_direction,
    rolling_3m_avg,
    RANK() OVER (PARTITION BY month ORDER BY job_count DESC) AS demand_rank
FROM with_growth
ORDER BY month DESC, demand_rank
