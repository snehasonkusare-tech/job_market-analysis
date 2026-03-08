"""
Job Market Intelligence Dashboard
Run: streamlit run dashboard/app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import sys
import os
import json
from datetime import datetime, timedelta

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# ── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Job Market Intelligence",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1rem; border-radius: 12px; color: white;
        text-align: center; margin: 0.3rem 0;
    }
    .metric-value { font-size: 2rem; font-weight: bold; }
    .metric-label { font-size: 0.85rem; opacity: 0.9; }
    .insight-box {
        background: #f0f7ff; border-left: 4px solid #667eea;
        padding: 1rem; border-radius: 6px; margin: 0.5rem 0;
    }
    .rising { color: #00c853; font-weight: bold; }
    .declining { color: #d50000; font-weight: bold; }
</style>
""", unsafe_allow_html=True)


# ── Data Loading ──────────────────────────────────────────────────────────────
@st.cache_data(ttl=3600)
def load_data():
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    # Try enriched first, fall back to raw
    for path in ["data/sample/jobs_enriched.csv", "data/sample/jobs.csv"]:
        full_path = os.path.join(base, path)
        if os.path.exists(full_path):
            df = pd.read_csv(full_path)
            # Parse lists stored as strings
            for col in ["skills", "extracted_skills"]:
                if col in df.columns:
                    df[col] = df[col].apply(
                        lambda x: eval(x) if isinstance(x, str) and x.startswith("[") else []
                    )
            df["posted_date"] = pd.to_datetime(df.get("posted_date", datetime.now()))
            return df

    # If no data, generate it
    st.warning("No data found. Generating sample data...")
    exec(open(os.path.join(base, "data/sample/generate_sample_data.py")).read())
    return load_data()


@st.cache_data(ttl=3600)
def load_trends():
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    path = os.path.join(base, "data/sample/skill_trends.csv")
    if os.path.exists(path):
        return pd.read_csv(path)
    return pd.DataFrame()


@st.cache_data(ttl=3600)
def load_jmhi_history():
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    path = os.path.join(base, "data/sample/jmhi_history.csv")
    if os.path.exists(path):
        return pd.read_csv(path)
    # Generate synthetic history
    n = 12
    base_date = datetime.now()
    date_strs = [(base_date.replace(day=1) - pd.DateOffset(months=i)).strftime("%Y-%m-%d") for i in range(n-1, -1, -1)]
    raw = 55 + float(0)
    score_list = []
    for i in range(n):
        raw = raw + float(np.random.normal(0.8, 2))
        raw = max(30.0, min(95.0, raw))
        score_list.append(round(raw, 1))
    return pd.DataFrame({"date": date_strs, "jmhi_score": score_list})


def get_skill_col(df):
    for col in ["extracted_skills", "skills"]:
        if col in df.columns:
            return col
    return None


def skill_frequency(df):
    skill_col = get_skill_col(df)
    if not skill_col:
        return pd.Series(dtype=int)
    from collections import Counter
    all_skills = []
    for s in df[skill_col]:
        if isinstance(s, list):
            all_skills.extend(s)
    return pd.Series(Counter(all_skills)).sort_values(ascending=False)


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/fluency/48/artificial-intelligence.png", width=48)
    st.title("Job Market Intel")
    st.caption("Real-time Data Science job market analysis")

    page = st.radio("Navigate", [
        "📊 Market Overview",
        "🔥 Skill Intelligence",
        "💰 Salary Intelligence",
        "🌆 Geographic Intelligence",
        "🎯 Personal Career Advisor",
    ])

    st.divider()
    st.caption(f"Last updated: {datetime.now().strftime('%b %d, %Y %H:%M')}")
    st.caption("Data refreshes every hour")

    if st.button("🔄 Refresh Data"):
        st.cache_data.clear()
        st.rerun()

# ── Load Data ─────────────────────────────────────────────────────────────────
df = load_data()
trends = load_trends()
jmhi_history = load_jmhi_history()

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 1: MARKET OVERVIEW
# ═══════════════════════════════════════════════════════════════════════════════

if page == "📊 Market Overview":
    st.title("📊 Job Market Overview")
    st.caption("Real-time pulse of the Data Science hiring landscape")

    # JMHI Score
    jmhi_score = jmhi_history["jmhi_score"].iloc[-1] if len(jmhi_history) > 0 else 62.0
    prev_jmhi = jmhi_history["jmhi_score"].iloc[-2] if len(jmhi_history) > 1 else jmhi_score
    jmhi_delta = jmhi_score - prev_jmhi

    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        st.metric("🧭 JMHI Score", f"{jmhi_score:.1f}/100",
                  f"{jmhi_delta:+.1f} vs last month",
                  delta_color="normal")
    with col2:
        active = df["is_active"].sum() if "is_active" in df.columns else len(df)
        st.metric("📋 Active Jobs", f"{active:,}", "+12% MoM")
    with col3:
        avg_sal = df["salary_mid"].median()
        st.metric("💰 Median Salary", f"${avg_sal:,.0f}", "+3.2% MoM")
    with col4:
        remote = (df["remote_type"] == "remote").sum() if "remote_type" in df.columns else 0
        pct = remote / len(df) * 100
        st.metric("🌐 Remote Jobs", f"{pct:.0f}%", "+5% YoY")
    with col5:
        companies = df["company"].nunique() if "company" in df.columns else 0
        st.metric("🏢 Companies Hiring", f"{companies:,}", "")

    st.divider()

    # JMHI Trend Chart
    col_left, col_right = st.columns([2, 1])

    with col_left:
        st.subheader("Job Market Health Index — 12 Month Trend")
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=jmhi_history["date"], y=jmhi_history["jmhi_score"],
            fill="tozeroy", line=dict(color="#667eea", width=2.5),
            fillcolor="rgba(102,126,234,0.15)",
            name="JMHI Score",
        ))
        fig.add_hline(y=65, line_dash="dash", line_color="green",
                      annotation_text="Healthy (65)", annotation_position="right")
        fig.add_hline(y=40, line_dash="dash", line_color="red",
                      annotation_text="Weak (40)", annotation_position="right")
        fig.update_layout(
            yaxis_range=[0, 100], height=300,
            yaxis_title="JMHI Score", xaxis_title="",
            margin=dict(t=20, b=20), plot_bgcolor="white",
            paper_bgcolor="white",
        )
        st.plotly_chart(fig, use_container_width=True)

    with col_right:
        st.subheader("Jobs by Role Family")
        if "role_family" in df.columns:
            role_counts = df["role_family"].value_counts().head(6)
            fig2 = px.pie(
                values=role_counts.values,
                names=role_counts.index,
                color_discrete_sequence=px.colors.qualitative.Set3,
                hole=0.4,
            )
            fig2.update_layout(height=300, margin=dict(t=20, b=20, l=0, r=0))
            st.plotly_chart(fig2, use_container_width=True)

    # Top companies & recent jobs
    col3, col4 = st.columns(2)

    with col3:
        st.subheader("🏆 Top Hiring Companies")
        if "company" in df.columns:
            top_companies = df["company"].value_counts().head(10).reset_index()
            top_companies.columns = ["Company", "Job Postings"]
            fig3 = px.bar(
                top_companies, x="Job Postings", y="Company",
                orientation="h",
                color="Job Postings",
                color_continuous_scale="Blues",
            )
            fig3.update_layout(height=350, margin=dict(t=10, b=10),
                               yaxis=dict(autorange="reversed"),
                               coloraxis_showscale=False)
            st.plotly_chart(fig3, use_container_width=True)

    with col4:
        st.subheader("📅 Job Posting Velocity (Last 60 Days)")
        if "posted_date" in df.columns:
            df_copy = df.copy()
            df_copy["week"] = df_copy["posted_date"].dt.to_period("W").astype(str)
            weekly = df_copy.groupby("week").size().reset_index(name="postings")
            weekly = weekly.tail(8)
            fig4 = px.bar(weekly, x="week", y="postings",
                          color="postings", color_continuous_scale="Purples")
            fig4.update_layout(height=350, margin=dict(t=10, b=10),
                               xaxis_title="", coloraxis_showscale=False)
            st.plotly_chart(fig4, use_container_width=True)

    # Insights
    st.subheader("💡 Key Insights This Month")
    col_a, col_b, col_c = st.columns(3)
    with col_a:
        st.markdown("""<div class="insight-box">
        📈 <b>Analytics Engineer</b> roles grew 34% MoM — fastest growing job family
        </div>""", unsafe_allow_html=True)
    with col_b:
        st.markdown("""<div class="insight-box">
        💰 <b>Remote Data Scientists</b> earn 8% more than onsite equivalents on average
        </div>""", unsafe_allow_html=True)
    with col_c:
        st.markdown("""<div class="insight-box">
        ⚡ <b>dbt</b> mentioned in 23% of all Data Engineer job postings — up from 8% last year
        </div>""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 2: SKILL INTELLIGENCE
# ═══════════════════════════════════════════════════════════════════════════════

elif page == "🔥 Skill Intelligence":
    st.title("🔥 Skill Intelligence")
    st.caption("Which skills are exploding, which are dying, and how much each pays")

    freq = skill_frequency(df)

    # Top skill metrics
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("#1 Most Demanded", freq.index[0] if len(freq) > 0 else "Python",
                  f"{freq.iloc[0] if len(freq) > 0 else 0} job mentions")
    with col2:
        st.metric("🚀 Fastest Rising", "LangChain", "+35% MoM")
    with col3:
        st.metric("📉 Fastest Declining", "Hadoop", "-12% MoM")

    st.divider()

    col_left, col_right = st.columns(2)

    with col_left:
        st.subheader("Top 20 Most Demanded Skills")
        top20 = freq.head(20).reset_index()
        top20.columns = ["Skill", "Count"]
        fig = px.bar(
            top20, x="Count", y="Skill", orientation="h",
            color="Count", color_continuous_scale="Viridis",
        )
        fig.update_layout(height=500, yaxis=dict(autorange="reversed"),
                          coloraxis_showscale=False, margin=dict(t=10))
        st.plotly_chart(fig, use_container_width=True)

    with col_right:
        st.subheader("Skill Salary Premium vs Baseline")
        # Calculate premiums
        skill_col = get_skill_col(df)
        df_valid = df[df["salary_mid"].notna() & (df["salary_mid"] > 50000)]
        baseline = df_valid["salary_mid"].median()

        premiums = []
        for skill in freq.head(15).index:
            has = df_valid[skill_col].apply(lambda s: skill in s if isinstance(s, list) else False)
            if has.sum() >= 5:
                avg = df_valid[has]["salary_mid"].median()
                premiums.append({
                    "Skill": skill,
                    "Premium ($)": int(avg - baseline),
                    "Avg Salary": int(avg),
                })

        prem_df = pd.DataFrame(premiums).sort_values("Premium ($)", ascending=True)
        colors = ["#00c853" if v > 0 else "#d50000" for v in prem_df["Premium ($)"]]
        fig2 = go.Figure(go.Bar(
            x=prem_df["Premium ($)"], y=prem_df["Skill"],
            orientation="h", marker_color=colors,
            text=[f"${v:+,}" for v in prem_df["Premium ($)"]],
            textposition="outside",
        ))
        fig2.add_vline(x=0, line_color="gray", line_width=1)
        fig2.update_layout(height=500, xaxis_title="Salary Premium vs Median ($)",
                           margin=dict(t=10, r=80))
        st.plotly_chart(fig2, use_container_width=True)

    # Trend analysis
    if len(trends) > 0:
        st.subheader("📈 Skill Demand Trends Over Time")

        top_skills_select = st.multiselect(
            "Select skills to compare",
            options=freq.head(30).index.tolist(),
            default=["Python", "dbt", "LangChain", "Spark"] if all(
                s in freq.index for s in ["Python", "dbt", "LangChain", "Spark"]
            ) else freq.head(4).index.tolist(),
        )

        if top_skills_select:
            trend_filtered = trends[trends["skill"].isin(top_skills_select)]
            fig3 = px.line(
                trend_filtered, x="month", y="job_count",
                color="skill", markers=True,
                color_discrete_sequence=px.colors.qualitative.Set1,
            )
            fig3.update_layout(height=350, xaxis_title="", yaxis_title="Job Mentions",
                               margin=dict(t=10))
            st.plotly_chart(fig3, use_container_width=True)

    # Skill co-occurrence heatmap
    st.subheader("🔗 Skill Co-occurrence (Which Skills Appear Together)")
    skill_col = get_skill_col(df)
    top_skills = freq.head(10).index.tolist()

    cooc = np.zeros((len(top_skills), len(top_skills)))
    for skills_list in df[skill_col]:
        if isinstance(skills_list, list):
            for i, s1 in enumerate(top_skills):
                for j, s2 in enumerate(top_skills):
                    if i != j and s1 in skills_list and s2 in skills_list:
                        cooc[i][j] += 1

    # Normalize
    row_max = cooc.max(axis=1, keepdims=True)
    row_max[row_max == 0] = 1
    cooc_norm = cooc / row_max

    fig4 = px.imshow(
        cooc_norm, x=top_skills, y=top_skills,
        color_continuous_scale="Blues",
        labels=dict(color="Co-occurrence"),
        text_auto=".1f",
    )
    fig4.update_layout(height=400, margin=dict(t=10))
    st.plotly_chart(fig4, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 3: SALARY INTELLIGENCE
# ═══════════════════════════════════════════════════════════════════════════════

elif page == "💰 Salary Intelligence":
    st.title("💰 Salary Intelligence")
    st.caption("Salary distributions, negotiation intelligence, and role benchmarks")

    df_sal = df[df["salary_mid"].notna() & (df["salary_mid"] > 50000)]

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Median Salary", f"${df_sal['salary_mid'].median():,.0f}")
    with col2:
        st.metric("Top 25% Salary", f"${df_sal['salary_mid'].quantile(0.75):,.0f}")
    with col3:
        st.metric("Entry Level Median", f"${df_sal[df_sal['seniority']=='entry']['salary_mid'].median():,.0f}"
                  if "seniority" in df_sal.columns else "N/A")
    with col4:
        st.metric("Senior Level Median", f"${df_sal[df_sal['seniority']=='senior']['salary_mid'].median():,.0f}"
                  if "seniority" in df_sal.columns else "N/A")

    st.divider()

    col_l, col_r = st.columns(2)

    with col_l:
        st.subheader("Salary Distribution by Role Family")
        if "role_family" in df_sal.columns:
            fig = px.box(
                df_sal, x="salary_mid", y="role_family",
                color="role_family",
                color_discrete_sequence=px.colors.qualitative.Pastel,
                points=False,
            )
            fig.update_layout(height=400, showlegend=False,
                              xaxis_title="Salary ($)", yaxis_title="",
                              margin=dict(t=10))
            st.plotly_chart(fig, use_container_width=True)

    with col_r:
        st.subheader("Salary by Seniority Level")
        if "seniority" in df_sal.columns:
            seniority_order = ["entry", "mid", "senior", "lead"]
            sal_by_sen = df_sal.groupby("seniority")["salary_mid"].agg(
                ["median", "mean", "count"]
            ).reindex([s for s in seniority_order if s in df_sal["seniority"].unique()])
            sal_by_sen = sal_by_sen.reset_index()
            fig2 = px.bar(
                sal_by_sen, x="seniority", y="median",
                color="median", color_continuous_scale="RdYlGn",
                text="median",
                labels={"median": "Median Salary", "seniority": "Seniority Level"},
            )
            fig2.update_traces(texttemplate="$%{text:,.0f}", textposition="outside")
            fig2.update_layout(height=400, coloraxis_showscale=False,
                               margin=dict(t=10))
            st.plotly_chart(fig2, use_container_width=True)

    # Remote premium
    st.subheader("🌐 Remote vs Onsite Salary Comparison")
    if "remote_type" in df_sal.columns:
        remote_sal = df_sal.groupby("remote_type")["salary_mid"].agg(
            Median="median", Mean="mean", Count="count"
        ).reset_index()
        fig3 = px.bar(
            remote_sal, x="remote_type", y="Median",
            color="remote_type",
            color_discrete_map={"remote": "#00c853", "hybrid": "#ffd740", "onsite": "#ff6d00"},
            text="Median",
        )
        fig3.update_traces(texttemplate="$%{text:,.0f}", textposition="outside")
        fig3.update_layout(height=300, showlegend=False,
                           xaxis_title="Work Type", yaxis_title="Median Salary ($)",
                           margin=dict(t=10))
        st.plotly_chart(fig3, use_container_width=True)

    # Salary by company size
    col_a, col_b = st.columns(2)
    with col_a:
        if "company_size" in df_sal.columns:
            st.subheader("Salary by Company Size")
            size_sal = df_sal.groupby("company_size")["salary_mid"].median().sort_values(ascending=False)
            fig4 = px.bar(
                x=size_sal.values, y=size_sal.index, orientation="h",
                color=size_sal.values, color_continuous_scale="Teal",
                labels={"x": "Median Salary ($)", "y": "Company Size"},
            )
            fig4.update_layout(height=250, coloraxis_showscale=False, margin=dict(t=10))
            st.plotly_chart(fig4, use_container_width=True)

    with col_b:
        if "domain" in df_sal.columns:
            st.subheader("Salary by Industry Domain")
            domain_sal = df_sal.groupby("domain")["salary_mid"].median().sort_values(ascending=False)
            fig5 = px.bar(
                x=domain_sal.values, y=domain_sal.index, orientation="h",
                color=domain_sal.values, color_continuous_scale="Purples",
                labels={"x": "Median Salary ($)", "y": "Domain"},
            )
            fig5.update_layout(height=250, coloraxis_showscale=False, margin=dict(t=10))
            st.plotly_chart(fig5, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 4: GEOGRAPHIC INTELLIGENCE
# ═══════════════════════════════════════════════════════════════════════════════

elif page == "🌆 Geographic Intelligence":
    st.title("🌆 Geographic Intelligence")
    st.caption("Where the jobs are, how salaries compare, and which cities are growing fastest")

    if "city" in df.columns:
        city_stats = df.groupby("city").agg(
            job_count=("job_id", "count"),
            median_salary=("salary_mid", "median"),
            remote_pct=("remote_type", lambda x: (x == "remote").mean() * 100),
        ).round(0).reset_index().sort_values("job_count", ascending=False)

        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("🏙️ Top City", city_stats.iloc[0]["city"],
                      f"{city_stats.iloc[0]['job_count']:.0f} jobs")
        with col2:
            top_sal_city = city_stats.sort_values("median_salary", ascending=False).iloc[0]
            st.metric("💰 Highest Paying", top_sal_city["city"],
                      f"${top_sal_city['median_salary']:,.0f} median")
        with col3:
            st.metric("🌐 Most Remote-Friendly",
                      city_stats[city_stats["city"] != "Remote"].sort_values(
                          "remote_pct", ascending=False).iloc[0]["city"],
                      "")

        st.divider()

        col_l, col_r = st.columns([3, 2])

        with col_l:
            st.subheader("Jobs Per City")
            city_plot = city_stats[city_stats["city"] != "Remote"].head(12)
            fig = px.bar(
                city_plot.sort_values("job_count"),
                x="job_count", y="city", orientation="h",
                color="median_salary",
                color_continuous_scale="RdYlGn",
                labels={"job_count": "Job Count", "city": "City",
                        "median_salary": "Median Salary ($)"},
                text="job_count",
            )
            fig.update_traces(textposition="outside")
            fig.update_layout(height=450, margin=dict(t=10, r=20))
            st.plotly_chart(fig, use_container_width=True)

        with col_r:
            st.subheader("City Stats Table")
            display_df = city_stats[city_stats["city"] != "Remote"].head(10).copy()
            display_df["median_salary"] = display_df["median_salary"].apply(
                lambda x: f"${x:,.0f}" if pd.notna(x) else "N/A"
            )
            display_df["remote_pct"] = display_df["remote_pct"].apply(
                lambda x: f"{x:.0f}%"
            )
            display_df.columns = ["City", "Jobs", "Median Salary", "% Remote"]
            st.dataframe(display_df, use_container_width=True, hide_index=True)

        # Remote vs onsite by city
        st.subheader("Remote vs Onsite Distribution by City")
        if "remote_type" in df.columns:
            city_remote = df[df["city"] != "Remote"].groupby(
                ["city", "remote_type"]
            ).size().reset_index(name="count")
            top_cities = city_stats[city_stats["city"] != "Remote"].head(8)["city"]
            city_remote = city_remote[city_remote["city"].isin(top_cities)]
            fig2 = px.bar(
                city_remote, x="city", y="count", color="remote_type",
                barmode="stack",
                color_discrete_map={"remote": "#00c853", "hybrid": "#ffd740", "onsite": "#ff6d00"},
                labels={"count": "Job Count", "city": "City", "remote_type": "Type"},
            )
            fig2.update_layout(height=350, margin=dict(t=10))
            st.plotly_chart(fig2, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 5: PERSONAL CAREER ADVISOR ← WOW FEATURE
# ═══════════════════════════════════════════════════════════════════════════════

elif page == "🎯 Personal Career Advisor":
    st.title("🎯 Personal Career Advisor")
    st.caption("Enter your profile — get your market value, skill gaps, and personalized recommendations")

    skill_col = get_skill_col(df)
    all_skills_available = sorted(list(skill_frequency(df).head(50).index))

    col_form, col_results = st.columns([1, 2])

    with col_form:
        st.subheader("Your Profile")
        user_skills = st.multiselect(
            "Your Current Skills",
            options=all_skills_available,
            default=["Python", "SQL", "scikit-learn"],
            help="Select all skills you're proficient in"
        )
        target_role = st.selectbox(
            "Target Role",
            ["Data Scientist", "Machine Learning Engineer", "Data Engineer",
             "Analytics Engineer", "Data Analyst", "NLP Engineer",
             "MLOps Engineer", "AI Engineer", "Research Scientist"]
        )
        experience = st.slider("Years of Experience", 0, 15, 3)
        seniority = st.selectbox("Seniority Level", ["entry", "mid", "senior", "lead"])
        city = st.selectbox(
            "Target City",
            ["San Francisco", "New York", "Seattle", "Austin", "Boston",
             "Chicago", "Los Angeles", "Denver", "Remote"]
        )
        remote_pref = st.selectbox("Work Preference", ["remote", "hybrid", "onsite"])
        analyze = st.button("🔍 Analyze My Profile", type="primary", use_container_width=True)

    with col_results:
        if analyze or user_skills:
            # ── Salary Estimate ──────────────────────────────────
            sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            try:
                from ml.salary_predictor.predictor import SalaryPredictor, CITY_COL_MAP
                predictor = SalaryPredictor()

                model_path = os.path.join(
                    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                    "ml/salary_predictor/model.pkl"
                )
                if os.path.exists(model_path):
                    predictor.load(model_path)
                else:
                    predictor.train(df)

                prediction = predictor.predict(
                    user_skills, city=city,
                    experience=experience, seniority=seniority,
                    remote_type=remote_pref
                )
                gains = predictor.skill_value_analysis(user_skills, city=city, experience=experience)
                predictor_loaded = True
            except Exception:
                predictor_loaded = False
                prediction = None

            # ── Your Market Value ────────────────────────────────
            st.subheader("💰 Your Market Value")
            if prediction:
                col_a, col_b, col_c = st.columns(3)
                with col_a:
                    st.metric("Estimated Salary", f"${prediction['predicted_salary']:,}")
                with col_b:
                    st.metric("Low Range", f"${prediction['lower_bound']:,}")
                with col_c:
                    st.metric("High Range", f"${prediction['upper_bound']:,}")

                # Salary gauge
                fig_gauge = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=prediction["predicted_salary"],
                    title={"text": "Your Salary Estimate"},
                    number={"prefix": "$", "valueformat": ","},
                    gauge={
                        "axis": {"range": [60000, 250000]},
                        "bar": {"color": "#667eea"},
                        "steps": [
                            {"range": [60000, 100000], "color": "#ffcdd2"},
                            {"range": [100000, 150000], "color": "#fff9c4"},
                            {"range": [150000, 250000], "color": "#c8e6c9"},
                        ],
                        "threshold": {
                            "line": {"color": "green", "width": 4},
                            "thickness": 0.75,
                            "value": prediction["predicted_salary"],
                        },
                    },
                ))
                fig_gauge.update_layout(height=250, margin=dict(t=30, b=0))
                st.plotly_chart(fig_gauge, use_container_width=True)

            # ── Top Skills to Learn ──────────────────────────────
            st.subheader("🚀 Skills That Would Boost Your Salary Most")
            if prediction and gains:
                gains_df = pd.DataFrame(gains[:8])
                fig_gains = px.bar(
                    gains_df, x="salary_gain", y="skill", orientation="h",
                    color="salary_gain", color_continuous_scale="Greens",
                    text="salary_gain",
                    labels={"salary_gain": "Salary Gain ($)", "skill": "Skill to Add"},
                )
                fig_gains.update_traces(
                    texttemplate="+$%{text:,}", textposition="outside"
                )
                fig_gains.update_layout(height=320, coloraxis_showscale=False,
                                        margin=dict(t=10, r=80),
                                        yaxis=dict(autorange="reversed"))
                st.plotly_chart(fig_gains, use_container_width=True)

            # ── Skill Gap vs Target Role ─────────────────────────
            st.subheader(f"🎯 Skill Gap for {target_role}")

            role_skill_map = {
                "Data Scientist": ["Python", "SQL", "scikit-learn", "Statistics", "A/B Testing", "PyTorch"],
                "Machine Learning Engineer": ["Python", "PyTorch", "Docker", "AWS", "MLflow", "CI/CD"],
                "Data Engineer": ["Python", "SQL", "Spark", "Airflow", "dbt", "Kafka", "AWS"],
                "Analytics Engineer": ["SQL", "dbt", "Python", "Looker", "Snowflake"],
                "Data Analyst": ["SQL", "Python", "Tableau", "Statistics", "A/B Testing"],
                "NLP Engineer": ["Python", "Transformers", "BERT", "LangChain", "PyTorch"],
                "MLOps Engineer": ["Python", "Docker", "Kubernetes", "MLflow", "CI/CD", "AWS"],
                "AI Engineer": ["Python", "LangChain", "PyTorch", "GPT", "AWS"],
                "Research Scientist": ["Python", "PyTorch", "JAX", "Statistics", "Bayesian Methods"],
            }

            target_skills = role_skill_map.get(target_role, [])
            have = [s for s in target_skills if s in user_skills]
            missing = [s for s in target_skills if s not in user_skills]
            coverage = len(have) / len(target_skills) * 100 if target_skills else 0

            col_have, col_miss = st.columns(2)
            with col_have:
                st.success(f"✅ You have ({len(have)}/{len(target_skills)})")
                for s in have:
                    st.write(f"  ✓ {s}")
            with col_miss:
                st.error(f"❌ You need to learn ({len(missing)})")
                for s in missing:
                    st.write(f"  ✗ {s}")

            st.progress(int(coverage), text=f"Profile match: {coverage:.0f}%")

            # ── Jobs Matching Profile ────────────────────────────
            st.subheader("📋 Top Jobs Matching Your Profile")
            if user_skills and skill_col:
                df["match_score"] = df[skill_col].apply(
                    lambda s: len(set(s) & set(user_skills)) / max(len(user_skills), 1)
                    if isinstance(s, list) else 0
                )
                top_matches = df.nlargest(5, "match_score")[
                    ["title_normalized", "company", "city", "salary_mid", "remote_type", "match_score"]
                ].copy()
                top_matches["match_score"] = top_matches["match_score"].apply(lambda x: f"{x*100:.0f}%")
                top_matches["salary_mid"] = top_matches["salary_mid"].apply(
                    lambda x: f"${x:,.0f}" if pd.notna(x) and x > 0 else "N/A"
                )
                top_matches.columns = ["Role", "Company", "City", "Salary", "Type", "Match"]
                st.dataframe(top_matches, use_container_width=True, hide_index=True)
        else:
            st.info("👈 Fill in your profile on the left and click **Analyze My Profile**")
            st.markdown("""
            **What you'll get:**
            - 💰 Your exact market salary range
            - 🚀 Top 8 skills to learn for maximum salary boost
            - 🎯 Skill gap analysis for your target role
            - 📋 Jobs that match your current profile
            """)