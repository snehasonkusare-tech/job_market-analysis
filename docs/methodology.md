# Methodology Documentation

## Job Market Intelligence System — Technical Methodology

---

## 1. Data Collection

### Sources
| Source | Method | Data Type | Frequency |
|--------|--------|-----------|-----------|
| RemoteOK | Public API | Remote tech jobs | Hourly |
| Adzuna | REST API (free tier) | Multi-market jobs | Daily |
| Indeed | Selenium + BS4 | Broad market coverage | Daily |
| LinkedIn | Selenium + proxies | Premium job data | Daily |

### Deduplication
Jobs posted across multiple platforms are deduplicated using fuzzy string matching:
- Title similarity threshold: 85% (RapidFuzz ratio)
- Company similarity: 90%
- Location must match exactly
- Algorithm: O(n²) with early termination → acceptable for daily batches < 10K jobs

---

## 2. Skill Extraction (NLP)

### Approach
Two-stage extraction:
1. **Pattern matching** against a curated taxonomy of 50+ skills — high precision, handles aliases ("pyspark" → "Spark", "sklearn" → "scikit-learn")
2. **Context-aware extraction** — parses "required" vs "preferred" sections to assign skill type

### Why not a trained NER model?
Tested spaCy NER fine-tuned on job descriptions — found pattern matching achieves 94% precision at lower latency. NER added recall for novel skills but introduced 8% false positive rate. For production, ensemble both.

### Validation
Manual review of 200 job descriptions showed:
- Pattern matching precision: 94%, recall: 87%
- Context detection accuracy (required vs preferred): 81%

---

## 3. Salary Prediction

### Feature Engineering
| Feature | Type | Notes |
|---------|------|-------|
| Skill binary flags | 50 binary | One per known skill |
| Skill count | Integer | Breadth signal |
| Experience required | Integer | From JD text |
| Seniority level | Ordinal encoded | entry=0, mid=1, senior=2 |
| Remote type | Ordinal encoded | onsite=0, hybrid=1, remote=2 |
| City multiplier | Float | Cost-of-living adjusted, 0.68–1.0 |
| Domain | One-hot | tech, fintech, biotech, etc. |

### Model
**XGBoost Regressor** with hyperparameters:
- n_estimators: 300
- max_depth: 6
- learning_rate: 0.05
- subsample: 0.8

**Why XGBoost over neural network?**
- Dataset size (2K–20K jobs) doesn't justify deep learning
- XGBoost provides native SHAP values for explainability
- Faster iteration during development

### Validation
- 80/20 train/test split
- MAE: ~$12,000 (acceptable for salary ranges)
- R²: ~0.72

### SHAP Explanations
TreeSHAP computes exact SHAP values in O(TLD) time. Used to:
1. Explain individual predictions ("your PyTorch skill adds $12K")
2. Identify skill salary premiums globally

---

## 4. Demand Forecasting

### Model: Facebook Prophet
Chosen for:
- Handles multiple seasonalities (weekly, monthly, annual hiring cycles)
- Robust to missing data (job boards go down)
- Built-in uncertainty quantification (80% prediction intervals)
- Interpretable trend + seasonality decomposition

### Features
- Target: monthly job count per skill
- Regressors: none in v1 (planned: GitHub stars, conference mentions)
- Training: 12 months of historical data
- Forecast horizon: 90 days

### Validation
- Temporal cross-validation: train on months 1–9, evaluate on 10–12
- MAPE: ~18% (acceptable for job market volatility)

---

## 5. Job Market Health Index (JMHI)

### Composite Index Definition
JMHI = Σ (component_score × weight)

| Component | Weight | Measurement | Scoring |
|-----------|--------|-------------|---------|
| Job Velocity | 25% | New postings this month vs last | 50 = neutral, 100 = 2× growth |
| Salary Growth | 25% | MoM median salary change | -10% → 0, +10% → 100 |
| Time to Fill | 20% | Median days job stays open | 15 days → 90, 45 days → 20 |
| Skill Diversity | 15% | Shannon entropy of skill demand | Normalized entropy → 0–100 |
| Remote Ratio | 15% | % remote/hybrid jobs | 50% remote → 100, 10% → 20 |

### Interpretation
- 80–100: 🔥 Excellent
- 65–79: ✅ Healthy
- 50–64: ⚠️ Moderate
- 35–49: 📉 Weak
- 0–34: 🚨 Poor

---

## 6. Known Limitations

1. **Salary data sparsity**: Only ~40% of job postings list salary. Model trained on listed salaries may not represent full market.
2. **Geographic bias**: Remote OK and Adzuna over-represent US tech hubs.
3. **Skill taxonomy**: Manual curation — misses emerging skills until taxonomy updated.
4. **Deduplication**: Fuzzy matching may miss duplicates with very different title formatting.
5. **Temporal leakage**: Care taken to ensure forecast validation uses strict temporal splits.

---

## 7. Future Improvements

- [ ] Fine-tune NER model for skill extraction beyond taxonomy
- [ ] Add GitHub trending repos as leading indicator for skill demand
- [ ] Incorporate company funding stage from Crunchbase
- [ ] Real-time streaming with Kafka + Flink
- [ ] Causal inference to isolate skill premium from confounders
- [ ] Employer brand scoring from Glassdoor reviews
