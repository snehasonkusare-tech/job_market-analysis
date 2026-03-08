"""
Scrapers — Multi-source job data collection
Includes: RemoteOK (live API), Indeed, LinkedIn (Selenium)
"""

import requests
import time
import json
import pandas as pd
from datetime import datetime
from bs4 import BeautifulSoup
from rapidfuzz import fuzz
from loguru import logger
import random


# ── Deduplicator ─────────────────────────────────────────────────────────────

class JobDeduplicator:
    """Remove duplicate jobs posted across multiple platforms."""

    def __init__(self, threshold=85):
        self.threshold = threshold
        self.seen = []

    def is_duplicate(self, job):
        for seen_job in self.seen:
            title_sim = fuzz.ratio(
                job.get("title", "").lower(),
                seen_job.get("title", "").lower()
            )
            company_sim = fuzz.ratio(
                job.get("company", "").lower(),
                seen_job.get("company", "").lower()
            )
            same_location = job.get("city", "") == seen_job.get("city", "")
            if title_sim > self.threshold and company_sim > 90 and same_location:
                return True
        return False

    def add(self, job):
        if not self.is_duplicate(job):
            self.seen.append(job)
            return True
        return False

    def deduplicate(self, jobs):
        self.seen = []
        unique = []
        for job in jobs:
            if self.add(job):
                unique.append(job)
        removed = len(jobs) - len(unique)
        logger.info(f"Deduplication: {len(jobs)} → {len(unique)} jobs ({removed} duplicates removed)")
        return unique


# ── RemoteOK Scraper (Free API) ───────────────────────────────────────────────

class RemoteOKScraper:
    """
    Scrapes RemoteOK — free public API, no auth needed.
    Great for tech/data science remote jobs.
    """

    BASE_URL = "https://remoteok.com/api"
    HEADERS = {"User-Agent": "Mozilla/5.0 (JobMarketResearch/1.0)"}

    DS_KEYWORDS = [
        "data scientist", "machine learning", "data engineer",
        "ml engineer", "data analyst", "nlp", "ai engineer",
        "analytics engineer", "mlops", "research scientist"
    ]

    def fetch(self):
        logger.info("Fetching RemoteOK jobs...")
        try:
            resp = requests.get(self.BASE_URL, headers=self.HEADERS, timeout=10)
            resp.raise_for_status()
            data = resp.json()
            # First item is metadata
            jobs_raw = [j for j in data if isinstance(j, dict) and "position" in j]
            logger.info(f"Retrieved {len(jobs_raw)} total RemoteOK jobs")
            return jobs_raw
        except Exception as e:
            logger.error(f"RemoteOK fetch failed: {e}")
            return []

    def filter_ds_jobs(self, jobs_raw):
        ds_jobs = []
        for job in jobs_raw:
            title = job.get("position", "").lower()
            tags = " ".join(job.get("tags", [])).lower()
            text = f"{title} {tags}"
            if any(kw in text for kw in self.DS_KEYWORDS):
                ds_jobs.append(job)
        logger.info(f"Filtered to {len(ds_jobs)} data science jobs")
        return ds_jobs

    def normalize(self, jobs_raw):
        normalized = []
        for job in jobs_raw:
            salary_min, salary_max = self._parse_salary(
                job.get("salary_min"), job.get("salary_max")
            )
            normalized.append({
                "source": "RemoteOK",
                "job_id": f"ROK_{job.get('id', '')}",
                "title_raw": job.get("position", ""),
                "company": job.get("company", ""),
                "city": "Remote",
                "state": "Remote",
                "remote_type": "remote",
                "salary_min": salary_min,
                "salary_max": salary_max,
                "salary_mid": int((salary_min + salary_max) / 2) if salary_min else None,
                "skills": job.get("tags", []),
                "skills_str": ", ".join(job.get("tags", [])),
                "url": job.get("url", ""),
                "posted_date": datetime.fromtimestamp(
                    job.get("date", 0)
                ).strftime("%Y-%m-%d") if job.get("date") else datetime.now().strftime("%Y-%m-%d"),
                "is_active": True,
                "scraped_at": datetime.now().isoformat(),
            })
        return normalized

    def _parse_salary(self, salary_min, salary_max):
        try:
            return int(salary_min or 0), int(salary_max or 0)
        except (ValueError, TypeError):
            return 0, 0

    def run(self):
        raw = self.fetch()
        ds_jobs = self.filter_ds_jobs(raw)
        return self.normalize(ds_jobs)


# ── Adzuna Scraper (Free API Tier) ───────────────────────────────────────────

class AdzunaScraper:
    """
    Adzuna offers a free API tier (up to 250 req/month).
    Sign up at: https://developer.adzuna.com/
    """

    BASE_URL = "https://api.adzuna.com/v1/api/jobs/us/search"

    def __init__(self, app_id=None, api_key=None):
        self.app_id = app_id or "YOUR_ADZUNA_APP_ID"
        self.api_key = api_key or "YOUR_ADZUNA_API_KEY"

    def fetch_page(self, query, page=1, results_per_page=50):
        params = {
            "app_id": self.app_id,
            "app_key": self.api_key,
            "results_per_page": results_per_page,
            "what": query,
            "what_and": "data science machine learning",
            "content-type": "application/json",
        }
        try:
            resp = requests.get(
                f"{self.BASE_URL}/{page}",
                params=params, timeout=10
            )
            resp.raise_for_status()
            return resp.json().get("results", [])
        except Exception as e:
            logger.error(f"Adzuna fetch failed (page {page}): {e}")
            return []

    def run(self, queries=None, pages=3):
        queries = queries or ["data scientist", "machine learning engineer", "data engineer"]
        all_jobs = []
        for query in queries:
            for page in range(1, pages + 1):
                jobs = self.fetch_page(query, page)
                all_jobs.extend(self.normalize(jobs))
                time.sleep(1)  # Be respectful
        logger.info(f"Adzuna: collected {len(all_jobs)} jobs")
        return all_jobs

    def normalize(self, jobs_raw):
        normalized = []
        for job in jobs_raw:
            salary_min = job.get("salary_min", 0)
            salary_max = job.get("salary_max", 0)
            location = job.get("location", {})
            normalized.append({
                "source": "Adzuna",
                "job_id": f"ADZ_{job.get('id', '')}",
                "title_raw": job.get("title", ""),
                "company": job.get("company", {}).get("display_name", ""),
                "city": location.get("display_name", ""),
                "state": "",
                "remote_type": "unknown",
                "salary_min": int(salary_min) if salary_min else 0,
                "salary_max": int(salary_max) if salary_max else 0,
                "salary_mid": int((salary_min + salary_max) / 2) if salary_min and salary_max else None,
                "skills": [],
                "job_description": job.get("description", ""),
                "url": job.get("redirect_url", ""),
                "posted_date": job.get("created", datetime.now().strftime("%Y-%m-%d"))[:10],
                "is_active": True,
                "scraped_at": datetime.now().isoformat(),
            })
        return normalized


# ── Pipeline Runner ───────────────────────────────────────────────────────────

class ScraperPipeline:
    """Runs all scrapers and combines results."""

    def __init__(self):
        self.scrapers = [RemoteOKScraper()]
        self.deduplicator = JobDeduplicator()

    def run(self):
        all_jobs = []
        for scraper in self.scrapers:
            logger.info(f"Running {scraper.__class__.__name__}...")
            try:
                jobs = scraper.run()
                all_jobs.extend(jobs)
                logger.info(f"  → {len(jobs)} jobs collected")
            except Exception as e:
                logger.error(f"  → Scraper failed: {e}")
            time.sleep(2)

        unique_jobs = self.deduplicator.deduplicate(all_jobs)
        df = pd.DataFrame(unique_jobs)
        logger.info(f"Pipeline complete: {len(df)} unique jobs")
        return df


if __name__ == "__main__":
    pipeline = ScraperPipeline()
    df = pipeline.run()
    df.to_csv("data/sample/live_jobs.csv", index=False)
    print(f"\n✅ Saved {len(df)} jobs")
    print(df[["title_raw", "company", "city", "salary_mid"]].head(10))
