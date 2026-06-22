#!/usr/bin/env python3
"""CPU-only Redrob candidate ranker.

The ranking step is intentionally deterministic, local, and dependency-light.
It streams the candidate pool, scores profile/career/behavioral evidence, then
optionally applies a small local TF-IDF rerank to the strongest band.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import heapq
import json
import math
import re
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Iterable, Iterator


REFERENCE_DATE = date(2026, 6, 17)

REQUIRED_HEADER = ["candidate_id", "rank", "score", "reasoning"]

JD_QUERY = """
Senior AI Engineer founding team product engineer. Production embeddings
retrieval ranking search recommendation systems candidate matching hybrid
retrieval vector database BM25 dense retrieval learning to rank LLM reranking
Python evaluation NDCG MRR MAP offline online A/B tests recruiter engagement.
Pune Noida India hybrid startup shipper applied ML systems.
"""

SERVICE_COMPANIES = {
    "tcs",
    "infosys",
    "wipro",
    "accenture",
    "cognizant",
    "capgemini",
    "mindtree",
}

PRODUCT_COMPANIES = {
    "razorpay",
    "paytm",
    "zomato",
    "flipkart",
    "freshworks",
    "amazon",
    "netflix",
    "swiggy",
    "cred",
    "linkedin",
    "google",
    "uber",
    "salesforce",
    "apple",
    "meta",
    "sarvam ai",
    "observe.ai",
    "wysa",
    "niramai",
    "upgrad",
    "meesho",
    "dream11",
    "phonepe",
    "ola",
}

PRODUCT_INDUSTRIES = {
    "software",
    "saas",
    "fintech",
    "food delivery",
    "e-commerce",
    "ecommerce",
    "internet",
    "ai/ml",
    "ai services",
    "healthtech ai",
    "insurance tech",
    "edtech",
    "adtech",
    "transportation",
    "marketplace",
    "consumer electronics",
    "media",
}

PREFERRED_CITIES = {
    "pune": 6.0,
    "noida": 6.0,
    "delhi": 5.0,
    "gurgaon": 5.0,
    "gurugram": 5.0,
    "hyderabad": 5.0,
    "mumbai": 5.0,
    "bangalore": 5.0,
    "bengaluru": 5.0,
}

NON_TECH_TITLE_RE = re.compile(
    r"\b(marketing|hr|sales|accountant|support|graphic|civil|mechanical|"
    r"operations|content writer|customer support)\b"
)

AI_ROLE_RE = re.compile(
    r"\b(ai engineer|ml engineer|machine learning|applied ml|applied scientist|"
    r"data scientist|nlp engineer|recommendation systems|search|ranking|"
    r"relevance|retrieval)\b"
)

SENIOR_RE = re.compile(r"\b(senior|lead|staff|principal|founding)\b")

GOOD_BACKEND_RE = re.compile(r"\b(backend|data engineer|software engineer|platform)\b")

CAREER_PHRASES = [
    ("candidate-jd matching", "candidate-JD matching", 9.0),
    ("candidate jd matching", "candidate-JD matching", 9.0),
    ("hybrid retrieval", "hybrid retrieval", 8.5),
    ("hybrid search", "hybrid search", 8.0),
    ("ranking pipeline", "ranking pipeline", 8.0),
    ("learning-to-rank", "learning-to-rank", 7.5),
    ("learning to rank", "learning-to-rank", 7.5),
    ("semantic search", "semantic search", 7.0),
    ("embedding-based search", "embedding-based search", 7.0),
    ("embedding based search", "embedding-based search", 7.0),
    ("dense retrieval", "dense retrieval", 6.5),
    ("vector search", "vector search", 6.5),
    ("recommendation system", "recommendation systems", 6.5),
    ("recommendation systems", "recommendation systems", 6.5),
    ("recommender", "recommendation systems", 5.5),
    ("information retrieval", "information retrieval", 5.5),
    ("bm25", "BM25", 4.5),
    ("faiss", "FAISS", 4.5),
    ("qdrant", "Qdrant", 4.0),
    ("milvus", "Milvus", 4.0),
    ("pinecone", "Pinecone", 4.0),
    ("weaviate", "Weaviate", 4.0),
    ("opensearch", "OpenSearch", 4.0),
    ("elasticsearch", "Elasticsearch", 4.0),
    ("pgvector", "pgvector", 3.5),
    ("reranker", "reranking", 3.5),
    ("re-ranker", "reranking", 3.5),
    ("rag-based ranking", "RAG ranking", 5.0),
    ("rag based ranking", "RAG ranking", 5.0),
    ("retrieval augmented", "RAG", 4.0),
]

PRODUCTION_PHRASES = [
    ("production", "production deployment", 5.0),
    ("deployed", "deployment", 4.0),
    ("shipped", "shipped product", 4.0),
    ("serving", "serving live traffic", 3.0),
    ("real users", "real users", 4.0),
    ("live a/b", "live A/B test", 4.0),
    ("latency", "latency ownership", 2.5),
    ("p95", "p95 latency", 2.5),
    ("queries per month", "query scale", 3.5),
    ("qps", "query scale", 3.0),
    ("index refresh", "index operations", 3.5),
    ("embedding drift", "embedding drift", 4.0),
    ("regression", "quality regression", 2.5),
    ("monitoring", "monitoring", 2.0),
]

EVAL_PHRASES = [
    ("ndcg", "NDCG", 5.0),
    ("mrr", "MRR", 4.5),
    ("map", "MAP", 3.5),
    ("recall@k", "recall@K", 3.5),
    ("offline evaluation", "offline evaluation", 4.5),
    ("online evaluation", "online evaluation", 4.5),
    ("eval harness", "eval harness", 4.0),
    ("evaluation framework", "evaluation framework", 4.0),
    ("a/b test", "A/B testing", 4.0),
    ("ab test", "A/B testing", 4.0),
    ("recruiter engagement", "recruiter engagement metrics", 4.0),
    ("human-in-the-loop", "human review loop", 2.0),
]

SHIPPER_PHRASES = [
    ("first 90 days", "startup ramp", 1.0),
    ("built from scratch", "built from scratch", 3.0),
    ("migration", "migration ownership", 2.0),
    ("owned", "ownership", 2.0),
    ("led", "leadership", 2.0),
    ("mentored", "mentoring", 1.5),
    ("closely with product", "product collaboration", 2.5),
    ("recruiter-facing", "recruiter workflow", 3.0),
    ("candidate profiles", "candidate search domain", 3.0),
    ("shortlist", "recruiter workflow", 2.0),
]

DEMO_ONLY_PHRASES = [
    "chatgpt for productivity",
    "curious about ai",
    "ai tools could augment",
    "langchain tutorial",
    "demo",
    "kaggle competitions",
    "self-directed ml projects",
]

RESEARCH_ONLY_PHRASES = [
    "academic lab",
    "research-only",
    "research only",
    "published papers",
    "papers",
    "conference",
]

SKILL_WEIGHTS = {
    "python": 6.0,
    "information retrieval": 5.0,
    "learning to rank": 5.0,
    "recommendation systems": 4.8,
    "semantic search": 4.7,
    "vector search": 4.7,
    "embeddings": 4.5,
    "bm25": 4.2,
    "faiss": 4.0,
    "opensearch": 3.6,
    "elasticsearch": 3.6,
    "qdrant": 3.6,
    "milvus": 3.6,
    "pinecone": 3.6,
    "weaviate": 3.6,
    "pgvector": 3.3,
    "sentence transformers": 3.2,
    "nlp": 3.0,
    "llms": 2.8,
    "fine-tuning llms": 2.8,
    "lora": 2.2,
    "qlora": 2.2,
    "peft": 2.0,
    "machine learning": 3.0,
    "mlops": 2.8,
    "kubeflow": 2.0,
    "mlflow": 2.0,
    "bentoml": 1.8,
    "pytorch": 2.2,
    "tensorflow": 2.0,
    "scikit-learn": 1.8,
}

AI_SKILL_TERMS = {
    "nlp",
    "llms",
    "fine-tuning llms",
    "lora",
    "qlora",
    "gan",
    "gans",
    "speech recognition",
    "asr",
    "tts",
    "image classification",
    "computer vision",
    "object detection",
    "diffusion models",
    "rag",
    "langchain",
    "llamaindex",
    "embeddings",
    "vector search",
    "semantic search",
}

PROFICIENCY_MULTIPLIER = {
    "beginner": 0.55,
    "intermediate": 0.75,
    "advanced": 1.0,
    "expert": 1.2,
}


@dataclass(order=True)
class HeapEntry:
    sort_score: float
    candidate_id: str
    scored: "ScoredCandidate" = field(compare=False)


@dataclass
class ScoredCandidate:
    candidate_id: str
    candidate: dict[str, Any]
    raw_score: float
    final_score: float
    facts: dict[str, Any]
    document: str


def normalize_text(value: Any) -> str:
    text = "" if value is None else str(value)
    text = text.lower()
    text = re.sub(r"[^a-z0-9@.+#/ -]+", " ", text)
    text = text.replace("_", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def unique_in_order(values: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for value in values:
        if value and value not in seen:
            out.append(value)
            seen.add(value)
    return out


def bounded_log(value: float, scale: float) -> float:
    if value <= 0:
        return 0.0
    return min(1.0, math.log1p(value) / math.log1p(scale))


def iter_candidates(path: str | Path, limit: int | None = None) -> Iterator[dict[str, Any]]:
    """Yield candidates from JSONL, gzipped JSONL, or a JSON array."""

    source = Path(path)
    emitted = 0

    if source.suffix.lower() == ".json":
        with source.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        if not isinstance(payload, list):
            raise ValueError(f"{source} must contain a JSON array")
        for candidate in payload:
            yield candidate
            emitted += 1
            if limit is not None and emitted >= limit:
                return
        return

    opener = gzip.open if source.suffix.lower() == ".gz" else open
    with opener(source, "rt", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            yield json.loads(line)
            emitted += 1
            if limit is not None and emitted >= limit:
                return


def text_views(candidate: dict[str, Any]) -> tuple[str, str, str, str]:
    profile = candidate.get("profile", {})
    jobs = candidate.get("career_history", [])
    skills = candidate.get("skills", [])
    education = candidate.get("education", [])
    certs = candidate.get("certifications", [])

    profile_parts = [
        profile.get("headline", ""),
        profile.get("summary", ""),
        profile.get("current_title", ""),
        profile.get("current_company", ""),
        profile.get("current_industry", ""),
        profile.get("location", ""),
        profile.get("country", ""),
    ]
    career_parts: list[str] = []
    for job in jobs:
        career_parts.extend(
            [
                job.get("title", ""),
                job.get("company", ""),
                job.get("industry", ""),
                job.get("description", ""),
            ]
        )
    skill_parts = [skill.get("name", "") for skill in skills]
    edu_parts: list[str] = []
    for item in education:
        edu_parts.extend(
            [
                item.get("institution", ""),
                item.get("degree", ""),
                item.get("field_of_study", ""),
                item.get("tier", ""),
            ]
        )
    for cert in certs:
        edu_parts.extend([cert.get("name", ""), cert.get("issuer", "")])

    profile_text = normalize_text(" ".join(profile_parts))
    career_text = normalize_text(" ".join(career_parts))
    skill_text = normalize_text(" ".join(skill_parts))
    document = " ".join([profile_text, career_text, career_text, skill_text, " ".join(edu_parts)])
    return profile_text, career_text, skill_text, normalize_text(document)


def phrase_score(text: str, phrases: list[tuple[str, str, float]], cap: float) -> tuple[float, list[str]]:
    score = 0.0
    labels: list[str] = []
    for phrase, label, weight in phrases:
        if phrase in text:
            score += weight
            labels.append(label)
    return min(score, cap), unique_in_order(labels)


def title_score(profile: dict[str, Any], profile_text: str, career_text: str) -> tuple[float, dict[str, Any]]:
    current_title = normalize_text(profile.get("current_title", ""))
    headline = normalize_text(profile.get("headline", ""))
    title_blob = f"{current_title} {headline}"
    facts: dict[str, Any] = {}

    score = 0.0
    if "recommendation systems" in title_blob:
        score = 23.0
    elif any(term in title_blob for term in ["search", "ranking", "retrieval", "relevance"]):
        score = 22.0
    elif any(term in title_blob for term in ["senior ai engineer", "lead ai engineer", "staff ai engineer"]):
        score = 22.0
    elif any(term in title_blob for term in ["senior machine learning", "staff machine learning", "lead machine learning"]):
        score = 20.5
    elif any(term in title_blob for term in ["senior nlp", "lead nlp", "applied ml"]):
        score = 20.0
    elif AI_ROLE_RE.search(title_blob):
        score = 17.0
    elif GOOD_BACKEND_RE.search(title_blob) and any(term in career_text for term in ["ml", "model", "feature pipeline", "spark"]):
        score = 8.0
    elif GOOD_BACKEND_RE.search(title_blob):
        score = 4.0

    if SENIOR_RE.search(title_blob) and score:
        score += 2.0
        facts["seniority"] = True

    if NON_TECH_TITLE_RE.search(title_blob):
        facts["non_tech_title"] = True

    facts["title_score"] = score
    return min(score, 24.0), facts


def experience_score(years: float) -> float:
    if 5.0 <= years <= 9.0:
        return 13.0 - min(5.0, abs(years - 7.0) * 1.2)
    if 4.0 <= years < 5.0:
        return 6.5
    if 9.0 < years <= 11.0:
        return 6.0
    if 3.0 <= years < 4.0:
        return 2.0
    if 11.0 < years <= 13.0:
        return 1.0
    if years > 13.0:
        return -7.0
    return -8.0


def skill_score(candidate: dict[str, Any]) -> tuple[float, dict[str, Any]]:
    skills = candidate.get("skills", [])
    signals = candidate.get("redrob_signals", {})
    assessments = {
        normalize_text(name): float(score)
        for name, score in signals.get("skill_assessment_scores", {}).items()
        if isinstance(score, (int, float))
    }

    total = 0.0
    matched: list[str] = []
    ai_skill_count = 0
    suspicious_expert_count = 0
    duration_overrun_count = 0
    years = float(candidate.get("profile", {}).get("years_of_experience") or 0.0)

    for skill in skills:
        name = skill.get("name", "")
        key = normalize_text(name)
        duration = float(skill.get("duration_months") or 0)
        endorsements = float(skill.get("endorsements") or 0)
        proficiency = normalize_text(skill.get("proficiency", ""))
        proficiency_mult = PROFICIENCY_MULTIPLIER.get(proficiency, 0.7)

        if key in AI_SKILL_TERMS or any(term in key for term in AI_SKILL_TERMS):
            ai_skill_count += 1

        if proficiency == "expert" and duration <= 3:
            suspicious_expert_count += 1
        if years and duration > years * 12 + 18:
            duration_overrun_count += 1

        weight = 0.0
        if key in SKILL_WEIGHTS:
            weight = SKILL_WEIGHTS[key]
        else:
            for term, term_weight in SKILL_WEIGHTS.items():
                if term in key:
                    weight = max(weight, term_weight * 0.9)

        if not weight:
            continue

        trust = 0.65 + 0.25 * min(1.0, duration / 48.0) + 0.15 * bounded_log(endorsements, 60)
        assessment_bonus = 0.0
        if key in assessments:
            assess_score = assessments[key]
            if key in {"python", "information retrieval", "learning to rank", "recommendation systems", "semantic search", "vector search", "machine learning"}:
                if assess_score >= 80:
                    assessment_bonus = 2.0
                elif assess_score >= 70:
                    assessment_bonus = 1.0
                else:
                    assessment_bonus = max(0.0, (assess_score - 60.0) / 40.0) * 0.6
            else:
                assessment_bonus = max(0.0, (assess_score - 60.0) / 40.0) * 0.6

        total += weight * proficiency_mult * trust + assessment_bonus
        matched.append(name)

    facts = {
        "matched_skills": unique_in_order(matched),
        "ai_skill_count": ai_skill_count,
        "suspicious_expert_count": suspicious_expert_count,
        "duration_overrun_count": duration_overrun_count,
    }
    return min(total, 28.0), facts


def company_score(candidate: dict[str, Any]) -> tuple[float, dict[str, Any]]:
    profile = candidate.get("profile", {})
    jobs = candidate.get("career_history", [])
    companies = [normalize_text(job.get("company", "")) for job in jobs]
    industries = [normalize_text(job.get("industry", "")) for job in jobs]
    current_company = normalize_text(profile.get("current_company", ""))
    current_industry = normalize_text(profile.get("current_industry", ""))
    all_companies = [value for value in companies + [current_company] if value]
    all_industries = [value for value in industries + [current_industry] if value]

    score = 0.0
    product_hits = [
        company
        for company in all_companies
        if any(product in company for product in PRODUCT_COMPANIES)
    ]
    industry_hits = [
        industry
        for industry in all_industries
        if any(product in industry for product in PRODUCT_INDUSTRIES)
    ]
    services_only = bool(all_companies) and all(
        any(service == company or service in company for service in SERVICE_COMPANIES)
        for company in all_companies
    )

    if product_hits:
        score += min(7.0, 3.0 + len(set(product_hits)) * 2.0)
    if industry_hits:
        score += min(5.0, 2.0 + len(set(industry_hits)) * 1.2)
    if services_only and not industry_hits:
        score -= 12.0
    elif current_industry in {"it services", "consulting"}:
        score -= 3.0

    facts = {
        "product_companies": unique_in_order(product_hits),
        "product_industries": unique_in_order(industry_hits),
        "services_only": services_only,
    }
    return score, facts


def location_score(candidate: dict[str, Any]) -> tuple[float, dict[str, Any]]:
    profile = candidate.get("profile", {})
    signals = candidate.get("redrob_signals", {})
    country = normalize_text(profile.get("country", ""))
    location = normalize_text(profile.get("location", ""))
    willing = bool(signals.get("willing_to_relocate"))
    preferred_mode = normalize_text(signals.get("preferred_work_mode", ""))

    score = 0.0
    city_match = ""
    if country == "india":
        score += 6.0
        city_bonus = 2.0
        for city, bonus in PREFERRED_CITIES.items():
            if city in location:
                city_bonus = bonus
                city_match = city
                break
        score += city_bonus
    else:
        score -= 12.0
        if willing:
            score += 5.0

    if willing:
        score += 3.0
    if preferred_mode in {"hybrid", "onsite", "flexible"}:
        score += 1.0
    elif preferred_mode == "remote" and city_match not in {"pune", "noida"}:
        score -= 0.5

    facts = {
        "city_match": city_match,
        "country": profile.get("country", ""),
        "location": profile.get("location", ""),
        "willing_to_relocate": willing,
    }
    return score, facts


def days_since(date_value: str | None) -> int | None:
    if not date_value:
        return None
    try:
        return (REFERENCE_DATE - date.fromisoformat(date_value)).days
    except ValueError:
        return None


def behavior_score(candidate: dict[str, Any]) -> tuple[float, dict[str, Any]]:
    signals = candidate.get("redrob_signals", {})
    score = 0.0

    active_days = days_since(signals.get("last_active_date"))
    if active_days is None:
        score -= 1.0
    elif active_days <= 14:
        score += 4.0
    elif active_days <= 30:
        score += 3.0
    elif active_days <= 60:
        score += 1.5
    elif active_days <= 120:
        score += 0.3
    elif active_days <= 180:
        score -= 2.0
    else:
        score -= 6.0

    if signals.get("open_to_work_flag"):
        score += 3.0

    response_rate = float(signals.get("recruiter_response_rate") or 0.0)
    score += response_rate * 6.0

    response_time = float(signals.get("avg_response_time_hours") or 999.0)
    if response_time <= 24:
        score += 2.0
    elif response_time <= 72:
        score += 0.8
    elif response_time > 168:
        score -= 3.0
    elif response_time > 120:
        score -= 1.5

    notice = int(signals.get("notice_period_days") or 0)
    if notice <= 30:
        score += 4.0
    elif notice <= 60:
        score += 1.0
    elif notice <= 90:
        score -= 1.0
    else:
        score -= 5.0

    github = float(signals.get("github_activity_score") or -1.0)
    if github >= 80:
        score += 3.0
    elif github >= 50:
        score += 2.0
    elif github >= 20:
        score += 0.5
    elif github < 0:
        score -= 1.0

    interview_completion = float(signals.get("interview_completion_rate") or 0.0)
    score += interview_completion * 2.0

    offer_acceptance = float(signals.get("offer_acceptance_rate") or -1.0)
    if offer_acceptance >= 0:
        score += offer_acceptance * 1.5

    profile_completeness = float(signals.get("profile_completeness_score") or 0.0)
    if profile_completeness >= 80:
        score += 1.0
    elif profile_completeness < 40:
        score -= 1.5

    saved = float(signals.get("saved_by_recruiters_30d") or 0)
    score += min(2.0, bounded_log(saved, 20) * 2.0)

    if signals.get("verified_email"):
        score += 0.4
    if signals.get("verified_phone"):
        score += 0.4
    if signals.get("linkedin_connected"):
        score += 0.4

    facts = {
        "active_days": active_days,
        "response_rate": response_rate,
        "response_time": response_time,
        "notice": notice,
        "github": github,
        "open_to_work": bool(signals.get("open_to_work_flag")),
        "interview_completion": interview_completion,
    }
    return score, facts


# Helper functions for honeypot and scoring refinements
def parse_date(d_str: str | None) -> date | None:
    if not d_str:
        return None
    try:
        return date.fromisoformat(d_str)
    except ValueError:
        return None


CS_KEYWORDS = {
    "computer science", "computer engineering", "information technology",
    "artificial intelligence", "machine learning", "data science",
    "nlp", "deep learning", "cs", "it", "cse", "ds", "ai", "ml",
    "software engineering", "computer applications"
}


def is_cs_field(text: str) -> bool:
    text_lower = text.lower()
    for kw in CS_KEYWORDS:
        pattern = r'\b' + re.escape(kw) + r'\b'
        if re.search(pattern, text_lower):
            return True
    return False


def education_score(candidate: dict[str, Any], career_evidence_count: int) -> tuple[float, dict[str, Any]]:
    education = candidate.get("education", [])
    score = 0.0
    cs_tier_1 = False
    cs_tier_2 = False
    cs_tier_3_4 = False
    
    inst_name = ""
    deg_name = ""
    field_name = ""
    tier_name = ""
    
    for item in education:
        inst = item.get("institution", "")
        deg = item.get("degree", "")
        field = item.get("field_of_study", "")
        tier = item.get("tier", "")
        
        if is_cs_field(field) or is_cs_field(deg):
            if tier == "tier_1":
                cs_tier_1 = True
                inst_name = inst
                deg_name = deg
                field_name = field
                tier_name = tier
            elif tier == "tier_2":
                cs_tier_2 = True
                if not cs_tier_1:
                    inst_name = inst
                    deg_name = deg
                    field_name = field
                    tier_name = tier
            elif tier in {"tier_3", "tier_4"}:
                cs_tier_3_4 = True
                if not cs_tier_1 and not cs_tier_2:
                    inst_name = inst
                    deg_name = deg
                    field_name = field
                    tier_name = tier
                    
    if cs_tier_1:
        score = 3.0
    elif cs_tier_2:
        score = 1.5
        
    if len(education) > 0 and not (cs_tier_1 or cs_tier_2 or cs_tier_3_4) and career_evidence_count < 2:
        score -= 3.0
        
    facts = {
        "has_cs_degree": cs_tier_1 or cs_tier_2 or cs_tier_3_4,
        "cs_degree_institution": inst_name,
        "cs_degree_degree": deg_name,
        "cs_degree_field": field_name,
        "cs_degree_tier": tier_name,
    }
    return score, facts


def certification_score(candidate: dict[str, Any]) -> tuple[float, list[str]]:
    certs = candidate.get("certifications", [])
    score = 0.0
    matched = []
    for cert in certs:
        name = normalize_text(cert.get("name", ""))
        if any(term in name for term in ["machine learning", "ml", "nlp", "tensorflow", "pytorch", "deep learning"]):
            score = 1.5
            matched.append(cert.get("name"))
    return score, matched


def score_career_narratives(
    candidate: dict[str, Any],
    profile_text: str
) -> tuple[dict[str, float], dict[str, list[str]]]:
    scores = {"career": 0.0, "production": 0.0, "eval": 0.0, "shipper": 0.0}
    matched_labels = {"career": [], "production": [], "eval": [], "shipper": []}
    
    jobs = candidate.get("career_history", [])
    
    # Pre-normalize jobs once
    normalized_jobs = []
    for idx, job in enumerate(jobs):
        is_current = job.get("is_current", False)
        is_recent = is_current or (idx == 0)
        mult = 2.0 if is_recent else 1.0
        
        job_parts = [
            job.get("title", ""),
            job.get("company", ""),
            job.get("industry", ""),
            job.get("description", ""),
        ]
        job_text = normalize_text(" ".join(job_parts))
        normalized_jobs.append((job_text, mult))
    
    for category, phrases in [
        ("career", CAREER_PHRASES),
        ("production", PRODUCTION_PHRASES),
        ("eval", EVAL_PHRASES),
        ("shipper", SHIPPER_PHRASES),
    ]:
        for phrase, label, weight in phrases:
            max_mult = 0.0
            
            if phrase in profile_text:
                max_mult = max(max_mult, 2.0)
                
            for job_text, mult in normalized_jobs:
                if phrase in job_text:
                    max_mult = max(max_mult, mult)
            
            if max_mult > 0.0:
                scores[category] += weight * max_mult
                matched_labels[category].append(label)
                
    scores["career"] = min(scores["career"], 42.0)
    scores["production"] = min(scores["production"], 18.0)
    scores["eval"] = min(scores["eval"], 18.0)
    scores["shipper"] = min(scores["shipper"], 10.0)
    
    for k in matched_labels:
        matched_labels[k] = unique_in_order(matched_labels[k])
        
    return scores, matched_labels


def honeypot_check(candidate: dict[str, Any], facts: dict[str, Any]) -> tuple[float, list[str]]:
    profile = candidate.get("profile", {})
    years = float(profile.get("years_of_experience") or 0.0)
    skills = candidate.get("skills", [])
    jobs = candidate.get("career_history", [])
    
    honeypot_reasons = []
    
    suspicious_experts = int(facts.get("suspicious_expert_count", 0))
    if suspicious_experts >= 3:
        honeypot_reasons.append("expert skills with near-zero duration")
        
    overruns = int(facts.get("duration_overrun_count", 0))
    if overruns >= 4:
        honeypot_reasons.append("skill durations exceed career length")
        
    job_duration_anomalies = 0
    for job in jobs:
        start = parse_date(job.get("start_date"))
        end = parse_date(job.get("end_date"))
        is_curr = job.get("is_current")
        
        if not end and (is_curr or job.get("end_date") is None):
            end = REFERENCE_DATE
            
        claimed_dur = float(job.get("duration_months") or 0)
        if start and end:
            cal_months = (end.year - start.year) * 12 + (end.month - start.month) + 1
            if claimed_dur > cal_months + 6:
                job_duration_anomalies += 1
                
    if job_duration_anomalies > 0:
        honeypot_reasons.append("job claimed duration exceeds calendar dates")
        
    total_job_months = sum(float(job.get("duration_months") or 0) for job in jobs)
    if years and total_job_months > max(years * 12 * 1.5, years * 12 + 36):
        honeypot_reasons.append("total job durations exceed experience")
        
    expert_skills = [s for s in skills if s.get("proficiency", "").lower() == "expert"]
    if len(expert_skills) >= 8 and all(float(s.get("endorsements") or 0) == 0 for s in expert_skills):
        honeypot_reasons.append("many expert skills with zero endorsements")
        
    ai_skill_count = int(facts.get("ai_skill_count", 0))
    career_evidence_count = len(facts.get("career_evidence", []))
    if ai_skill_count >= 8 and career_evidence_count == 0:
        honeypot_reasons.append("high AI skill count with no career evidence")
        
    for job in jobs:
        claimed_dur = float(job.get("duration_months") or 0)
        if years and claimed_dur > years * 12 + 6:
            honeypot_reasons.append("single job duration exceeds total experience")
            break
            
    penalty = 0.0
    if honeypot_reasons:
        penalty = 150.0
        
    return penalty, honeypot_reasons


def get_most_relevant_job(candidate: dict[str, Any]) -> dict[str, Any] | None:
    jobs = candidate.get("career_history", [])
    if not jobs:
        return None
    
    best_job = None
    max_matches = -1
    
    for job in jobs:
        job_parts = [
            job.get("title", ""),
            job.get("company", ""),
            job.get("description", ""),
        ]
        job_text = normalize_text(" ".join(job_parts))
        
        matches = 0
        for category, phrases in [
            ("career", CAREER_PHRASES),
            ("production", PRODUCTION_PHRASES),
            ("eval", EVAL_PHRASES),
        ]:
            for phrase, _, _ in phrases:
                if phrase in job_text:
                    matches += 1
        
        if matches > max_matches:
            max_matches = matches
            best_job = job
            
    return best_job if best_job else jobs[0]


def get_production_achievement(job: dict[str, Any] | None) -> str:
    if not job:
        return ""
    desc = job.get("description", "")
    sentences = re.split(r"(?<=[.!?])\s+", desc)
    for sent in sentences:
        sent_lower = sent.lower()
        if any(action in sent_lower for action in ["shipped", "deployed", "built", "implemented", "designed", "launched", "owned", "developed", "led", "created", "scaled"]):
            if any(keyword in sent_lower for keyword in ["retrieval", "search", "ranking", "recommendation", "embeddings", "vector", "bm25", "dense", "learning to rank", "learning-to-rank", "ndcg", "mrr", "a/b", "map"]):
                sent = sent.strip()
                if len(sent) > 100:
                    sent = sent[:97] + "..."
                return sent
    return ""


def risk_penalty(
    candidate: dict[str, Any],
    profile_text: str,
    career_text: str,
    facts: dict[str, Any],
) -> tuple[float, list[str]]:
    profile = candidate.get("profile", {})
    jobs = candidate.get("career_history", [])
    title_blob = normalize_text(f"{profile.get('current_title', '')} {profile.get('headline', '')}")
    narrative_text = f"{profile_text} {career_text}"

    penalty = 0.0
    risks: list[str] = []
    ai_skill_count = int(facts.get("ai_skill_count", 0))
    career_evidence_count = len(facts.get("career_evidence", []))
    production_count = len(facts.get("production_evidence", []))

    if NON_TECH_TITLE_RE.search(title_blob) and ai_skill_count >= 5:
        penalty += 32.0
        risks.append("non-tech title with many AI skills")
    elif NON_TECH_TITLE_RE.search(title_blob) and ai_skill_count >= 3 and career_evidence_count < 2:
        penalty += 18.0
        risks.append("AI keyword stuffing risk")

    if any(phrase in narrative_text for phrase in DEMO_ONLY_PHRASES) and production_count == 0:
        penalty += 10.0
        risks.append("demo-only AI signal")

    if any(phrase in narrative_text for phrase in RESEARCH_ONLY_PHRASES) and production_count == 0:
        penalty += 10.0
        risks.append("research-only profile")

    if "computer vision" in narrative_text and "information retrieval" not in narrative_text and "retrieval" not in narrative_text:
        penalty += 4.0
        risks.append("CV-heavy without IR evidence")
    if "speech recognition" in narrative_text and "retrieval" not in narrative_text and "ranking" not in narrative_text:
        penalty += 4.0
        risks.append("speech-heavy without IR evidence")

    if facts.get("services_only") and career_evidence_count < 3:
        penalty += 5.0
        risks.append("services-only career")

    if int(facts.get("suspicious_expert_count", 0)) >= 3:
        penalty += 25.0
        risks.append("implausible expert skills")
    if int(facts.get("duration_overrun_count", 0)) >= 4:
        penalty += 20.0
        risks.append("skill durations exceed career")

    active_days = facts.get("active_days")
    response_rate = float(facts.get("response_rate") or 0.0)
    if active_days is not None and active_days > 180 and response_rate < 0.20:
        penalty += 12.0
        risks.append("stale and low response")
    elif active_days is not None and active_days > 120 and response_rate < 0.30:
        penalty += 6.0
        risks.append("availability concern")

    durations = [int(job.get("duration_months") or 0) for job in jobs if job.get("duration_months") is not None]
    senior_jobs = [
        job
        for job in jobs
        if SENIOR_RE.search(normalize_text(job.get("title", "")))
    ]
    if len(durations) >= 3:
        average_duration = sum(durations) / len(durations)
        if average_duration < 14:
            penalty += 20.0
            risks.append("severe title-hopping (avg tenure < 14 months)")
        elif average_duration < 18:
            penalty += 12.0
            risks.append("title-hopping risk (avg tenure < 18 months)")
        elif average_duration < 20 and len(senior_jobs) >= 2:
            penalty += 5.0
            risks.append("title-hopping risk")

    years = float(profile.get("years_of_experience") or 0.0)
    if years > 13.0 and not any(term in title_blob for term in ["founding", "hands-on", "engineer"]):
        penalty += 4.0
        risks.append("outside seniority band")

    return penalty, unique_in_order(risks)


def score_candidate(candidate: dict[str, Any]) -> ScoredCandidate:
    candidate_id = candidate.get("candidate_id", "")
    profile = candidate.get("profile", {})
    profile_text, career_text, skill_text, document = text_views(candidate)

    facts: dict[str, Any] = {}
    score = 0.0

    role_score, role_facts = title_score(profile, profile_text, career_text)
    score += role_score
    facts.update(role_facts)

    years = float(profile.get("years_of_experience") or 0.0)
    score += experience_score(years)

    narrative_scores, narrative_evidence = score_career_narratives(candidate, profile_text)
    score += sum(narrative_scores.values())
    facts["career_evidence"] = narrative_evidence["career"]
    facts["production_evidence"] = narrative_evidence["production"]
    facts["eval_evidence"] = narrative_evidence["eval"]
    facts["shipper_evidence"] = narrative_evidence["shipper"]

    jobs = candidate.get("career_history", [])
    has_recent_relevant_job = False
    has_any_relevant_job = False
    
    for idx, job in enumerate(jobs):
        job_parts = [
            job.get("title", ""),
            job.get("company", ""),
            job.get("industry", ""),
            job.get("description", ""),
        ]
        job_text = normalize_text(" ".join(job_parts))
        
        has_phrases = False
        for category, phrases in [
            ("career", CAREER_PHRASES),
            ("production", PRODUCTION_PHRASES),
            ("eval", EVAL_PHRASES),
            ("shipper", SHIPPER_PHRASES),
        ]:
            if any(phrase in job_text for phrase, _, _ in phrases):
                has_phrases = True
                break
                
        if has_phrases:
            has_any_relevant_job = True
            end = parse_date(job.get("end_date"))
            if job.get("is_current") or end is None:
                has_recent_relevant_job = True
            elif end:
                days = (REFERENCE_DATE - end).days
                if days <= 5 * 365:
                    has_recent_relevant_job = True
                    
    if any(phrase in profile_text for phrases in [CAREER_PHRASES, PRODUCTION_PHRASES, EVAL_PHRASES, SHIPPER_PHRASES] for phrase, _, _ in phrases):
        has_recent_relevant_job = True
        has_any_relevant_job = True
        
    stale_experience = has_any_relevant_job and not has_recent_relevant_job
    if stale_experience:
        score -= 10.0
        facts["stale_experience"] = True

    skill_component, skill_facts = skill_score(candidate)
    score += skill_component
    facts.update(skill_facts)

    company_component, company_facts = company_score(candidate)
    score += company_component
    facts.update(company_facts)

    location_component, location_facts = location_score(candidate)
    score += location_component
    facts.update(location_facts)

    behavior_component, behavior_facts = behavior_score(candidate)
    score += behavior_component
    facts.update(behavior_facts)

    edu_component, edu_facts = education_score(candidate, len(narrative_evidence["career"]))
    score += edu_component
    facts.update(edu_facts)

    cert_component, cert_matched = certification_score(candidate)
    score += cert_component
    facts["certifications_matched"] = cert_matched

    signals = candidate.get("redrob_signals", {})
    salary_range = signals.get("expected_salary_range_inr_lpa") or {}
    sal_min = float(salary_range.get("min") or 0.0)
    sal_max = float(salary_range.get("max") or 0.0)
    if sal_max > 70.0:
        score -= 3.0
        facts["high_salary_concern"] = True
    elif sal_min > 0.0 and sal_max > 0.0 and sal_max < 15.0:
        score -= 3.0
        facts["low_salary_concern"] = True

    github = float(signals.get("github_activity_score") or -1.0)
    if github >= 40.0:
        score += 3.0
        facts["active_github"] = True

    title_blob = normalize_text(f"{profile.get('current_title', '')} {profile.get('headline', '')}")
    is_lead_arch = any(term in title_blob for term in ["architect", "tech lead", "technical lead", "director", "manager", "vp", "head"])
    has_hands_on_evidence = len(narrative_evidence["production"]) >= 2 or github >= 40.0
    if is_lead_arch and not has_hands_on_evidence:
        score -= 15.0
        facts["non_coding_lead"] = True

    if narrative_evidence["career"] and narrative_evidence["production"]:
        score += 6.0
    if narrative_evidence["career"] and narrative_evidence["eval"]:
        score += 5.0
    if "python" in skill_text or "python" in (profile_text + " " + career_text):
        score += 3.0
    if not narrative_evidence["career"] and facts.get("matched_skills"):
        score -= 7.0

    penalty, risks = risk_penalty(candidate, profile_text, career_text, facts)
    score -= penalty
    facts["risks"] = risks
    facts["risk_penalty"] = penalty

    hp_penalty, hp_reasons = honeypot_check(candidate, facts)
    score -= hp_penalty
    if hp_reasons:
        facts["honeypot_reasons"] = hp_reasons
        facts["is_honeypot"] = True
        facts["risks"].extend(hp_reasons)
        facts["risks"] = unique_in_order(facts["risks"])

    facts["years"] = years

    return ScoredCandidate(
        candidate_id=candidate_id,
        candidate=candidate,
        raw_score=score,
        final_score=score,
        facts=facts,
        document=document,
    )


def lexical_similarity(text: str, query: str = JD_QUERY) -> float:
    query_terms = {term for term in normalize_text(query).split() if len(term) > 2}
    text_terms = set(text.split())
    if not query_terms:
        return 0.0
    return len(query_terms & text_terms) / len(query_terms)


def apply_tfidf_rerank(scored: list[ScoredCandidate]) -> None:
    """Blend a small local semantic-ish TF-IDF score into the top band."""

    if not scored:
        return

    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import linear_kernel
    except Exception:
        for item in scored:
            item.final_score += lexical_similarity(item.document) * 5.0
        return

    docs = [normalize_text(JD_QUERY)] + [item.document for item in scored]
    try:
        vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=1,
            max_df=0.98,
            max_features=12000,
            stop_words="english",
            sublinear_tf=True,
        )
        matrix = vectorizer.fit_transform(docs)
        sims = linear_kernel(matrix[0:1], matrix[1:]).ravel()
    except Exception:
        for item in scored:
            item.final_score += lexical_similarity(item.document) * 5.0
        return

    for item, sim in zip(scored, sims):
        # TF-IDF is a secondary ranker. It helps phrase-level recall but cannot
        # override explicit career/history risk checks.
        item.final_score += float(sim) * 10.0


def rank_candidates(
    candidates: Iterable[dict[str, Any]],
    top_k: int = 100,
    use_tfidf: bool = True,
    rerank_band_size: int | None = None,
) -> list[ScoredCandidate]:
    if top_k <= 0:
        raise ValueError("top_k must be positive")

    band_size = rerank_band_size or min(5000, max(1000, top_k * 20))
    band_size = max(top_k, band_size)

    heap: list[HeapEntry] = []
    for candidate in candidates:
        scored = score_candidate(candidate)
        entry = HeapEntry(scored.raw_score, scored.candidate_id, scored)
        if len(heap) < band_size:
            heapq.heappush(heap, entry)
        else:
            weakest = heap[0]
            if (entry.sort_score, entry.candidate_id) > (weakest.sort_score, weakest.candidate_id):
                heapq.heapreplace(heap, entry)

    band = [entry.scored for entry in heap]
    if use_tfidf:
        apply_tfidf_rerank(band)

    ranked = sorted(band, key=lambda item: (-item.final_score, item.candidate_id))
    return ranked[:top_k]


def select_evidence(facts: dict[str, Any], limit: int = 3) -> list[str]:
    candidates = (
        facts.get("career_evidence", [])
        + facts.get("eval_evidence", [])
        + facts.get("production_evidence", [])
        + facts.get("shipper_evidence", [])
    )
    return unique_in_order(candidates)[:limit]


def format_skills(skills: list[str], limit: int = 4) -> str:
    if not skills:
        return ""
    return ", ".join(skills[:limit])


def concern_sentence(facts: dict[str, Any]) -> str:
    concerns: list[str] = []
    notice = int(facts.get("notice") or 0)
    response_rate = float(facts.get("response_rate") or 0.0)
    active_days = facts.get("active_days")
    risks = facts.get("risks", [])

    if notice > 60:
        concerns.append(f"{notice}-day notice")
    if response_rate < 0.35:
        concerns.append(f"{response_rate:.2f} recruiter response rate")
    if active_days is not None and active_days > 120:
        concerns.append(f"last active {active_days} days ago")
    for risk in risks:
        if risk not in {"outside seniority band"}:
            concerns.append(risk)
            break

    if not concerns:
        return ""
    return " Concern: " + "; ".join(concerns[:2]) + "."


def make_reasoning(scored: ScoredCandidate) -> str:
    candidate = scored.candidate
    profile = candidate.get("profile", {})
    facts = scored.facts
    
    current_title = profile.get("current_title", "Candidate")
    current_company = profile.get("current_company", "")
    years = float(profile.get("years_of_experience") or 0.0)
    location = profile.get("location", "")
    
    best_job = get_most_relevant_job(candidate)
    if best_job:
        rel_title = best_job.get("title", current_title)
        rel_company = best_job.get("company", current_company)
        role_highlight = f"proven experience as a {rel_title} at {rel_company}"
    else:
        role_highlight = f"experience as a {current_title}"
        
    achievement = get_production_achievement(best_job)
    achievement_str = f" Highlights include: {achievement}" if achievement else ""
        
    edu_str = ""
    if facts.get("has_cs_degree"):
        inst = facts.get("cs_degree_institution")
        field = facts.get("cs_degree_field") or facts.get("cs_degree_degree")
        tier = facts.get("cs_degree_tier")
        tier_label = "Tier 1" if tier == "tier_1" else "Tier 2" if tier == "tier_2" else "accredited"
        edu_str = f" Educational background is in {field} from {inst} ({tier_label})."
        
    matched_skills = format_skills(facts.get("matched_skills", []))
    skills_str = f" Key skills: {matched_skills}." if matched_skills else ""
    
    loc_str = f" Candidate is based in {location}." if location else ""
    con_str = concern_sentence(facts)
    
    rec_note = (
        f"Highly relevant candidate with {years:.1f} years of experience, showing {role_highlight}.{achievement_str}"
        f"{edu_str}{skills_str}{loc_str}{con_str}"
    )
    
    return rec_note.replace("\n", " ").strip()


def build_submission_rows(ranked: list[ScoredCandidate]) -> list[dict[str, Any]]:
    if not ranked:
        return []

    raw_values = [item.final_score for item in ranked]
    min_score = min(raw_values)
    max_score = max(raw_values)
    span = max(max_score - min_score, 1e-9)
    previous = 1.0

    rows: list[dict[str, Any]] = []
    for rank, item in enumerate(ranked, start=1):
        normalized = 0.500000 + 0.499000 * ((item.final_score - min_score) / span)
        display_score = min(normalized, previous - 0.000001)
        display_score = max(0.001000, display_score)
        previous = display_score
        rows.append(
            {
                "candidate_id": item.candidate_id,
                "rank": rank,
                "score": f"{display_score:.6f}",
                "reasoning": make_reasoning(item),
            }
        )
    return rows


def write_submission(rows: list[dict[str, Any]], out_path: str | Path) -> None:
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=REQUIRED_HEADER)
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Rank Redrob candidates for the Senior AI Engineer JD.")
    parser.add_argument("--candidates", required=True, help="Path to candidates.jsonl, .jsonl.gz, or sample .json")
    parser.add_argument("--out", required=True, help="Output CSV path")
    parser.add_argument("--top-k", type=int, default=100, help="Number of candidates to emit; default 100")
    parser.add_argument("--candidate-limit", type=int, default=None, help="Optional cap for sandbox/debug runs")
    parser.add_argument("--no-tfidf", action="store_true", help="Disable local TF-IDF reranking")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    candidates = iter_candidates(args.candidates, limit=args.candidate_limit)
    ranked = rank_candidates(candidates, top_k=args.top_k, use_tfidf=not args.no_tfidf)
    rows = build_submission_rows(ranked)
    write_submission(rows, args.out)
    print(f"Wrote {len(rows)} ranked candidates to {args.out}")


if __name__ == "__main__":
    main()
