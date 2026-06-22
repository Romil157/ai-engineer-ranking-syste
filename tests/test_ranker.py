import csv
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import rank


def base_candidate(candidate_id="CAND_0000001"):
    return {
        "candidate_id": candidate_id,
        "profile": {
            "anonymized_name": "Test Candidate",
            "headline": "Senior AI Engineer",
            "summary": "Built production retrieval and ranking systems for real users.",
            "location": "Pune, Maharashtra",
            "country": "India",
            "years_of_experience": 6.5,
            "current_title": "Senior AI Engineer",
            "current_company": "Razorpay",
            "current_company_size": "1001-5000",
            "current_industry": "Fintech",
        },
        "career_history": [
            {
                "company": "Razorpay",
                "title": "Senior AI Engineer",
                "start_date": "2023-01-01",
                "end_date": None,
                "duration_months": 36,
                "is_current": True,
                "industry": "Fintech",
                "company_size": "1001-5000",
                "description": (
                    "Owned a production hybrid retrieval ranking pipeline using BM25, "
                    "dense retrieval, FAISS, and learning-to-rank. Designed NDCG and "
                    "MRR offline evaluation and ran live A/B tests."
                ),
            }
        ],
        "education": [],
        "skills": [
            {"name": "Python", "proficiency": "expert", "endorsements": 20, "duration_months": 60},
            {"name": "Information Retrieval", "proficiency": "expert", "endorsements": 15, "duration_months": 48},
            {"name": "FAISS", "proficiency": "advanced", "endorsements": 10, "duration_months": 36},
            {"name": "Learning to Rank", "proficiency": "advanced", "endorsements": 10, "duration_months": 36},
        ],
        "certifications": [],
        "languages": [],
        "redrob_signals": {
            "profile_completeness_score": 90,
            "signup_date": "2025-01-01",
            "last_active_date": "2026-06-01",
            "open_to_work_flag": True,
            "profile_views_received_30d": 10,
            "applications_submitted_30d": 2,
            "recruiter_response_rate": 0.8,
            "avg_response_time_hours": 18,
            "skill_assessment_scores": {"Python": 90, "Information Retrieval": 88},
            "connection_count": 100,
            "endorsements_received": 30,
            "notice_period_days": 30,
            "expected_salary_range_inr_lpa": {"min": 30, "max": 45},
            "preferred_work_mode": "hybrid",
            "willing_to_relocate": True,
            "github_activity_score": 75,
            "search_appearance_30d": 50,
            "saved_by_recruiters_30d": 8,
            "interview_completion_rate": 0.9,
            "offer_acceptance_rate": 0.7,
            "verified_email": True,
            "verified_phone": True,
            "linkedin_connected": True,
        },
    }


class RankerTests(unittest.TestCase):
    def test_career_evidence_beats_keyword_stuffer(self):
        strong = base_candidate("CAND_0000001")
        stuffer = base_candidate("CAND_0000002")
        stuffer["profile"]["current_title"] = "Marketing Manager"
        stuffer["profile"]["headline"] = "Marketing Manager | AI enthusiast"
        stuffer["profile"]["summary"] = "Curious about AI tools and ChatGPT for productivity."
        stuffer["career_history"][0]["title"] = "Marketing Manager"
        stuffer["career_history"][0]["description"] = "Managed campaigns and used AI tools for content drafts."
        stuffer["skills"].extend(
            [
                {"name": "LLMs", "proficiency": "expert", "endorsements": 0, "duration_months": 1},
                {"name": "RAG", "proficiency": "expert", "endorsements": 0, "duration_months": 1},
                {"name": "LoRA", "proficiency": "expert", "endorsements": 0, "duration_months": 1},
                {"name": "Vector Search", "proficiency": "expert", "endorsements": 0, "duration_months": 1},
                {"name": "LangChain", "proficiency": "expert", "endorsements": 0, "duration_months": 1},
            ]
        )

        self.assertGreater(rank.score_candidate(strong).raw_score, rank.score_candidate(stuffer).raw_score + 40)

    def test_rank_tie_breaks_by_candidate_id(self):
        first = base_candidate("CAND_0000002")
        second = json.loads(json.dumps(first))
        second["candidate_id"] = "CAND_0000001"
        ranked = rank.rank_candidates([first, second], top_k=2, use_tfidf=False, rerank_band_size=2)
        self.assertEqual([item.candidate_id for item in ranked], ["CAND_0000001", "CAND_0000002"])

    def test_submission_scores_are_monotonic(self):
        candidates = [base_candidate(f"CAND_{i:07d}") for i in range(1, 6)]
        for index, candidate in enumerate(candidates):
            candidate["profile"]["years_of_experience"] = 5 + index
            candidate["redrob_signals"]["recruiter_response_rate"] = 0.9 - index * 0.1
        rows = rank.build_submission_rows(
            rank.rank_candidates(candidates, top_k=5, use_tfidf=False, rerank_band_size=5)
        )
        scores = [float(row["score"]) for row in rows]
        self.assertEqual([row["rank"] for row in rows], [1, 2, 3, 4, 5])
        self.assertTrue(all(left > right for left, right in zip(scores, scores[1:])))

    def test_reasoning_is_grounded_in_profile_facts(self):
        candidate = base_candidate("CAND_0000001")
        scored = rank.score_candidate(candidate)
        reason = rank.make_reasoning(scored)
        self.assertIn("Senior AI Engineer", reason)
        self.assertIn("6.5 years", reason)
        self.assertIn("Python", reason)
        self.assertNotIn("Qdrant", reason)

    def test_honeypot_detection(self):
        # Base clean candidate
        base = base_candidate("CAND_0000001")
        clean_score = rank.score_candidate(base).raw_score

        # Test case 1: Expert in 3+ skills with <=3 months duration
        hp1 = json.loads(json.dumps(base))
        hp1["skills"] = [
            {"name": "Python", "proficiency": "expert", "duration_months": 1, "endorsements": 0},
            {"name": "PyTorch", "proficiency": "expert", "duration_months": 2, "endorsements": 0},
            {"name": "Milvus", "proficiency": "expert", "duration_months": 1, "endorsements": 0},
        ]
        self.assertLess(rank.score_candidate(hp1).raw_score, clean_score - 100)

        # Test case 2: Duration overrun (4+ overruns)
        hp2 = json.loads(json.dumps(base))
        hp2["profile"]["years_of_experience"] = 2.0
        hp2["skills"] = [
            {"name": "Python", "proficiency": "advanced", "duration_months": 60, "endorsements": 5},
            {"name": "PyTorch", "proficiency": "advanced", "duration_months": 60, "endorsements": 5},
            {"name": "Milvus", "proficiency": "advanced", "duration_months": 60, "endorsements": 5},
            {"name": "FAISS", "proficiency": "advanced", "duration_months": 60, "endorsements": 5},
        ]
        self.assertLess(rank.score_candidate(hp2).raw_score, clean_score - 100)

        # Test case 3: Job calendar mismatch
        hp3 = json.loads(json.dumps(base))
        hp3["career_history"][0]["start_date"] = "2023-01-01"
        hp3["career_history"][0]["end_date"] = "2024-01-01"
        hp3["career_history"][0]["duration_months"] = 48  # 4 years claimed for 1 year calendar
        self.assertLess(rank.score_candidate(hp3).raw_score, clean_score - 100)

        # Test case 4: Sum of job durations overrun
        hp4 = json.loads(json.dumps(base))
        hp4["profile"]["years_of_experience"] = 3.0
        hp4["career_history"] = [
            {
                "company": "Company A",
                "title": "Engineer",
                "start_date": "2024-01-01",
                "end_date": None,
                "duration_months": 36,
                "is_current": True,
                "industry": "Software",
                "company_size": "51-200",
                "description": "desc"
            },
            {
                "company": "Company B",
                "title": "Engineer",
                "start_date": "2022-01-01",
                "end_date": "2024-01-01",
                "duration_months": 60,
                "is_current": False,
                "industry": "Software",
                "company_size": "51-200",
                "description": "desc"
            }
        ]
        # Total duration = 96 months (8 years) for 3 years experience
        self.assertLess(rank.score_candidate(hp4).raw_score, clean_score - 100)

    def test_education_tier(self):
        # 1. Tier 1 CS degree
        edu_t1 = base_candidate("CAND_0000001")
        edu_t1["education"] = [{
            "institution": "IIT Bombay",
            "degree": "B.Tech",
            "field_of_study": "Computer Science and Engineering",
            "start_year": 2016,
            "end_year": 2020,
            "tier": "tier_1"
        }]
        score_t1 = rank.score_candidate(edu_t1).raw_score

        # 2. Tier 2 CS degree
        edu_t2 = json.loads(json.dumps(edu_t1))
        edu_t2["education"][0]["tier"] = "tier_2"
        score_t2 = rank.score_candidate(edu_t2).raw_score

        self.assertGreater(score_t1, score_t2)

        # 3. Non-CS degree with no career evidence
        non_cs = json.loads(json.dumps(edu_t1))
        non_cs["education"][0]["field_of_study"] = "Mechanical Engineering"
        non_cs["education"][0]["tier"] = "tier_3"
        non_cs["career_history"][0]["description"] = "Generic non-technical work."
        score_non_cs = rank.score_candidate(non_cs).raw_score
        
        # Verify non-CS penalty is applied when career evidence is weak
        self.assertIn("has_cs_degree", rank.score_candidate(non_cs).facts)
        self.assertFalse(rank.score_candidate(non_cs).facts["has_cs_degree"])

    def test_salary_alignment(self):
        base = base_candidate("CAND_0000001")
        clean_score = rank.score_candidate(base).raw_score

        # Expecting > 70 LPA
        high_sal = json.loads(json.dumps(base))
        high_sal["redrob_signals"]["expected_salary_range_inr_lpa"] = {"min": 65, "max": 80}
        self.assertLess(rank.score_candidate(high_sal).raw_score, clean_score)

        # Expecting < 15 LPA
        low_sal = json.loads(json.dumps(base))
        low_sal["redrob_signals"]["expected_salary_range_inr_lpa"] = {"min": 8, "max": 12}
        self.assertLess(rank.score_candidate(low_sal).raw_score, clean_score)

    def test_reasoning_quality(self):
        base = base_candidate("CAND_0000001")
        base["education"] = [{
            "institution": "IIT Madras",
            "degree": "B.Tech",
            "field_of_study": "Computer Science",
            "start_year": 2016,
            "end_year": 2020,
            "tier": "tier_1"
        }]
        scored = rank.score_candidate(base)
        reason = rank.make_reasoning(scored)

        self.assertIn("Highly relevant candidate", reason)
        self.assertIn("IIT Madras", reason)
        self.assertIn("6.5 years", reason)
        self.assertIn("Python", reason)
        # Check that it highlights the specific production achievement
        self.assertIn("Highlights include", reason)

    def test_sample_candidates_integration(self):
        sample_path = ROOT / "sample_candidates.json"
        candidates = list(rank.iter_candidates(sample_path, limit=20))
        ranked = rank.rank_candidates(candidates, top_k=5, use_tfidf=False, rerank_band_size=10)
        rows = rank.build_submission_rows(ranked)
        self.assertEqual(len(rows), 5)
        artifacts = ROOT / ".test-artifacts"
        artifacts.mkdir(exist_ok=True)
        out = artifacts / "sample.csv"
        try:
            rank.write_submission(rows, out)
            with out.open("r", encoding="utf-8", newline="") as handle:
                reader = csv.reader(handle)
                self.assertEqual(next(reader), rank.REQUIRED_HEADER)
        finally:
            if out.exists():
                out.unlink()


if __name__ == "__main__":
    unittest.main()
