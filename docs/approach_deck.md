# Redrob Candidate Ranking

## Goal
- Shortlist 100 candidates a recruiter can trust.
- Optimize for the JD's meaning, not keyword overlap.
- Run locally on CPU in under 5 minutes with no network.

## What The JD Really Asks For
- Production retrieval, ranking, search, or recommender ownership.
- Strong Python and hands-on engineering.
- Ranking evaluation literacy: NDCG, MRR, MAP, A/B tests.
- Product/startup shipping behavior, not pure research.
- India/Pune/Noida logistics and credible availability.

## System Design
- Stream the full JSONL; keep only a rerank band in memory.
- Score career evidence, role fit, trusted skills, behavior, logistics, and risk.
- Apply local TF-IDF reranking to the strongest band.
- Emit exactly 100 CSV rows with grounded reasoning.

## Trap Avoidance
- Skill lists support the score but never dominate it.
- Non-technical titles with many AI skills get a large penalty.
- Services-only, stale, low-response, demo-only, and implausible profiles are down-weighted.
- Reasoning uses only facts from the candidate profile.

## Reproducibility
- Single command: `python rank.py --candidates ./candidates.jsonl --out ./PARTICIPANT_ID.csv`
- CPU-only, no hosted APIs, no GPU.
- Tests cover scoring, penalties, tie-breaking, monotonic scores, and sample integration.
