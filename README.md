# Redrob Candidate Ranking Submission

This repo ranks candidates for the Redrob Senior AI Engineer founding-team JD.
The ranker is local, CPU-only, deterministic, and designed to avoid the main
challenge trap: rewarding profiles that contain AI keywords without career
evidence of production retrieval, ranking, or matching systems.

## Reproduce

Use Python 3.11+.

```bash
pip install -r requirements.txt
python rank.py --candidates ./candidates.jsonl --out ./PARTICIPANT_ID.csv
python validate_submission.py ./PARTICIPANT_ID.csv
```

For a small sandbox/demo run:

```bash
python rank.py --candidates ./sample_candidates.json --out ./sample_ranked.csv --top-k 10
```

The full `candidates.jsonl` file is intentionally not committed. Pass it to the
ranker with `--candidates`.

## Methodology

The ranker uses a streaming hybrid score plus a local TF-IDF rerank on the
strongest candidate band. It never calls hosted APIs, does not use a GPU, and
does not require network access during ranking.

The core scoring components are:

- Career evidence: production search, retrieval, ranking, recommendation,
  vector search, hybrid retrieval, learning-to-rank, and evaluation systems.
- Role fit: AI/ML/search/recommendation titles, seniority, hands-on coding
  signal, and the JD's 5-9 year preference.
- Trusted skills: Python, embeddings, vector databases/search systems, NLP,
  LLM fine-tuning, MLOps, and evaluation-adjacent skills. Skill scores are
  adjusted by proficiency, duration, endorsements, and assessment scores.
- Behavioral and logistics: India/Pune/Noida fit, relocation, notice period,
  last active date, open-to-work status, recruiter response rate, interview
  completion, and GitHub activity.
- Risk penalties: services-only careers without strong product evidence,
  non-technical keyword stuffing, stale/low-response profiles, title hopping,
  demo-only AI exposure, research-only profiles, and implausible skill signals.

Reasoning strings are generated from facts in the selected candidate profile:
title, years, matched career evidence, skills, location, response rate, notice,
and concerns when relevant.

## Files

- `rank.py` - ranking pipeline and CSV writer.
- `tests/test_ranker.py` - unit and integration tests.
- `scripts/build_deck.py` - creates `approach_deck.pdf`.
- `docs/approach_deck.md` - deck source.
- `submission_metadata.yaml` - placeholder metadata for portal/GitHub review.
- `PARTICIPANT_ID.csv` - generated top-100 output placeholder.

## Notes

The final CSV filename must be changed from `PARTICIPANT_ID.csv` to the
registered participant ID before portal upload. Update `submission_metadata.yaml`
with team, GitHub, sandbox, and contact information before submission.
