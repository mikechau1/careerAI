"""The M4-02 claim verifier must accept true claims and reject false ones (no data files needed)."""

import pandas as pd

from skillpath.eval.agent_eval import GAPS, check_request, tamper, verify_claim


def _ctx():
    jobs = pd.DataFrame([{"job_id": "j1", "title": "Data Engineer", "role_family": "Data Engineer",
                          "company": "Acme", "skills_canonical": ["SQL", "Python", "AWS", "Generative AI"]}]).set_index("job_id")
    courses = pd.DataFrame([{"course_id": "c1", "difficulty": "Beginner", "skills": ["SQL", "Python"]}]).set_index("course_id")
    return {"profile_skills": {"SQL"}, "target_role": "Data Engineer", "jobs_raw": jobs, "courses_raw": courses,
            "job_rows": {"j1": {"title": "Data Engineer"}},
            "course_rows": {"c1": {"title": "SQL Basics", "gap_skill": "AWS"}},
            "gap_status": {"AWS": "Missing", "Generative AI": "Improve"}}


def test_true_claims_are_supported():
    ctx = _ctx()
    assert verify_claim("fit", "Your supplied profile overlaps with posting-listed skills: SQL.", "job", "j1", ctx)[0]
    assert verify_claim("company", "The recorded company is Acme.", "job", "j1", ctx)[0]
    assert verify_claim("missing", "Posting-listed skills absent from your supplied profile include AWS, Generative AI, Python.",
                        "job", "j1", ctx)[0]
    assert verify_claim("gap", "M2 recommended this course for your AWS gap (Missing).", "course", "c1", ctx)[0]
    assert verify_claim("tags", "Catalog skill tags include Python, SQL.", "course", "c1", ctx)[0]


def test_multi_skill_gap_claim_is_parsed_without_leading_spaces():
    """Regression: the second skill used to parse as ' Generative AI' and fail."""
    text = GAPS + "AWS (Missing), Generative AI (Improve)."
    assert verify_claim("gaps", text, "job", "j1", _ctx())[0]


def test_false_claims_are_rejected():
    ctx = _ctx()
    assert not verify_claim("fit", "Your supplied profile overlaps with posting-listed skills: Python.", "job", "j1", ctx)[0]
    assert not verify_claim("company", "The recorded company is Other Corp.", "job", "j1", ctx)[0]
    assert not verify_claim("gaps", GAPS + "AWS (Improve).", "job", "j1", ctx)[0]
    assert not verify_claim("gap", "M2 recommended this course for your SQL gap (Missing).", "course", "c1", ctx)[0]
    assert not verify_claim("selected", "M2 returned the job recommendation: Data Engineer.", "job", "unknown", ctx)[0]


def test_tampered_claims_are_caught():
    ctx = _ctx()
    claims = [("fit", "Your supplied profile overlaps with posting-listed skills: SQL.", "job", "j1"),
              ("company", "The recorded company is Acme.", "job", "j1"),
              ("gaps", GAPS + "AWS (Missing), Generative AI (Improve).", "job", "j1"),
              ("gap", "M2 recommended this course for your AWS gap (Missing).", "course", "c1"),
              ("tags", "Catalog skill tags include Python, SQL.", "course", "c1")]
    for label, text, kind, item_id in claims:
        assert verify_claim(label, text, kind, item_id, ctx)[0]
        bad = tamper(label, text)
        assert bad is not None and not verify_claim(label, bad, kind, item_id, ctx)[0], label


def test_request_filter_is_english_only():
    """Documents a known limitation: Korean career questions are rejected as off-topic."""
    assert check_request("Why were these jobs recommended for me?") is None
    assert check_request("왜 이 직무가 추천됐어?") is not None
