import json
from dataclasses import asdict

import pandas as pd
import pytest

from skillpath.learning import LearningRoadmap, generate_roadmap
from skillpath.learning.prerequisites import SUGGESTED_PREREQUISITES
from skillpath.profile import Profile
from skillpath.recsys.courses import OUT_COLUMNS, recommend_courses
from skillpath.recsys.rules import gap_boost
from skillpath.recsys import skill_gap as sg
from skillpath.skills.taxonomy import load_taxonomy


def gap_frame(*skills):
    return pd.DataFrame({"skill": list(skills), "status": "Missing",
                         "priority": [1 / (i + 1) for i in range(len(skills))]})


def course_frame():
    return pd.DataFrame([
        {"gap_skill": "Apache Spark", "course_id": "c1", "title": "Spark and SQL",
         "provider": "Example University", "difficulty": "Beginner", "rating": 4.7,
         "url": "https://example.org/spark", "matched_skills": ["Apache Spark", "SQL"],
         "match": "skill", "score": 4.2},
        {"gap_skill": "Python", "course_id": "c2", "title": "Python basics",
         "provider": "Example University", "difficulty": "Beginner", "rating": 4.6,
         "url": None, "matched_skills": ["Python"], "match": "skill", "score": 3.8},
    ], columns=OUT_COLUMNS)


def first_weeks(plan):
    result = {}
    for week in plan.weeks:
        for topic in week.topics:
            result.setdefault(topic.skill, week.number)
    return result


@pytest.mark.parametrize("weeks", [4, 5, 6, 7, 8])
def test_valid_duration_objectives_and_course_references(weeks):
    plan = generate_roadmap(gap_frame("Apache Spark", "Python", "SQL"), course_frame(), weeks=weeks)
    assert isinstance(plan, LearningRoadmap)
    assert [w.number for w in plan.weeks] == list(range(1, weeks + 1))
    references = {c.course_id: c for c in plan.courses}
    assert references["c1"].url == "https://example.org/spark"
    assert references["c2"].url is None  # Never fabricate a missing link.
    for week in plan.weeks:
        assert week.topics and week.objectives
        for topic in week.topics:
            assert any(topic.skill in objective for objective in week.objectives)
            assert set(topic.course_ids) <= references.keys()
    assert json.loads(json.dumps(plan.to_dict()))["weeks"][0]["number"] == 1


def test_prerequisites_precede_dependents_even_with_lower_priority():
    gaps = gap_frame("Apache Spark", "SQL", "Python")
    plan = generate_roadmap(gaps, weeks=4)
    first = first_weeks(plan)
    assert first["Python"] < first["Apache Spark"]
    assert first["SQL"] < first["Apache Spark"]
    assert all(t.prerequisite_basis == "suggested learning order" for w in plan.weeks for t in w.topics)
    assert any("not official course" in warning for warning in plan.warnings)


def test_missing_foundations_are_added_transitively():
    plan = generate_roadmap(gap_frame("PyTorch"), weeks=4)
    first = first_weeks(plan)
    assert first["Machine Learning"] < first["Deep Learning"] < first["PyTorch"]
    assert first["Python"] < first["PyTorch"]
    topics = {t.skill: t for w in plan.weeks for t in w.topics}
    assert topics["Python"].status == "Foundation"
    assert topics["PyTorch"].status == "Missing"
    assert topics["Python"].notes


def test_known_and_matched_skills_satisfy_dependencies_but_improve_does_not():
    gaps = pd.DataFrame({"skill": ["Apache Spark", "Python", "SQL"],
                         "status": ["Missing", "Matched", "Improve"], "priority": [1, 0, 0.1]})
    plan = generate_roadmap(gaps, known_skills=["Python", "SQL"])
    first = first_weeks(plan)
    assert "Python" not in first
    assert first["SQL"] < first["Apache Spark"]
    assert any("Strengthen SQL" in o for w in plan.weeks for o in w.objectives)


def test_custom_prerequisites_replace_suggestions():
    plan = generate_roadmap(gap_frame("React"), prerequisites={"React": ["TypeScript"]})
    first = first_weeks(plan)
    assert first["TypeScript"] < first["React"]
    assert "JavaScript" not in first
    assert plan.weeks[0].topics[0].prerequisite_basis == "caller-supplied"
    assert set(first_weeks(generate_roadmap(gap_frame("React"), prerequisites={}))) == {"React"}


def test_missing_and_unmatched_courses_preserve_all_gaps():
    courses = course_frame()
    courses["gap_skill"] = "Unrelated"
    courses["matched_skills"] = [[], []]
    plan = generate_roadmap(gap_frame("Snowflake", "SQL"), courses)
    assert set(first_weeks(plan)) == {"Snowflake", "SQL"}
    assert not plan.courses
    assert all(not t.course_ids and any("No matching course" in n for n in t.notes)
               for w in plan.weeks for t in w.topics)


def test_semantic_recommendation_can_reference_gap_without_tagged_skills():
    courses = course_frame().iloc[[0]].copy()
    courses["gap_skill"] = "Snowflake"
    courses["matched_skills"] = [[]]
    courses["match"] = "semantic"
    plan = generate_roadmap(gap_frame("Snowflake"), courses)
    assert plan.weeks[0].topics[0].course_ids == ("c1",)


def test_duplicate_and_multi_gap_courses_have_one_catalog_reference():
    courses = course_frame()
    duplicate = courses.iloc[[0]].copy()
    duplicate["gap_skill"] = "SQL"
    plan = generate_roadmap(gap_frame("Apache Spark", "SQL", "Python"),
                            pd.concat([courses, duplicate, courses], ignore_index=True))
    assert [c.course_id for c in plan.courses] == ["c1", "c2"]
    topics = {t.skill: t for w in plan.weeks for t in w.topics}
    assert topics["SQL"].course_ids == topics["Apache Spark"].course_ids == ("c1",)


def test_conflicting_course_metadata_is_rejected():
    courses = course_frame()
    duplicate = courses.iloc[[0]].copy()
    duplicate["url"] = "https://example.org/different"
    with pytest.raises(ValueError, match="conflicting metadata"):
        generate_roadmap(gap_frame("Apache Spark"), pd.concat([courses, duplicate]))


@pytest.mark.parametrize("courses", [[], pd.DataFrame({"course_id": ["c1"]}),
    pd.DataFrame({"gap_skill": ["SQL"], "course_id": [None], "title": ["SQL"], "matched_skills": [[]]}),
    pd.DataFrame({"gap_skill": ["SQL"], "course_id": ["c1"], "title": ["SQL"], "matched_skills": ["SQL"]}),
    pd.DataFrame({"gap_skill": ["SQL"], "course_id": ["c1"], "title": ["SQL"], "matched_skills": [[]],
                  "url": [123]})])
def test_invalid_course_inputs_raise_clear_errors(courses):
    with pytest.raises(ValueError):
        generate_roadmap(gap_frame("SQL"), courses)


def test_course_ranking_is_consumed_in_supplied_order():
    courses = course_frame()
    courses["gap_skill"] = "SQL"
    courses["matched_skills"] = [["SQL"], ["SQL"]]
    courses["score"] = [0.1, 99.0]
    plan = generate_roadmap(gap_frame("SQL"), courses)
    assert plan.weeks[0].topics[0].course_ids == ("c1", "c2")


@pytest.mark.parametrize("gaps", [pd.DataFrame(), gap_frame(),
                                  pd.DataFrame({"skill": ["SQL"], "status": ["Matched"], "priority": [0]})])
def test_empty_or_all_matched_gaps_return_explanation(gaps):
    plan = generate_roadmap(gaps, pd.DataFrame())
    assert not plan.weeks and not plan.courses
    assert "No Missing or Improve" in plan.warnings[0]


@pytest.mark.parametrize("weeks", [3, 9, 4.0, True, None, "6"])
def test_invalid_duration(weeks):
    with pytest.raises(ValueError, match="weeks"):
        generate_roadmap(gap_frame("SQL"), weeks=weeks)


@pytest.mark.parametrize("gaps", [None, ["SQL"], pd.DataFrame({"skill": ["SQL"]}),
    pd.DataFrame({"skill": [None], "status": ["Missing"], "priority": [1]}),
    pd.DataFrame({"skill": ["SQL"], "status": [pd.NA], "priority": [1]}),
    pd.DataFrame({"skill": ["SQL"], "status": ["invalid"], "priority": [1]}),
    pd.DataFrame({"skill": ["SQL"], "status": ["Missing"], "priority": [float("nan")]}),
    pd.DataFrame({"skill": ["SQL"], "status": ["Missing"], "priority": [float("inf")]}),
    pd.DataFrame({"skill": ["SQL"], "status": ["Missing"], "priority": [-1]}),
    pd.DataFrame({"skill": ["SQL"], "status": ["Missing"], "priority": [True]}),
    pd.DataFrame({"skill": ["SQL"], "status": ["Missing"], "priority": ["high"]})])
def test_invalid_gaps_raise_clear_errors(gaps):
    with pytest.raises(ValueError):
        generate_roadmap(gaps)


def test_duplicate_gaps_use_highest_priority_without_duplicate_topics():
    gaps = pd.DataFrame({"skill": ["SQL", "SQL"], "status": ["Missing", "Missing"], "priority": [0.1, 0.9]})
    plan = generate_roadmap(gaps)
    assert len(plan.weeks[0].topics) == 1
    assert plan.weeks[0].topics[0].priority == 0.9
    gaps.loc[1, "status"] = "Improve"
    with pytest.raises(ValueError, match="conflicting gap"):
        generate_roadmap(gaps)


@pytest.mark.parametrize("prerequisites", [["Python"], {"SQL": "Python"}, {"SQL": [None]},
                                          {"SQL": ["SQL"]}, {"SQL": ["Python"], "Python": ["SQL"]}])
def test_invalid_prerequisites(prerequisites):
    with pytest.raises(ValueError):
        generate_roadmap(gap_frame("SQL"), prerequisites=prerequisites)


def test_chain_too_long_is_not_silently_compressed():
    chain = {f"S{i}": [f"S{i - 1}"] for i in range(1, 5)}
    with pytest.raises(ValueError, match="at least 5 weeks"):
        generate_roadmap(gap_frame("S4"), prerequisites=chain, weeks=4)
    first = first_weeks(generate_roadmap(gap_frame("S4"), prerequisites=chain, weeks=8))
    assert all(first[f"S{i - 1}"] < first[f"S{i}"] for i in range(1, 5))


def test_scheduler_reserves_time_for_long_chain_among_many_topics():
    chain = {"S3": ["S2"], "S2": ["S1"], "S1": ["S0"]}
    gaps = gap_frame(*(f"Independent{i}" for i in range(20)), "S3")
    plan = generate_roadmap(gaps, prerequisites=chain, weeks=4)
    first = first_weeks(plan)
    assert len(first) == 24
    assert [first[f"S{i}"] for i in range(4)] == [1, 2, 3, 4]


def test_association_boost_changes_priority_without_becoming_prerequisite(monkeypatch, toy_jobs):
    monkeypatch.setattr(sg, "load_jobs", lambda: toy_jobs)
    sg.role_requirements.cache_clear()
    try:
        rules = pd.DataFrame({"antecedents": [frozenset({"Python"})], "consequent": ["Snowflake"],
                              "support": [0.1], "confidence": [0.9], "lift": [2.0]})
        from skillpath.recsys import rules as arm
        monkeypatch.setattr(arm, "load_rules", lambda: rules)
        boost = gap_boost(["Python"], role_family="Data Engineer")
        gaps = sg.prioritized_gaps(Profile(skills=["Python"], target_role="Data Engineer"), boost=boost)
        plan = generate_roadmap(gaps, prerequisites={}, known_skills=["Python"])
        topics = {t.skill: t for w in plan.weeks for t in w.topics}
        assert topics["Snowflake"].priority == gaps.set_index("skill").loc["Snowflake", "priority"]
        assert not topics["Snowflake"].prerequisites
    finally:
        sg.role_requirements.cache_clear()


def test_actual_m2_gap_and_course_outputs_are_accepted_without_mutation(monkeypatch, toy_jobs):
    monkeypatch.setattr(sg, "load_jobs", lambda: toy_jobs)
    sg.role_requirements.cache_clear()
    try:
        profile = Profile(skills=["Python"], target_role="Data Engineer")
        gaps = sg.prioritized_gaps(profile)
        catalog = pd.DataFrame({"course_id": ["sql"], "title": ["SQL basics"], "provider": ["Example"],
                                "difficulty": ["Beginner"], "rating": [4.5], "url": [None],
                                "skill_set": [{"SQL"}]})
        courses = recommend_courses(gaps, courses=catalog, semantic_fallback=False)
        before_gaps, before_courses = gaps.copy(deep=True), courses.copy(deep=True)
        plan = generate_roadmap(gaps, courses, known_skills=profile.skills, target_role=profile.target_role)
        assert set(gaps["skill"]) <= first_weeks(plan).keys()
        assert plan.target_role == profile.target_role
        assert [c.course_id for c in plan.courses] == ["sql"]
        pd.testing.assert_frame_equal(gaps, before_gaps)
        pd.testing.assert_frame_equal(courses, before_courses)
    finally:
        sg.role_requirements.cache_clear()


def test_determinism_and_canonical_default_names():
    gaps = gap_frame("Apache Spark", "Python", "SQL")
    courses = course_frame()
    plan = generate_roadmap(gaps, courses)
    assert asdict(plan) == asdict(generate_roadmap(gaps.iloc[::-1], courses))
    taxonomy = load_taxonomy()
    for skill, parents in SUGGESTED_PREREQUISITES.items():
        assert taxonomy.normalize(skill) == skill
        assert all(taxonomy.normalize(p) == p for p in parents)
