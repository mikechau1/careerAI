"""M6-01: job clustering on small synthetic corpora."""

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from skillpath.recsys import clusters

GROUPS = {
    "Data Engineer": ["Python", "SQL", "Apache Spark", "Apache Airflow"],
    "Software Engineer": ["JavaScript", "React", "TypeScript", "HTML", "CSS"],
    "Cloud/DevOps Engineer": ["Docker", "Kubernetes", "AWS", "Terraform"],
}
EVERYTHING = [s for skills in GROUPS.values() for s in skills]


def synthetic_jobs(per_group=30, seed=1):
    """Each job lists most of its group's skills plus one random skill from elsewhere and a soft skill."""
    rng = np.random.default_rng(seed)
    rows = []
    for family, skills in GROUPS.items():
        for i in range(per_group):
            own = list(rng.choice(skills, size=len(skills) - 1, replace=False))
            noise = [str(rng.choice([s for s in EVERYTHING if s not in skills]))]
            rows.append({"job_id": f"{family[:3]}-{i}", "title": family, "role_family": family,
                         "skills_canonical": own + noise + ["Communication"]})
    return pd.DataFrame(rows)


@pytest.fixture
def jobs():
    return synthetic_jobs()


def run(tmp_path, jobs, **kwargs):
    return clusters.run("skills", out=tmp_path / "c.parquet", results_dir=tmp_path / "r", jobs=jobs, **kwargs)


# --- features ---------------------------------------------------------------------------
def test_skill_matrix_is_technical_only_and_normalized(jobs):
    X, vocab = clusters.skill_matrix(jobs)
    assert "Communication" not in vocab and set(vocab) == set(EVERYTHING)
    assert X.shape == (len(jobs), len(vocab))
    assert np.allclose(np.linalg.norm(X, axis=1), 1.0)


def test_job_without_technical_skills_is_a_zero_row():
    jobs = pd.DataFrame({"job_id": ["a", "b"], "role_family": ["X", "X"],
                         "skills_canonical": [["Python"], ["Communication"]]})
    X, _ = clusters.skill_matrix(jobs)
    assert np.isfinite(X).all() and X[1].sum() == 0


# --- choosing k ---------------------------------------------------------------------------
def test_select_k_finds_the_three_groups(jobs):
    X, _ = clusters.skill_matrix(jobs)
    table = clusters.select_k(X, ks=range(2, 8))
    assert list(table["k"]) == list(range(2, 8))
    assert clusters.best_k(table) == 3
    assert (table["silhouette_sd"] >= 0).all()
    assert table["inertia"].is_monotonic_decreasing  # more clusters never fit worse


def test_select_k_rejects_impossible_ranges(jobs):
    X, _ = clusters.skill_matrix(jobs)
    with pytest.raises(ValueError):
        clusters.select_k(X, ks=[1, len(X)])


def test_best_k_breaks_ties_toward_fewer_clusters():
    table = pd.DataFrame({"k": [4, 5, 6], "inertia": [3.0, 2.0, 1.0], "silhouette": [0.5, 0.7, 0.7]})
    assert clusters.best_k(table) == 5


def table(silhouettes, sd=0.001, start=4):
    return pd.DataFrame({"k": range(start, start + len(silhouettes)), "inertia": 1.0,
                         "silhouette": silhouettes, "silhouette_sd": sd})


def test_notes_flag_an_edge_k_a_noisy_win_and_weak_structure():
    notes = clusters.selection_notes(table([0.0313, 0.0307, 0.0308]), chosen=4)
    assert len(notes) == 3
    assert "edge of the range" in notes[0] and "sampling noise" in notes[1] and "below 0.1" in notes[2]


def test_edge_note_also_fires_at_the_top_of_the_range_but_not_for_a_single_k():
    assert any("edge of the range" in n for n in clusters.selection_notes(table([0.2, 0.3, 0.5], sd=0.01), chosen=6))
    assert not any("edge" in n for n in clusters.selection_notes(table([0.5]), chosen=4))


def test_weak_structure_note_needs_every_k_below_the_threshold():
    notes = clusters.selection_notes(table([0.05, 0.40, 0.08], sd=0.01), chosen=5)
    assert not any("below 0.1" in n for n in notes)


def test_notes_stay_quiet_for_a_clear_interior_winner():
    assert clusters.selection_notes(table([0.30, 0.55, 0.32], sd=0.01), chosen=5) == []


def test_k_search_reuses_the_scanned_model(monkeypatch, tmp_path, jobs):
    calls = []
    real_fit = clusters.fit
    monkeypatch.setattr(clusters, "fit", lambda X, k, seed=clusters.SEED: calls.append(k) or real_fit(X, k, seed))
    run(tmp_path, jobs, ks=range(2, 6))
    assert sorted(calls) == [2, 3, 4, 5]  # one fit per k tried; the chosen one is not refitted


def test_k_search_is_deterministic(tmp_path, jobs):
    a = run(tmp_path / "a", jobs, ks=range(2, 6))
    b = run(tmp_path / "b", jobs, ks=range(2, 6))
    pd.testing.assert_frame_equal(a["k_table"], b["k_table"])
    assert np.array_equal(a["labels"], b["labels"])


# --- jobs without technical skills -------------------------------------------------------
def test_jobs_without_technical_skills_are_kept_out_of_the_clusters(tmp_path, jobs):
    blanks = pd.DataFrame({"job_id": [f"x{i}" for i in range(6)], "title": "Analyst",
                           "role_family": list(GROUPS) * 2, "skills_canonical": [["Communication"]] * 6})
    mixed = pd.concat([jobs, blanks], ignore_index=True)
    result = run(tmp_path, mixed, ks=range(2, 6))
    assert result["k"] == 3  # the zero rows neither form a cluster nor sway the choice
    assert (result["labels"][-6:] == clusters.NO_SKILLS).all()
    assert (result["labels"][:-6] != clusters.NO_SKILLS).all()
    assert result["agreement"]["ari"] == 1.0  # scored without them
    row = result["clusters"].set_index("cluster").loc[clusters.NO_SKILLS]
    assert row["name"] == clusters.NO_SKILLS_NAME and row["jobs"] == 6
    report = (tmp_path / "r" / "job_clusters.md").read_text(encoding="utf-8")
    assert f"6 jobs ({6 / len(mixed):.1%}) have no technical skills" in report
    plain = run(tmp_path / "plain", jobs, ks=range(2, 6))
    assert result["pca_explained"] == plain["pca_explained"]  # the map is drawn from clustered jobs only


def test_too_few_jobs_with_features_is_a_clear_error(tmp_path):
    blank = pd.DataFrame({"job_id": ["a", "b", "c"], "role_family": "X",
                          "skills_canonical": [["Communication"], [], ["SQL"]]})
    with pytest.raises(clusters.ClusteringInputError, match="at least 3 jobs with features; found 1"):
        run(tmp_path, blank, k=2)
    with pytest.raises(clusters.ClusteringInputError, match="found 0"):
        run(tmp_path, blank.iloc[:2], ks=range(2, 4))


def test_cli_reports_input_problems_as_usage_errors_but_keeps_bugs_visible(monkeypatch):
    tiny = pd.DataFrame({"job_id": ["a", "b"], "role_family": "X", "skills_canonical": [["SQL"], ["React"]]})
    monkeypatch.setattr(clusters, "load_jobs", lambda: tiny)
    with pytest.raises(SystemExit) as stop:
        clusters.main(["--k", "2"])
    assert stop.value.code == 2
    def broken(*args, **kwargs):
        raise ValueError("internal bug")
    monkeypatch.setattr(clusters, "run", broken)
    with pytest.raises(ValueError, match="internal bug"):  # not turned into a usage error
        clusters.main([])


def test_silhouette_spread_is_the_sample_standard_deviation(jobs):
    X, _ = clusters.skill_matrix(jobs)
    labels = clusters.fit(X, 3).labels_
    scores = [clusters.silhouette_score(X, labels, sample_size=40, random_state=s) for s in (0, 1, 2)]
    mean, sd = clusters.silhouette(X, labels, sample=40)
    assert mean == pytest.approx(np.mean(scores)) and sd == pytest.approx(np.std(scores, ddof=1))


# --- naming --------------------------------------------------------------------------------
def test_clusters_are_named_by_role_and_distinctive_skills(jobs):
    X, _ = clusters.skill_matrix(jobs)
    labels = clusters.fit(X, 3).labels_
    described = clusters.describe(jobs, labels)
    assert sorted(described["top_role"]) == sorted(GROUPS)
    for row in described.itertuples():
        assert row.top_role_share == 1.0
        assert set(row.distinctive_skills) <= set(GROUPS[row.top_role])  # noise skills are not distinctive
        assert row.name.startswith(f"{row.cluster}. {row.top_role}: ")
    assert described["jobs"].sum() == len(jobs)


def test_names_are_unique_even_when_role_and_skills_repeat(tmp_path, jobs):
    result = run(tmp_path, jobs, k=6)  # splits each group in two: same role, overlapping skills
    names = result["clusters"]["name"]
    assert names.is_unique
    saved = clusters.load_clusters(tmp_path / "c.parquet")
    assert saved.groupby("cluster")["cluster_name"].nunique().eq(1).all()
    assert saved.groupby("cluster_name")["cluster"].nunique().eq(1).all()


def labelled(skill_lists, roles, labels):
    jobs = pd.DataFrame({"job_id": [str(i) for i in range(len(skill_lists))], "role_family": roles,
                         "skills_canonical": skill_lists})
    return clusters.describe(jobs, np.array(labels)).set_index("cluster")


def test_a_cluster_with_no_distinctive_skill_says_so():
    # cluster 1's ten jobs each list a different skill: every share (10%) is below the threshold
    singles = ["JavaScript", "React", "TypeScript", "HTML", "CSS", "Docker", "Kubernetes", "AWS", "Terraform", "SQL"]
    skills = [["Python", "SQL"]] * 6 + [[s] for s in singles]
    described = labelled(skills, ["Data Engineer"] * 16, [0] * 6 + [1] * 10)
    assert described.loc[1, "distinctive_skills"] == []
    assert described.loc[1, "name"] == "1. Data Engineer: no distinctive skills"


def test_skills_below_the_share_threshold_are_not_distinctive():
    # in cluster 0, SQL is everywhere and Kafka is in 1 of 10 jobs; both are over-represented there
    skills = [["SQL"]] * 9 + [["SQL", "Apache Kafka"]] + [["React"]] * 10
    described = labelled(skills, ["Data Engineer"] * 10 + ["Software Engineer"] * 10, [0] * 10 + [1] * 10)
    assert described.loc[0, "distinctive_skills"] == ["SQL"]


def test_lift_is_measured_against_clustered_jobs_only():
    # SQL is in every clustered job, so it can't be distinctive of cluster 0, however many
    # jobs without technical skills sit outside the clusters
    skills = [["SQL"]] * 5 + [["SQL", "React"]] * 5 + [["Communication"]] * 10
    described = labelled(skills, ["Data Engineer"] * 20, [0] * 5 + [1] * 5 + [clusters.NO_SKILLS] * 10)
    assert described.loc[0, "distinctive_skills"] == []
    assert described.loc[1, "distinctive_skills"] == ["React"]


def test_distinctive_skills_are_ordered_by_lift():
    # cluster 0: Terraform in 5 of 10 jobs, 5 of 15 overall (lift 1.5) ranks above
    # SQL in 10 of 10, 13 of 15 overall (lift 1.15)
    skills = [["SQL", "Terraform"]] * 5 + [["SQL"]] * 5 + [["SQL", "React"]] * 3 + [["React"]] * 2  # name order would be SQL first
    described = labelled(skills, ["Data Engineer"] * 15, [0] * 10 + [1] * 5)
    assert described.loc[0, "distinctive_skills"] == ["Terraform", "SQL"]


def test_missing_role_family_is_reported_as_unknown():
    described = labelled([["SQL"], ["SQL"], ["React"]], [None, None, "Software Engineer"], [0, 0, 1])
    assert described.loc[0, "top_role"] == "Unknown"


# --- agreement -------------------------------------------------------------------------------
def test_agreement_matches_a_hand_worked_example():
    scores = clusters.agreement(pd.Series(list("aabbbb")), np.array([0, 0, 1, 1, 1, 1]))
    assert scores == {"ari": 1.0, "nmi": 1.0, "purity": 1.0, "purity_baseline": 0.667}
    roles, labels = list("aabbbb"), np.array([0, 1, 1, 1, 1, 1])
    scores = clusters.agreement(pd.Series(roles), labels)
    assert scores["purity"] == 0.833 and scores["purity_baseline"] == 0.667  # (1 + 4) of 6 jobs, by hand
    assert scores["ari"] == round(adjusted_rand_score(roles, labels), 3)
    assert scores["nmi"] == round(normalized_mutual_info_score(roles, labels), 3)
    # over-splitting: every cluster is pure (purity 1.0) though each family is cut in two
    split = clusters.agreement(pd.Series(roles), np.array([0, 1, 2, 2, 3, 3]))
    assert split["purity"] == 1.0 and split["ari"] < 1.0


def test_agreement_is_low_for_random_clusters(jobs):
    random = clusters.agreement(jobs["role_family"], np.random.default_rng(0).integers(0, 3, len(jobs)))
    assert random["ari"] < 0.2


# --- end to end ---------------------------------------------------------------------------
def test_run_writes_assignments_plots_and_report(tmp_path, jobs):
    result = run(tmp_path, jobs, ks=range(2, 6), command="python -m skillpath.recsys.clusters --k-max 5")
    assert result["k"] == 3 and result["agreement"]["ari"] == 1.0
    assert 0 < result["pca_explained"] <= 1
    saved = clusters.load_clusters(tmp_path / "c.parquet")
    assert list(saved["job_id"]) == list(jobs["job_id"])  # aligned with load_jobs() order
    for name in ("cluster_k_selection.png", "job_clusters_pca.png"):
        assert (tmp_path / "r" / name).read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    report = (tmp_path / "r" / "job_clusters.md").read_text(encoding="utf-8")
    assert "k = 3" in report and "`python -m skillpath.recsys.clusters --k-max 5`" in report
    assert f"(silhouette on all {len(jobs)} clustered jobs)" in report and f"PCA" in report
    assert "| 1.000 | 1.000 | 1.000 | 0.333 |" in report
    assert f"{result['pca_explained']:.1%} of the variance" in report


def test_default_command_names_the_k_values_tried(tmp_path, jobs):
    few = jobs.iloc[::10].reset_index(drop=True)  # 9 jobs: k values from 9 up are dropped
    run(tmp_path, few, ks=range(2, 200))
    report = (tmp_path / "r" / "job_clusters.md").read_text(encoding="utf-8")
    assert "--features skills --k-min 2 --k-max 8`" in report


def test_fixed_k_skips_selection_and_is_checked(tmp_path, jobs):
    result = run(tmp_path, jobs, k=4)
    assert result["k"] == 4 and result["k_table"] is None and result["notes"] == []
    assert not (tmp_path / "r" / "cluster_k_selection.png").exists()
    assert "--k 4" in (tmp_path / "r" / "job_clusters.md").read_text(encoding="utf-8")
    with pytest.raises(ValueError, match="k must be"):
        run(tmp_path, jobs, k=len(jobs))


def test_overlapping_data_gets_honest_notes(tmp_path):
    rng = np.random.default_rng(0)
    noise = pd.DataFrame({"job_id": [str(i) for i in range(120)], "role_family": "Software Engineer",
                          "skills_canonical": [list(rng.choice(EVERYTHING, 6, replace=False)) for _ in range(120)]})
    result = run(tmp_path, noise, ks=range(2, 6))
    assert any("below 0.1" in n for n in result["notes"])
    assert "**Note:**" in (tmp_path / "r" / "job_clusters.md").read_text(encoding="utf-8")


def test_embedding_features_must_align_with_jobs(tmp_path, jobs):
    with pytest.raises(ValueError):
        clusters.run("embedding", k=3, out=tmp_path / "c.parquet", results_dir=tmp_path, jobs=jobs,
                     X=np.zeros((len(jobs) - 1, 4)))
    with pytest.raises(ValueError):
        clusters.job_features("tfidf", jobs)


@pytest.mark.parametrize("argv", [["--k", "5", "--k-min", "3"], ["--k", "1"], ["--k-min", "6", "--k-max", "3"]])
def test_cli_rejects_conflicting_or_bad_options(argv):
    with pytest.raises(SystemExit):
        clusters.main(argv)


def test_missing_assignments_explain_how_to_build_them(tmp_path):
    with pytest.raises(FileNotFoundError, match="skillpath.recsys.clusters"):
        clusters.load_clusters(tmp_path / "none.parquet")
