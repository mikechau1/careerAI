"""M6-01: K-means clustering of the tech jobs into data-driven role groups.

    python -m skillpath.recsys.clusters                     # skill features, k chosen by silhouette
    python -m skillpath.recsys.clusters --features embedding --k 12

    from skillpath.recsys.clusters import load_clusters
    load_clusters()            # job_id -> cluster, from processed/job_clusters.parquet

The 9 role families (M1-04) come from job titles. Clustering asks what groups the postings
form on their own, from what they ask for, and how well those groups match the titles.

Features (one row per job, in load_jobs() order):
  skills     each job's canonical technical skills (M1-07) as a 0/1 vector, L2-normalized,
             so Euclidean K-means groups jobs by cosine similarity of their skill sets.
             Needs only processed/jobs.parquet.
  embedding  the MiniLM job vectors from the Chroma index (M2-02), already L2-normalized.

Jobs whose feature row is all zero (no technical skills) have no direction to cluster by.
They are left out of fitting and scoring and labelled NO_SKILLS (-1, "No technical skills").

k is chosen from K_RANGE by the highest mean silhouette over several random samples (the
exact score is quadratic in the number of jobs); the report gives its spread across samples
and the inertia for an elbow plot. Skill sets overlap heavily across tech roles, so expect
low silhouettes: the report says when k sits at the edge of the range, when no k is
clearly better than the next, and when no k shows clear structure. In those cases k is a
modelling choice; pass --k to fix it. Fixed seeds make reruns identical. Trying k = 4–20 on
all 47k jobs takes about 3 minutes.

Clusters are named "<id>. <most common role family>: <distinctive skills>". Distinctive
skills are listed by at least MIN_SKILL_SHARE of the cluster's jobs and over-represented
there (lift = share in the cluster / share in all clustered jobs, above 1), highest lift
first; a cluster with none says so. The id keeps names unique. Agreement with the
title-based role families is reported as the adjusted Rand index, normalized mutual
information and purity, next to purity's baseline (the largest family's share).

Outputs: processed/job_clusters.parquet (job_id, cluster, cluster_name), and in docs/results/
job_clusters.md, cluster_k_selection.png (silhouette and elbow) and job_clusters_pca.png
(a 2-D PCA projection of a sample of jobs, coloured by cluster, with the variance it explains).
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score
from sklearn.preprocessing import normalize

from skillpath.config import PROCESSED_DIR, ROOT_DIR
from skillpath.recsys.base import load_jobs
from skillpath.skills.taxonomy import load_taxonomy

FEATURES = ("skills", "embedding")
K_RANGE = range(4, 21)
SEED = 0
N_INIT = 10
SILHOUETTE_SAMPLE = 5000
SILHOUETTE_SEEDS = (0, 1, 2)
WEAK_SILHOUETTE = 0.1      # below this for every k: no clear cluster structure
PLOT_SAMPLE = 5000
MIN_SKILL_SHARE = 0.2
TOP_SKILLS = 5
NO_SKILLS, NO_SKILLS_NAME = -1, "No technical skills"

CLUSTERS = PROCESSED_DIR / "job_clusters.parquet"


class ClusteringInputError(ValueError):
    """The jobs or the requested k can't be clustered (a usage problem, not a bug)."""

RESULTS_DIR = ROOT_DIR / "docs" / "results"


# --- features -----------------------------------------------------------------------
def skill_matrix(jobs: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """L2-normalized 0/1 matrix of each job's technical skills, and the skill for each column."""
    tax = load_taxonomy()
    vocab = sorted({s for skills in jobs["skills_canonical"] for s in skills if tax.is_technical(s)})
    column = {s: i for i, s in enumerate(vocab)}
    X = np.zeros((len(jobs), len(vocab)), dtype=np.float32)
    for row, skills in enumerate(jobs["skills_canonical"]):
        for s in skills:
            if s in column:
                X[row, column[s]] = 1.0
    return (normalize(X) if vocab else X), vocab  # a job with no technical skills stays an all-zero row


def embedding_matrix() -> np.ndarray:
    from skillpath.recsys.semantic import SemanticRecommender
    return SemanticRecommender.load().job_vectors


def job_features(kind: str, jobs: pd.DataFrame) -> np.ndarray:
    if kind == "skills":
        return skill_matrix(jobs)[0]
    if kind == "embedding":
        return embedding_matrix()
    raise ValueError(f"features must be one of {FEATURES}")


# --- choosing k and fitting -----------------------------------------------------------
def fit(X: np.ndarray, k: int, seed: int = SEED) -> KMeans:
    return KMeans(n_clusters=k, n_init=N_INIT, random_state=seed).fit(X)


def silhouette(X: np.ndarray, labels: np.ndarray, sample: int = SILHOUETTE_SAMPLE,
               seeds=SILHOUETTE_SEEDS) -> tuple[float, float]:
    """Mean and standard deviation of the sampled silhouette over several sample seeds."""
    scores = [silhouette_score(X, labels, sample_size=min(sample, len(X)), random_state=s) for s in seeds]
    return float(np.mean(scores)), float(np.std(scores, ddof=1)) if len(scores) > 1 else 0.0


def select_k(X: np.ndarray, ks=K_RANGE, seed: int = SEED, sample: int = SILHOUETTE_SAMPLE) -> pd.DataFrame:
    """Inertia and silhouette (mean and spread over samples) for each k, in increasing k."""
    return _scan(X, ks, seed, sample)[0]


def _scan(X, ks, seed, sample) -> tuple[pd.DataFrame, dict[int, KMeans]]:
    """select_k's table plus the fitted model for each k, so the chosen one isn't fitted twice."""
    ks = [k for k in ks if 2 <= k < len(X)]
    if not ks:
        raise ClusteringInputError("need at least one k with 2 <= k < number of jobs with features")
    rows, models = [], {}
    for k in ks:
        models[k] = model = fit(X, k, seed)
        mean, sd = silhouette(X, model.labels_, sample)
        rows.append({"k": k, "inertia": float(model.inertia_), "silhouette": mean, "silhouette_sd": sd})
    return pd.DataFrame(rows), models


def best_k(table: pd.DataFrame) -> int:
    """Highest mean silhouette; ties go to the smaller k (fewer, broader groups)."""
    top = table["silhouette"].max()
    return int(table.loc[np.isclose(table["silhouette"], top), "k"].min())


def selection_notes(table: pd.DataFrame, chosen: int) -> list[str]:
    """Plain-language caveats about how much the silhouette actually decided k."""
    notes = []
    k_min, k_max = int(table["k"].min()), int(table["k"].max())
    if len(table) > 1 and chosen in (k_min, k_max):
        notes.append(f"k = {chosen} is at the edge of the range tried ({k_min}–{k_max}); "
                     "a k outside the range might score as well.")
    best = table.loc[table["k"] == chosen].iloc[0]
    others = table[table["k"] != chosen]
    if len(others) and best["silhouette"] - others["silhouette"].max() <= max(best["silhouette_sd"], 1e-9):
        notes.append("The best silhouette is within sampling noise of another k, so the data does not "
                     "clearly prefer this k.")
    if table["silhouette"].max() < WEAK_SILHOUETTE:
        notes.append(f"Every silhouette is below {WEAK_SILHOUETTE}: the jobs do not form well-separated groups, "
                     "so k is a modelling choice rather than something the data decides.")
    return notes


# --- describing clusters ----------------------------------------------------------------
def describe(jobs: pd.DataFrame, labels: np.ndarray, min_share: float = MIN_SKILL_SHARE,
             top_n: int = TOP_SKILLS) -> pd.DataFrame:
    """One row per cluster: size, role-family mix, distinctive skills and a unique name."""
    tax = load_taxonomy()
    labels = np.asarray(labels)
    tech = jobs["skills_canonical"].map(lambda skills: sorted({s for s in skills if tax.is_technical(s)}))
    clustered = labels != NO_SKILLS
    overall = tech[clustered].explode().dropna().value_counts() / max(int(clustered.sum()), 1)
    rows = []
    for c in sorted(set(labels.tolist())):
        members = labels == c
        n = int(members.sum())
        roles = jobs.loc[members, "role_family"].fillna("Unknown").value_counts(normalize=True)
        if c == NO_SKILLS:
            skills, name = [], NO_SKILLS_NAME
        else:
            share = tech[members].explode().dropna().value_counts() / n
            frequent = share[share >= min_share]
            lift = (frequent / overall[frequent.index]).sort_values(ascending=False, kind="stable")
            skills = list(lift[lift > 1].index[:top_n])  # over-represented here, not just common everywhere
            name = f"{c}. {roles.index[0]}: " + (", ".join(skills[:3]) if skills else "no distinctive skills")
        rows.append({"cluster": int(c), "name": name, "jobs": n, "share_of_jobs": round(n / len(jobs), 4),
                     "top_role": roles.index[0], "top_role_share": round(float(roles.iloc[0]), 3),
                     "roles": "; ".join(f"{r} {p:.0%}" for r, p in roles.head(3).items()),
                     "distinctive_skills": skills})
    return pd.DataFrame(rows).sort_values("jobs", ascending=False, kind="stable").reset_index(drop=True)


def agreement(role_families: pd.Series, labels: np.ndarray) -> dict[str, float]:
    """How well the clusters reproduce the title-based role families.

    purity_baseline is the purity of putting every job in one cluster (the largest family's
    share); purity also rises with k, so only the gap above the baseline is informative."""
    roles = pd.Series(role_families).fillna("Unknown").to_numpy()
    labels = np.asarray(labels)
    purity = pd.crosstab(labels, roles).max(axis=1).sum() / len(roles)
    baseline = pd.Series(roles).value_counts(normalize=True).iloc[0]
    return {"ari": round(float(adjusted_rand_score(roles, labels)), 3),
            "nmi": round(float(normalized_mutual_info_score(roles, labels)), 3),
            "purity": round(float(purity), 3), "purity_baseline": round(float(baseline), 3)}


# --- plots and report -------------------------------------------------------------------
def _figure(**kwargs):
    from matplotlib.figure import Figure  # no pyplot: never changes the process-wide backend
    return Figure(**kwargs)


def plot_k_selection(table: pd.DataFrame, chosen: int, path: Path) -> None:
    fig = _figure(figsize=(11, 4), layout="tight")
    left, right = fig.subplots(1, 2)
    left.errorbar(table["k"], table["silhouette"], yerr=table["silhouette_sd"], marker="o", color="#1f5f9e",
                  capsize=3)
    left.axvline(chosen, color="#c8641e", linestyle="--", label=f"chosen k = {chosen}")
    left.set(title="Silhouette, mean ± sd over samples (higher is better)", xlabel="k", ylabel="silhouette")
    left.legend()
    right.plot(table["k"], table["inertia"], marker="o", color="#1f5f9e")
    right.axvline(chosen, color="#c8641e", linestyle="--")
    right.set(title="Elbow: within-cluster sum of squares", xlabel="k", ylabel="inertia")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")


def plot_clusters(X: np.ndarray, labels: np.ndarray, names: dict[int, str], path: Path,
                  sample: int = PLOT_SAMPLE, seed: int = SEED) -> float:
    """PCA map of a sample of the clustered jobs; returns the variance the two components explain."""
    import matplotlib
    keep = np.flatnonzero(labels != NO_SKILLS)
    rng = np.random.default_rng(seed)
    idx = rng.choice(keep, size=min(sample, len(keep)), replace=False)
    pca = PCA(n_components=2, random_state=seed)
    points = pca.fit_transform(X[idx])
    explained = float(pca.explained_variance_ratio_.sum())
    fig = _figure(figsize=(11, 7.5), layout="tight")
    ax = fig.subplots()
    colours, markers = matplotlib.colormaps["tab10"], "os^Dv<>p"
    for i, c in enumerate(sorted(c for c in names if c != NO_SKILLS)):
        mask = labels[idx] == c
        ax.scatter(points[mask, 0], points[mask, 1], s=8, alpha=0.6, color=colours(i % 10),
                   marker=markers[(i // 10) % len(markers)], label=names[c])
    what = f"{len(idx):,} sampled jobs" if len(idx) < len(keep) else f"all {len(idx):,} clustered jobs"
    ax.set(title=f"Job clusters: PCA of {what}\n"
                 f"(the 2 components explain {explained:.1%} of the variance)", xlabel="PC 1", ylabel="PC 2")
    ax.legend(fontsize=7, markerscale=2, loc="center left", bbox_to_anchor=(1.0, 0.5))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")  # keeps the outside legend and the title in frame
    return explained


def write_report(path: Path, *, command: str, kind: str, n_jobs: int, n_no_skills: int,
                 table: pd.DataFrame | None, chosen: int, notes: list[str], clusters: pd.DataFrame,
                 scores: dict[str, float], pca_explained: float) -> None:
    lines = ["# Job clusters (M6-01)", "",
             f"K-means over {n_jobs - n_no_skills:,} tech jobs, `{kind}` features, k = {chosen}, seed {SEED}. "
             f"Generated by `{command}`.", ""]
    if n_no_skills:
        lines += [f"{n_no_skills:,} jobs ({n_no_skills / n_jobs:.1%}) have no technical skills. They are left out "
                  f"of fitting and scoring and labelled `{NO_SKILLS}` (\"{NO_SKILLS_NAME}\").", ""]
    if table is not None:
        lines += ["## Choosing k", "", "![k selection](cluster_k_selection.png)", "",
                  f"k is the highest mean silhouette over k = {table['k'].min()}–{table['k'].max()} "
                  + (f"(silhouette on {len(SILHOUETTE_SEEDS)} random samples of {SILHOUETTE_SAMPLE:,} jobs)."
                     if n_jobs - n_no_skills > SILHOUETTE_SAMPLE else
                     f"(silhouette on all {n_jobs - n_no_skills:,} clustered jobs)."), "",
                  *[f"- **Note:** {n}" for n in notes], *([""] if notes else []),
                  "| k | silhouette (mean) | sd over samples | inertia |", "|---:|---:|---:|---:|",
                  *[f"| {r.k} | {r.silhouette:.4f} | {r.silhouette_sd:.4f} | {r.inertia:,.0f} |"
                    for r in table.itertuples()], ""]
    lines += ["## Clusters", "", "![clusters](job_clusters_pca.png)", "",
              f"The PCA map's two components explain {pca_explained:.1%} of the variance, so clusters that "
              "overlap on the map can still be well apart in the full space.", "",
              "Each name is `<id>. <most common role family>: <distinctive skills>`. Distinctive skills are listed "
              f"by at least {MIN_SKILL_SHARE:.0%} of the cluster's jobs and are more common there than in all "
              "clustered jobs (lift above 1), highest lift first.", "",
              "| Cluster | Jobs | Role families | Distinctive skills |", "|---|---:|---|---|",
              *[f"| {r.name} | {r.jobs:,} ({r.share_of_jobs:.1%}) | {r.roles} | "
                f"{', '.join(r.distinctive_skills) or 'none'} |" for r in clusters.itertuples()], "",
              "## Agreement with the title-based role families", "",
              "| Adjusted Rand index | Normalized mutual information | Purity | Purity baseline |",
              "|---:|---:|---:|---:|",
              f"| {scores['ari']:.3f} | {scores['nmi']:.3f} | {scores['purity']:.3f} | {scores['purity_baseline']:.3f} |",
              "",
              "ARI and NMI are 0 for random clusters and 1 when the clusters reproduce the role families exactly. "
              "Purity is the share of jobs whose cluster's most common role family is their own; the baseline is "
              "the purity of one single cluster (the largest family's share), and purity also grows with k, so "
              "compare it with the baseline rather than reading it alone. Jobs without technical skills are "
              "left out of these scores."]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# --- pipeline ---------------------------------------------------------------------------
def run(kind: str = "skills", k: int | None = None, ks=K_RANGE, out: Path = CLUSTERS,
        results_dir: Path = RESULTS_DIR, jobs: pd.DataFrame | None = None, X: np.ndarray | None = None,
        command: str | None = None) -> dict:
    """Cluster the jobs, save the assignments, and write the plots and report."""
    jobs = load_jobs() if jobs is None else jobs
    X = job_features(kind, jobs) if X is None else X
    if len(X) != len(jobs):
        raise ValueError("feature rows must match the jobs")
    has = np.linalg.norm(X, axis=1) > 0 if X.shape[1] else np.zeros(len(X), dtype=bool)
    Xc = X[has]
    if len(Xc) < 3:
        raise ClusteringInputError(f"clustering needs at least 3 jobs with features; found {len(Xc)}")
    if k is None:
        table, models = _scan(Xc, ks, SEED, SILHOUETTE_SAMPLE)
        chosen = best_k(table)
        model, notes = models[chosen], selection_notes(table, chosen)
    else:
        if not 2 <= k < len(Xc):
            raise ClusteringInputError(f"k must be from 2 to {len(Xc) - 1} (the number of jobs with features, minus 1)")
        table, chosen, model, notes = None, k, fit(Xc, k), []
    labels = np.full(len(X), NO_SKILLS, dtype=int)
    labels[has] = model.labels_
    clusters = describe(jobs, labels)
    names = dict(zip(clusters["cluster"], clusters["name"]))
    scores = agreement(jobs.loc[has, "role_family"], labels[has])
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"job_id": jobs["job_id"].to_numpy(), "cluster": labels,
                  "cluster_name": [names[c] for c in labels]}).to_parquet(out, index=False)
    if table is not None:
        plot_k_selection(table, chosen, results_dir / "cluster_k_selection.png")
    explained = plot_clusters(X, labels, names, results_dir / "job_clusters_pca.png")
    if command is None:  # the k values actually tried, not just requested
        command = f"python -m skillpath.recsys.clusters --features {kind}" + (
            f" --k {k}" if k else f" --k-min {table['k'].min()} --k-max {table['k'].max()}")
    write_report(results_dir / "job_clusters.md", command=command, kind=kind, n_jobs=len(jobs),
                 n_no_skills=int((~has).sum()), table=table, chosen=chosen, notes=notes, clusters=clusters,
                 scores=scores, pca_explained=explained)
    return {"k": chosen, "k_table": table, "notes": notes, "clusters": clusters, "agreement": scores,
            "labels": labels, "pca_explained": explained}


def load_clusters(path: Path = CLUSTERS) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError("run `python -m skillpath.recsys.clusters` first")
    return pd.read_parquet(path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--features", choices=FEATURES, default="skills")
    parser.add_argument("--k", type=int, default=None, help="number of clusters (default: chosen by silhouette)")
    parser.add_argument("--k-min", type=int, default=None, help=f"smallest k to try (default {K_RANGE.start})")
    parser.add_argument("--k-max", type=int, default=None, help=f"largest k to try (default {K_RANGE.stop - 1})")
    argv = sys.argv[1:] if argv is None else argv
    args = parser.parse_args(argv)
    if args.k is not None and (args.k_min is not None or args.k_max is not None):
        parser.error("--k fixes the number of clusters; leave out --k-min and --k-max")
    if args.k is not None and args.k < 2:
        parser.error("--k must be at least 2")
    k_min = K_RANGE.start if args.k_min is None else args.k_min
    k_max = K_RANGE.stop - 1 if args.k_max is None else args.k_max
    if args.k is None and not 2 <= k_min <= k_max:
        parser.error(f"need 2 <= --k-min <= --k-max (got {k_min} and {k_max}; the defaults are "
                     f"{K_RANGE.start} and {K_RANGE.stop - 1})")
    command = " ".join(["python -m skillpath.recsys.clusters", *argv])
    t0 = time.time()
    try:
        result = run(args.features, args.k, range(k_min, k_max + 1), command=command)
    except ClusteringInputError as error:  # other errors are bugs: keep their traceback
        parser.error(str(error))
    print(f"k = {result['k']} ({time.time() - t0:.0f}s); agreement with role families: {result['agreement']}")
    for note in result["notes"]:
        print("note:", note)
    print(result["clusters"][["name", "jobs", "roles"]].to_string(index=False))
    print(f"-> {CLUSTERS}, {RESULTS_DIR / 'job_clusters.md'}")


if __name__ == "__main__":
    main()
