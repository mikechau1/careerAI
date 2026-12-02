"""Hand-labeling worksheet for M4-01.

    python -m skillpath.eval.label_candidates build                      # write the worksheet
    python -m skillpath.eval.label_candidates build --per-profile 10     # more jobs per profile
    python -m skillpath.eval.label_candidates build --blind              # hide heuristic grades and model ranks
    python -m skillpath.eval.label_candidates apply                      # worksheet -> eval/qrels_manual.csv

`build` picks --per-profile jobs for each profile from the union of the models' top-K lists.
Jobs that already have a label in eval/qrels_manual.csv are skipped, so you can label a small
batch first, run `apply`, and later `build` a further batch. `build` refuses to overwrite a
worksheet that has unsaved grades; run `apply` first (or pass --force).
Most of those jobs get a high heuristic grade, so a random sample would add little. The picks are:

- --consensus jobs that every model ranks (anchors),
- the rest favour jobs where the models disagree (only some models rank them) and jobs
  the heuristic judge put near the relevance threshold (grade 1-2).

Fill `human_grade` (0-3) in eval/label_candidates.csv, using eval/label_candidates.md to read
the profile and job details. Then run `apply`. Blank cells are skipped unless you pass
`--confirm-blank` (record the heuristic grade) or `--confirm-llm` (record the LLM draft in
eval/label_draft_llm.csv) to confirm the cells you reviewed and agree with.

Grades: 3 = strong fit (right role, you would apply and likely be a good candidate),
2 = relevant (right or adjacent role, decent skill fit), 1 = weak (loosely related or poor fit),
0 = irrelevant. Grade >= 2 counts as relevant in P/R/F1.
"""

import argparse
import re

import pandas as pd

from skillpath.config import ROOT_DIR
from skillpath.eval import judge
from skillpath.eval.harness import QRELS_MANUAL, get_models, judge_pool
from skillpath.eval.profiles import load_profiles
from skillpath.recsys.base import load_jobs

MODELS = ["tfidf", "semantic", "hybrid-text", "hybrid"]
TOP_K = 10
PER_PROFILE = 4
N_CONSENSUS = 1
SHEET = ROOT_DIR / "eval" / "label_candidates.csv"
GUIDE = ROOT_DIR / "eval" / "label_candidates.md"
DRAFT = ROOT_DIR / "eval" / "label_draft_llm.csv"  # optional: profile_id, job_id, llm_grade, llm_reason


def _clean(text: str, n: int) -> str:
    text = re.sub(r"\s+", " ", str(text)).strip()
    return text if len(text) <= n else text[:n].rstrip() + "..."


def select_candidates(profile, models: dict, jobs_by_id: pd.DataFrame, per_profile: int = PER_PROFILE,
                      n_consensus: int = N_CONSENSUS, done: frozenset = frozenset()) -> pd.DataFrame:
    """Pick the jobs to hand-label for one profile. Returns one row per job.

    `done` holds (profile_id, job_id) pairs that already have a manual label; they are skipped."""
    ranks: dict[str, dict[str, int]] = {}
    for name, model in models.items():
        for r, jid in enumerate(model.recommend(profile, k=TOP_K)["job_id"].tolist(), start=1):
            if (profile.profile_id, jid) not in done:
                ranks.setdefault(jid, {})[name] = r
    grades = judge_pool(profile, set(ranks), jobs_by_id, {})
    df = pd.DataFrame({
        "job_id": list(ranks),
        "n_models": [len(ranks[j]) for j in ranks],
        "mean_rank": [sum(ranks[j].values()) / len(ranks[j]) for j in ranks],
        "grade": [grades[j] for j in ranks],
        "models": [" ".join(f"{m}#{r}" for m, r in ranks[j].items()) for j in ranks],
    })
    df["borderline"] = df["grade"] < 3
    consensus = df[df["n_models"] == len(models)].sort_values("mean_rank").head(n_consensus)
    rest = df.drop(consensus.index).sort_values(
        ["borderline", "n_models", "mean_rank"], ascending=[False, True, True]
    ).head(per_profile - len(consensus))
    return pd.concat([consensus, rest]).sort_values(["grade", "job_id"]).reset_index(drop=True)


def _has_unsaved_grades() -> bool:
    if not SHEET.exists():
        return False
    sheet = pd.read_csv(SHEET, dtype={"human_grade": "object"})
    saved = {}
    if QRELS_MANUAL.exists():
        saved = {(r.profile_id, r.job_id): int(r.grade) for r in pd.read_csv(QRELS_MANUAL).itertuples()}
    for r in sheet[sheet["human_grade"].notna()].itertuples():
        if saved.get((r.profile_id, r.job_id)) != int(float(r.human_grade)):
            return True
    return False


def build(blind: bool = False, per_profile: int = PER_PROFILE, n_consensus: int = N_CONSENSUS, force: bool = False):
    if _has_unsaved_grades() and not force:
        raise SystemExit(f"{SHEET.name} has grades that were not applied yet. Run `apply` first, or pass --force.")
    done = frozenset((r.profile_id, r.job_id) for r in pd.read_csv(QRELS_MANUAL).itertuples()) \
        if QRELS_MANUAL.exists() else frozenset()
    draft = {(r.profile_id, r.job_id): (int(r.llm_grade), r.llm_reason) for r in pd.read_csv(DRAFT).itertuples()} \
        if DRAFT.exists() else {}
    profiles = load_profiles()
    jobs_by_id = load_jobs().set_index("job_id")
    models = get_models(MODELS)
    rows, md = [], [
        "# Labeling guide (M4-01)\n",
        "Grade each job for the profile **as if you were that person looking for the target role**.\n",
        "| Grade | Meaning |\n|---|---|\n"
        "| 3 | Strong fit: right role, the profile's skills cover most of what the job asks for |\n"
        "| 2 | Relevant: right or adjacent role, decent skill fit |\n"
        "| 1 | Weak: loosely related, or the role fits but the skills or level clearly don't |\n"
        "| 0 | Irrelevant |\n",
        "Enter grades in `eval/label_candidates.csv`, column `human_grade`. Grade >= 2 counts as relevant.\n",
    ]
    for p in profiles:
        cand = select_candidates(p, models, jobs_by_id, per_profile, n_consensus, done)
        md.append(f"\n---\n\n## {p.profile_id}: target role **{p.target_role}**\n")
        md.append(f"- Title: {p.title} | Years: {p.years_experience} | Degree: {p.highest_degree}")
        md.append(f"- Skills: {', '.join(p.skills)}")
        md.append(f"- Resume excerpt: {_clean(p.text, 600)}\n")
        pskills = set(p.skills)
        for c in cand.itertuples():
            j = jobs_by_id.loc[c.job_id]
            listed = list(j["skills_listed"])
            have = [s for s in listed if s in pskills]
            lack = [s for s in listed if s not in pskills]
            row = {"profile_id": p.profile_id, "job_id": c.job_id, "title": j["title"], "company": j["company"],
                   "level": j["level"], "role_family": j["role_family"],
                   "skills_matched": "; ".join(have), "skills_missing": "; ".join(lack[:10])}
            if not blind:
                row.update({"heuristic_grade": c.grade, "models": c.models})
            llm = draft.get((p.profile_id, c.job_id))
            if draft:
                row.update({"llm_grade": llm[0] if llm else "", "llm_reason": llm[1] if llm else ""})
            row.update({"human_grade": "", "note": ""})
            rows.append(row)
            md.append(f"**`{c.job_id}`  {j['title']}**, {j['company']} ({j['level']}, {j['role_family']})")
            if not blind:
                md.append(f"- heuristic grade {c.grade}; ranked by: {c.models}")
            if llm:
                md.append(f"- LLM draft: grade {llm[0]}. {llm[1]}")
            md.append(f"- Skills you match: {', '.join(have) or 'none'}")
            md.append(f"- Skills you lack: {', '.join(lack[:10]) or 'none'}")
            md.append(f"- {_clean(j['description'], 400)}\n")
    pd.DataFrame(rows).to_csv(SHEET, index=False)
    GUIDE.write_text("\n".join(md), encoding="utf-8")
    print(f"wrote {SHEET.relative_to(ROOT_DIR)} ({len(rows)} rows) and {GUIDE.relative_to(ROOT_DIR)}")


def apply(confirm_blank: bool = False, confirm_llm: bool = False):
    sheet = pd.read_csv(SHEET, dtype={"human_grade": "object"})
    if confirm_blank and "heuristic_grade" not in sheet:
        raise SystemExit("--confirm-blank needs a worksheet built without --blind")
    if confirm_llm and "llm_grade" not in sheet:
        raise SystemExit(f"--confirm-llm needs {DRAFT.name} when the worksheet is built")
    new, skipped = [], 0
    for r in sheet.itertuples():
        g = r.human_grade
        if pd.isna(g) or str(g).strip() == "":
            if confirm_llm and pd.notna(getattr(r, "llm_grade", None)) and str(r.llm_grade) != "":
                g = r.llm_grade
            elif confirm_blank:
                g = r.heuristic_grade
            else:
                skipped += 1
                continue
        g = int(float(g))
        if not 0 <= g <= 3:
            raise SystemExit(f"grade out of range for {r.profile_id}/{r.job_id}: {g}")
        new.append({"profile_id": r.profile_id, "job_id": r.job_id, "grade": g})
    if not new:
        print(f"no labels to write: all {skipped} rows are blank (fill human_grade or use --confirm-blank)")
        return
    out = pd.DataFrame(new)
    if QRELS_MANUAL.exists():
        old = pd.read_csv(QRELS_MANUAL)
        out = pd.concat([old, out]).drop_duplicates(["profile_id", "job_id"], keep="last")
    out.to_csv(QRELS_MANUAL, index=False)
    for ref, name in (("heuristic_grade", "the heuristic"), ("llm_grade", "the LLM draft")):
        if ref in sheet:
            mine = pd.DataFrame(new).merge(sheet[["profile_id", "job_id", ref]].dropna(), on=["profile_id", "job_id"])
            mine[ref] = mine[ref].astype(int)
            changed = int((mine["grade"] != mine[ref]).sum())
            rel = judge.RELEVANT_GRADE
            flips = int(((mine["grade"] >= rel) != (mine[ref] >= rel)).sum())
            print(f"{changed} of {len(mine)} labels differ from {name}; {flips} flip relevant/not relevant")
    print(f"wrote {len(new)} labels to {QRELS_MANUAL.relative_to(ROOT_DIR)} ({skipped} blank rows skipped)")


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--blind", action="store_true", help="hide heuristic grades and model ranks")
    b.add_argument("--per-profile", type=int, default=PER_PROFILE, help="jobs to label per profile")
    b.add_argument("--consensus", type=int, default=N_CONSENSUS, help="of those, jobs every model ranks")
    b.add_argument("--force", action="store_true", help="overwrite a worksheet with unsaved grades")
    a = sub.add_parser("apply")
    a.add_argument("--confirm-blank", action="store_true", help="blank cells take the heuristic grade")
    a.add_argument("--confirm-llm", action="store_true", help="blank cells take the LLM draft grade")
    args = parser.parse_args()
    build(args.blind, args.per_profile, args.consensus, args.force) if args.cmd == "build" else apply(args.confirm_blank, args.confirm_llm)


if __name__ == "__main__":
    main()
