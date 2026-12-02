"""Evidence-grounded job/course explanations, independent of ranking and UI.

    explainer = Explainer()  # deterministic; never reads provider credentials
    bundle = explainer.explain(profile, jobs=jobs, gaps=gaps, courses=courses)
    payload = bundle.to_dict()

Use Explainer.from_env() to explicitly enable the configured OpenAI/Azure provider,
or inject any provider with generate(context) -> JSON/dict. Generation is
constrained to selecting/ordering approved, cited claims. Arbitrary generated
prose cannot be reliably verified, so it is never accepted or displayed.
One provider call is made per bundle, with deterministic fallback on any failure
or invalid selection. Provider input includes only sanitized evidence, approved
claims, and the explanation question; raw resume text is never sent.

IDs retrieve only recommendations already selected by M2. Explanations describe
supported fit observations, not exact hybrid score attribution. Missing posting
or catalog evidence is explicitly distinguished from recommendation metadata.
"""

import json
from dataclasses import replace
from urllib.parse import quote

from skillpath.agents.evidence import EvidenceRetriever
from skillpath.agents.explanation_models import Evidence, ExplanationBundle, GroundedClaim, RecommendationExplanation
from skillpath.agents.guardrails import check_request, unsafe_payload, validate_selection
from skillpath.profile import Profile
from skillpath.validation import validate_profile


def _claims(profile: Evidence, evidence: tuple[Evidence, ...]) -> tuple[RecommendationExplanation, ...]:
    jobs = {e.item_id: e for e in evidence if e.kind == "job_posting"}
    catalog = {e.item_id: e for e in evidence if e.kind == "course_catalog"}
    gaps = {e.item_id: e for e in evidence if e.kind == "skill_gap" and e.fields["status"] in {"Missing", "Improve"}}
    have, role = set(profile.fields["skills"]), profile.fields["target_role"]
    items = []
    for snapshot in evidence:
        if snapshot.kind not in {"job_result", "course_result"}:
            continue
        kind = "job" if snapshot.kind == "job_result" else "course"
        document = (jobs if kind == "job" else catalog).get(snapshot.item_id)
        basis = document if document is not None else snapshot
        title = basis.fields.get("title") or snapshot.fields.get("title") or snapshot.item_id
        claims, caveats = [], []

        def add(label, text, *sources):
            claims.append(GroundedClaim(f"{kind}:{quote(snapshot.item_id, safe='')}:{label}", text,
                                        tuple(source.evidence_id for source in sources)))

        if kind == "job":
            required = set(document.fields["skills"]) if document is not None else set()
            matched = sorted(required & have)
            if matched:
                add("fit", "Your supplied profile overlaps with posting-listed skills: " + ", ".join(matched) + ".",
                    profile, document)
            elif role and basis.fields.get("role_family") == role:
                add("fit", f"The recorded role family matches your target role, {role}.", profile, basis)
            else:
                add("selected", f"M2 returned the job recommendation: {title}.", snapshot)
            if basis.fields.get("company"):
                add("company", f"The recorded company is {basis.fields['company']}.", basis)
            if required - have:
                add("missing", "Posting-listed skills absent from your supplied profile include " +
                    ", ".join(sorted(required - have)[:5]) + ".", profile, document)
            relevant = sorted(required & gaps.keys())
            if relevant:
                add("gaps", "The skill-gap analysis flags " + ", ".join(
                    f"{s} ({gaps[s].fields['status']})" for s in relevant[:5]) + ".",
                    document, *(gaps[s] for s in relevant[:5]))
            caveats.append("These are evidence-based fit observations, not exact hybrid score attribution or a hiring guarantee.")
            if document is None:
                caveats.append("Posting evidence is unavailable or excluded; only recommendation metadata is available.")
            else:
                caveats.append("A dataset posting does not establish that this opening is still available.")
        else:
            gap = gaps.get(snapshot.fields.get("gap_skill"))
            if gap is not None:
                add("gap", f"M2 recommended this course for your {gap.item_id} gap ({gap.fields['status']}).", snapshot, gap)
            else:
                add("selected", f"M2 returned the course recommendation: {title}.", snapshot)
                caveats.append("No corresponding skill-gap evidence was supplied for this course.")
            if document is not None and document.fields["skills"]:
                add("tags", "Catalog skill tags include " + ", ".join(document.fields["skills"][:5]) + ".", document)
            if basis.fields.get("difficulty"):
                add("difficulty", f"The recorded difficulty is {basis.fields['difficulty']}.", basis)
            if document is None:
                caveats.append("Catalog evidence is unavailable or excluded; course details are limited to recommendation metadata.")
            caveats.append("These records do not verify official prerequisites, current availability, or employment outcomes.")
        items.append(RecommendationExplanation(kind, snapshot.item_id, title, "deterministic", tuple(claims), tuple(caveats)))
    return tuple(items)


class Explainer:
    def __init__(self, *, retriever: EvidenceRetriever | None = None, provider=None):
        self.retriever = retriever if retriever is not None else EvidenceRetriever()
        self.provider = provider

    @classmethod
    def from_env(cls, *, retriever: EvidenceRetriever | None = None):
        from skillpath.agents.llm import provider_from_env
        return cls(retriever=retriever, provider=provider_from_env())

    def explain(self, profile: Profile, *, jobs=None, gaps=None, courses=None,
                request: str = "Explain these career recommendations.") -> ExplanationBundle:
        """Accept M2 DataFrames or WorkflowResult record lists; never mutate them."""
        reason = check_request(request)
        if reason:
            return ExplanationBundle("blocked", (), (), (), "not_called", reason)
        validate_profile(profile)
        if not isinstance(profile, Profile) or not isinstance(profile.skills, list) or any(
            not isinstance(s, str) for s in profile.skills
        ) or (profile.target_role is not None and not isinstance(profile.target_role, str)):
            raise ValueError("a valid Profile with skill names is required")
        fields = {"skills": sorted(set(profile.skills)), "target_role": profile.target_role}
        if unsafe_payload(fields):
            return ExplanationBundle("blocked", (), (), (), "not_called", "Profile metadata contains instruction-like content.")
        profile_evidence = Evidence("profile:current", "profile", "current", "supplied profile", fields)
        pack = self.retriever.retrieve(jobs=jobs, gaps=gaps, courses=courses)
        items = _claims(profile_evidence, pack.evidence)
        if not items:
            return ExplanationBundle("empty", (), pack.evidence, pack.warnings, "not_called",
                                     "No safe job or course recommendation evidence was supplied.")
        evidence = (profile_evidence, *pack.evidence)
        warnings = list(pack.warnings)
        status = "not_configured"
        if self.provider is not None:
            from skillpath.agents.llm import selection_context
            context, offered = selection_context(evidence, items)
            try:
                # Avoid an unexpectedly large provider request; fallback still covers all items.
                if len(json.dumps(context, ensure_ascii=False)) > 80000:
                    raise ValueError("context too large")
                response = self.provider.generate(context)
            except Exception:
                status = "failed"
                warnings.append("Provider unavailable or failed; deterministic evidence-based explanations used.")
            else:
                try:
                    selections = validate_selection(response, offered)
                    selected = []
                    for item, aliases in zip(items, offered):
                        by_id = {alias.claim_id: original for alias, original in zip(aliases.claims, item.claims)}
                        claims = tuple(by_id[c] for c in selections[(aliases.kind, aliases.item_id)])
                        selected.append(replace(item, claims=claims, mode="llm"))
                    items, status = tuple(selected), "used"
                except Exception:
                    status = "rejected"
                    warnings.append("Unsupported provider output rejected; deterministic evidence-based explanations used.")
        return ExplanationBundle("completed", items, evidence, tuple(warnings), status)
