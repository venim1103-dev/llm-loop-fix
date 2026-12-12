"""Pure-Python WP07 development selection, calibrated problem-clustered confirmation, and preservation gating."""

from dataclasses import asdict, dataclass
import hashlib
import json
import math
import random
from typing import Any, Literal, Sequence

from .records import (
    BatchLimits,
    DatasetManifest,
    EvaluationRunIdentity,
    GenerationRecord,
    _reject_constant,
    _unique_object,
    audit_dataset_overlaps,
    pair_generation_records,
)


_MIN_CONFIRMATION_PROBLEMS_FLOOR = 16


def _is_plain_finite(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def _is_sha256(value: Any) -> bool:
    return type(value) is str and len(value) == 64 and all(ch in "0123456789abcdef" for ch in value)


def _canonical_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def _betacf(a: float, b: float, x: float) -> float:
    """Evaluate continued fraction for regularized incomplete beta I_x(a, b) via modified Lentz method."""
    max_iter = 200
    eps = 3.0e-14
    fpmin = 1.0e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _regularized_incomplete_beta(x: float, a: float, b: float) -> float:
    """Compute regularized incomplete beta function I_x(a, b) for x in [0, 1], a > 0, b > 0."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_bt = (
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log(1.0 - x)
    )
    bt = math.exp(log_bt)
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def student_t_cdf(t_value: float, df: int) -> float:
    """Exact Student-t cumulative distribution function in pure Python."""
    if not _is_plain_finite(t_value):
        raise ValueError("t_value must be finite")
    if type(df) is not int or df < 1:
        raise ValueError("df must be a positive integer")
    t = float(t_value)
    if t == 0.0:
        return 0.5
    x = df / (df + t * t)
    ib = _regularized_incomplete_beta(x, 0.5 * df, 0.5)
    if t > 0.0:
        return 1.0 - 0.5 * ib
    return 0.5 * ib


def student_t_quantile(probability: float, df: int) -> float:
    """Exact upper-tail Student-t quantile for probability in (0.5, 1.0) via monotone bisection."""
    if not _is_plain_finite(probability) or not 0.5 < probability < 1.0:
        raise ValueError("probability must be finite and strictly in (0.5, 1.0)")
    if type(df) is not int or df < 1:
        raise ValueError("df must be a positive integer")
    target = float(probability)
    lo = 0.0
    hi = 1.0
    while student_t_cdf(hi, df) < target:
        hi *= 2.0
        if hi > 1e12:
            raise ValueError("Student-t quantile bracket overflow")
    for _ in range(96):
        mid = 0.5 * (lo + hi)
        if student_t_cdf(mid, df) < target:
            lo = mid
        else:
            hi = mid
        if hi - lo <= 1e-13 * max(1.0, hi):
            break
    return 0.5 * (lo + hi)


@dataclass(frozen=True)
class ProblemClusteredStats:
    """Calibrated problem-clustered paired uncertainty summary."""

    problem_count: int
    mean_delta: float
    std_delta: float
    standard_error: float
    confidence_level: float
    t_critical: float
    ci_lower: float
    ci_upper: float
    permutation_method: Literal["exact_sign_flip", "monte_carlo_sign_flip"]
    permutation_replicates: int
    permutation_seed: int
    permutation_p_value: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_problem_clustered_stats(
    problem_deltas: Sequence[float],
    *,
    confidence_level: float = 0.95,
    permutation_replicates: int = 4096,
    permutation_seed: int = 0,
) -> ProblemClusteredStats:
    """Compute paired Studentized-t CI and valid one-sided sign-flip permutation p-value over problem deltas."""
    deltas = tuple(float(d) for d in problem_deltas)
    n = len(deltas)
    if n < 2:
        raise ValueError("Problem-clustered statistics require at least 2 problems")
    if any(not _is_plain_finite(d) or not -1.0 <= d <= 1.0 for d in problem_deltas):
        raise ValueError("Problem accuracy deltas must be finite values in [-1.0, 1.0]")
    if not _is_plain_finite(confidence_level) or not 0.5 < confidence_level <= 0.9999:
        raise ValueError("confidence_level must be finite and in (0.5, 0.9999]")
    if type(permutation_replicates) is not int or not 512 <= permutation_replicates <= 100000:
        raise ValueError("permutation_replicates must be an integer in [512, 100000]")
    if type(permutation_seed) is not int or not 0 <= permutation_seed < 2 ** 32:
        raise ValueError("permutation_seed must be a bounded plain integer")

    mean_delta = sum(deltas) / n
    sq_dev = sum((d - mean_delta) ** 2 for d in deltas)
    variance = sq_dev / (n - 1)
    std_delta = math.sqrt(max(0.0, variance))
    standard_error = std_delta / math.sqrt(n)
    t_crit = student_t_quantile(0.5 + 0.5 * float(confidence_level), n - 1)
    half_width = t_crit * standard_error
    ci_lower = mean_delta - half_width
    ci_upper = mean_delta + half_width

    obs_sum = sum(deltas)
    tol = 1e-12
    if n <= 14:
        method: Literal["exact_sign_flip", "monte_carlo_sign_flip"] = "exact_sign_flip"
        total_perms = 1 << n
        ge_count = 0
        for mask in range(total_perms):
            s = 0.0
            for idx, d in enumerate(deltas):
                s += d if (mask >> idx) & 1 else -d
            if s >= obs_sum - tol:
                ge_count += 1
        p_value = ge_count / total_perms
        reps_used = total_perms
    else:
        method = "monte_carlo_sign_flip"
        rng = random.Random(permutation_seed)
        ge_count = 0
        for _ in range(permutation_replicates):
            bits = rng.getrandbits(n)
            s = 0.0
            for idx, d in enumerate(deltas):
                s += d if (bits >> idx) & 1 else -d
            if s >= obs_sum - tol:
                ge_count += 1
        # Phipson & Smyth (2010) valid Monte Carlo permutation p-value
        p_value = (1 + ge_count) / (1 + permutation_replicates)
        reps_used = permutation_replicates

    return ProblemClusteredStats(
        problem_count=n,
        mean_delta=mean_delta,
        std_delta=std_delta,
        standard_error=standard_error,
        confidence_level=float(confidence_level),
        t_critical=t_crit,
        ci_lower=ci_lower,
        ci_upper=ci_upper,
        permutation_method=method,
        permutation_replicates=reps_used,
        permutation_seed=permutation_seed,
        permutation_p_value=p_value,
    )


def _tail_degeneration_flag(record: GenerationRecord) -> bool | None:
    """Extract independent tail-degeneration observation without inferring from length caps."""
    health = record.health
    if health is None:
        return None
    token_tail = health.token_tail
    if token_tail is not None and token_tail.status == "complete" and token_tail.meets_threshold is not None:
        if health.tail_degeneration_detected is not None:
            return bool(token_tail.meets_threshold or health.tail_degeneration_detected)
        return bool(token_tail.meets_threshold)
    if health.tail_degeneration_detected is not None:
        return bool(health.tail_degeneration_detected)
    return None


def _summarize_paired_batch(pairs: Sequence[tuple[GenerationRecord, GenerationRecord]]) -> dict[str, Any]:
    """Summarize paired quality, usability, and tail-degeneration transitions globally and per problem."""
    if not pairs:
        raise ValueError("Paired summary requires at least one paired record")

    base_correct = 0
    cand_correct = 0
    rescued = 0
    regressed = 0
    both_correct = 0
    both_wrong = 0
    not_comparable = 0

    usability_complete = True
    usable_rescues = 0
    usable_regressions = 0
    unusable_rescued_answers = 0
    cand_non_usable = 0
    base_non_usable = 0

    tail_complete = True
    new_tail_degenerations = 0
    resolved_tail_degenerations = 0

    by_item_raw: dict[str, list[tuple[GenerationRecord, GenerationRecord]]] = {}
    for orig, edit in pairs:
        by_item_raw.setdefault(orig.key.item_id, []).append((orig, edit))

        # Quality comparison
        oq = orig.quality
        eq = edit.quality
        if (
            oq is None
            or eq is None
            or oq.grader_status != "graded"
            or eq.grader_status != "graded"
            or oq.correctness is None
            or eq.correctness is None
            or (oq.extractor_id, oq.grader_id) != (eq.extractor_id, eq.grader_id)
        ):
            not_comparable += 1
        else:
            oc = bool(oq.correctness)
            ec = bool(eq.correctness)
            if oc:
                base_correct += 1
            if ec:
                cand_correct += 1
            if oc and ec:
                both_correct += 1
            elif (not oc) and ec:
                rescued += 1
                if eq.usability != "usable":
                    unusable_rescued_answers += 1
            elif oc and (not ec):
                regressed += 1
            else:
                both_wrong += 1

        # Usability comparison
        if (
            oq is None
            or eq is None
            or oq.usability == "unavailable"
            or eq.usability == "unavailable"
            or oq.extractor_id != eq.extractor_id
        ):
            usability_complete = False
        else:
            ou = oq.usability == "usable"
            eu = eq.usability == "usable"
            if not ou:
                base_non_usable += 1
            if not eu:
                cand_non_usable += 1
            if ou and (not eu):
                usable_regressions += 1
            elif (not ou) and eu:
                usable_rescues += 1

        # Tail degeneration comparison
        ot = _tail_degeneration_flag(orig)
        et = _tail_degeneration_flag(edit)
        if ot is None or et is None:
            tail_complete = False
        else:
            if (not ot) and et:
                new_tail_degenerations += 1
            elif ot and (not et):
                resolved_tail_degenerations += 1

    total = len(pairs)
    quality_complete = not_comparable == 0
    baseline_accuracy = base_correct / total if quality_complete else None
    candidate_accuracy = cand_correct / total if quality_complete else None
    net_correct = rescued - regressed if quality_complete else None
    net_accuracy_gain = (candidate_accuracy - baseline_accuracy) if quality_complete else None
    regression_rate = regressed / total if quality_complete else None

    by_item: list[dict[str, Any]] = []
    for item_id in sorted(by_item_raw):
        item_pairs = by_item_raw[item_id]
        item_n = len(item_pairs)
        item_base_c = 0
        item_cand_c = 0
        item_resc = 0
        item_regr = 0
        item_ok = True
        for orig, edit in item_pairs:
            oq, eq = orig.quality, edit.quality
            if (
                oq is None
                or eq is None
                or oq.grader_status != "graded"
                or eq.grader_status != "graded"
                or oq.correctness is None
                or eq.correctness is None
                or (oq.extractor_id, oq.grader_id) != (eq.extractor_id, eq.grader_id)
            ):
                item_ok = False
            else:
                oc = bool(oq.correctness)
                ec = bool(eq.correctness)
                if oc:
                    item_base_c += 1
                if ec:
                    item_cand_c += 1
                if (not oc) and ec:
                    item_resc += 1
                elif oc and (not ec):
                    item_regr += 1
        by_item.append(
            {
                "item_id": item_id,
                "paired_samples": item_n,
                "quality_complete": item_ok,
                "baseline_accuracy": item_base_c / item_n if item_ok else None,
                "candidate_accuracy": item_cand_c / item_n if item_ok else None,
                "accuracy_delta": (item_cand_c - item_base_c) / item_n if item_ok else None,
                "rescued": item_resc,
                "regressed": item_regr,
            }
        )

    return {
        "paired_samples": total,
        "problem_count": len(by_item),
        "quality_complete": quality_complete,
        "baseline_correct": base_correct,
        "candidate_correct": cand_correct,
        "both_correct": both_correct,
        "rescued": rescued,
        "regressed": regressed,
        "both_wrong": both_wrong,
        "not_comparable": not_comparable,
        "net_correct_samples": net_correct,
        "baseline_accuracy": baseline_accuracy,
        "candidate_accuracy": candidate_accuracy,
        "net_accuracy_gain": net_accuracy_gain,
        "correctness_regression_rate": regression_rate,
        "usability_complete": usability_complete,
        "usable_rescues": usable_rescues,
        "usable_regressions": usable_regressions,
        "unusable_rescued_answers": unusable_rescued_answers,
        "baseline_non_usable": base_non_usable,
        "candidate_non_usable": cand_non_usable,
        "tail_health_complete": tail_complete,
        "new_tail_degenerations": new_tail_degenerations,
        "resolved_tail_degenerations": resolved_tail_degenerations,
        "by_item": tuple(by_item),
    }


@dataclass(frozen=True)
class DevelopmentSelectionPolicy:
    """Immutable predeclared WP07 development candidate selection policy."""

    min_net_accuracy_gain: float = 0.0
    max_correctness_regression_rate: float = 0.05
    require_usable_answers: bool = True
    max_usability_regressions: int = 0
    max_new_tail_degenerations: int = 0
    allow_unavailable_tail_health: bool = False
    require_clean_perplexity: bool = False
    max_clean_perplexity_ratio: float = 1.25
    tie_break_rule: Literal["smallest_perturbation_then_alpha"] = "smallest_perturbation_then_alpha"
    schema_version: int = 1

    def __post_init__(self) -> None:
        if not _is_plain_finite(self.min_net_accuracy_gain) or not 0.0 <= self.min_net_accuracy_gain <= 1.0:
            raise ValueError("min_net_accuracy_gain must be finite and in [0, 1]")
        if not _is_plain_finite(self.max_correctness_regression_rate) or not 0.0 <= self.max_correctness_regression_rate <= 1.0:
            raise ValueError("max_correctness_regression_rate must be finite and in [0, 1]")
        for name in ("require_usable_answers", "allow_unavailable_tail_health", "require_clean_perplexity"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be a boolean")
        for name in ("max_usability_regressions", "max_new_tail_degenerations"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if not _is_plain_finite(self.max_clean_perplexity_ratio) or self.max_clean_perplexity_ratio < 1.0:
            raise ValueError("max_clean_perplexity_ratio must be finite and >= 1.0")
        if self.tie_break_rule != "smallest_perturbation_then_alpha":
            raise ValueError("Unsupported tie_break_rule")
        if type(self.schema_version) is not int or self.schema_version != 1:
            raise ValueError("schema_version must be 1")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "min_net_accuracy_gain": float(self.min_net_accuracy_gain),
            "max_correctness_regression_rate": float(self.max_correctness_regression_rate),
            "require_usable_answers": self.require_usable_answers,
            "max_usability_regressions": self.max_usability_regressions,
            "max_new_tail_degenerations": self.max_new_tail_degenerations,
            "allow_unavailable_tail_health": self.allow_unavailable_tail_health,
            "require_clean_perplexity": self.require_clean_perplexity,
            "max_clean_perplexity_ratio": float(self.max_clean_perplexity_ratio),
            "tie_break_rule": self.tie_break_rule,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DevelopmentSelectionPolicy":
        if type(data) is not dict:
            raise ValueError("DevelopmentSelectionPolicy requires a JSON object")
        return cls(**data)

    @property
    def sha256(self) -> str:
        return hashlib.sha256(_canonical_json(self.to_dict()).encode("ascii")).hexdigest()


@dataclass(frozen=True)
class CandidateSelectionSpec:
    """Metadata identifying a single nonzero development candidate arm."""

    candidate_id: str
    alpha: float
    proposal_sha256: str | None = None
    stored_delta_frobenius_norm: float | None = None
    clean_perplexity: float | None = None

    def __post_init__(self) -> None:
        if type(self.candidate_id) is not str or not self.candidate_id.strip() or len(self.candidate_id.encode("utf-8")) > 256:
            raise ValueError("candidate_id must be a nonempty UTF-8 string up to 256 bytes")
        if not _is_plain_finite(self.alpha) or not 0.0 < self.alpha <= 6.0:
            raise ValueError("Candidate alpha must be finite and in (0, 6]")
        object.__setattr__(self, "alpha", float(self.alpha))
        if self.proposal_sha256 is not None and not _is_sha256(self.proposal_sha256):
            raise ValueError("proposal_sha256 must be a lowercase 64-hex SHA-256")
        if self.stored_delta_frobenius_norm is not None:
            if not _is_plain_finite(self.stored_delta_frobenius_norm) or self.stored_delta_frobenius_norm < 0.0:
                raise ValueError("stored_delta_frobenius_norm must be finite and nonnegative")
            object.__setattr__(self, "stored_delta_frobenius_norm", float(self.stored_delta_frobenius_norm))
        if self.clean_perplexity is not None:
            if not _is_plain_finite(self.clean_perplexity) or self.clean_perplexity < 1.0:
                raise ValueError("clean_perplexity must be finite and >= 1.0")
            object.__setattr__(self, "clean_perplexity", float(self.clean_perplexity))


@dataclass(frozen=True)
class CandidateDecision:
    """Audited pass/fail decision for one development candidate arm."""

    candidate_id: str
    alpha: float
    proposal_sha256: str | None
    stored_delta_frobenius_norm: float | None
    eligible: bool
    rejection_reasons: tuple[str, ...]
    paired_samples: int
    problem_count: int
    baseline_accuracy: float | None
    candidate_accuracy: float | None
    net_accuracy_gain: float | None
    net_correct_samples: int | None
    rescued: int
    regressed: int
    correctness_regression_rate: float | None
    usable_regressions: int
    unusable_rescued_answers: int
    new_tail_degenerations: int
    clean_perplexity_ratio: float | None

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["rejection_reasons"] = list(self.rejection_reasons)
        return payload

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CandidateDecision":
        if type(data) is not dict:
            raise ValueError("CandidateDecision requires a JSON object")
        copied = dict(data)
        reasons = copied.get("rejection_reasons")
        if type(reasons) is not list or any(type(r) is not str for r in reasons):
            raise ValueError("CandidateDecision.rejection_reasons must be a list of strings")
        copied["rejection_reasons"] = tuple(reasons)
        return cls(**copied)


@dataclass(frozen=True)
class FrozenSelectionArtifact:
    """Immutable hash-pinned output of WP07 development selection."""

    schema_version: int
    record_type: Literal["wp07_development_selection"]
    development_run_sha256: str
    development_grid_sha256: str | None
    policy: DevelopmentSelectionPolicy
    baseline_candidate_id: str
    baseline_clean_perplexity: float | None
    outcome: Literal["selected", "no_patch", "insufficient_evidence"]
    selection_reason: str
    selected_candidate_id: str | None
    selected_proposal_sha256: str | None
    selected_alpha: float | None
    candidate_decisions: tuple[CandidateDecision, ...]
    repair_acceptance_validated: bool = False

    def __post_init__(self) -> None:
        if self.schema_version != 1 or self.record_type != "wp07_development_selection":
            raise ValueError("Invalid FrozenSelectionArtifact schema header")
        if not _is_sha256(self.development_run_sha256):
            raise ValueError("development_run_sha256 must be a valid SHA-256")
        if self.development_grid_sha256 is not None and not _is_sha256(self.development_grid_sha256):
            raise ValueError("development_grid_sha256 must be a valid SHA-256")
        if type(self.policy) is not DevelopmentSelectionPolicy:
            raise ValueError("FrozenSelectionArtifact requires a DevelopmentSelectionPolicy")
        if self.outcome not in ("selected", "no_patch", "insufficient_evidence"):
            raise ValueError("Invalid development selection outcome")
        if self.outcome == "selected":
            if self.selected_candidate_id is None or self.selected_alpha is None:
                raise ValueError("Selected outcome requires selected_candidate_id and selected_alpha")
        else:
            if self.selected_candidate_id is not None or self.selected_proposal_sha256 is not None or self.selected_alpha is not None:
                raise ValueError("Non-selected outcome cannot carry a selected candidate")
        if self.repair_acceptance_validated is not False:
            raise ValueError("Development selection never validates repair acceptance")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "record_type": self.record_type,
            "development_run_sha256": self.development_run_sha256,
            "development_grid_sha256": self.development_grid_sha256,
            "policy_sha256": self.policy.sha256,
            "policy": self.policy.to_dict(),
            "baseline_candidate_id": self.baseline_candidate_id,
            "baseline_clean_perplexity": self.baseline_clean_perplexity,
            "outcome": self.outcome,
            "selection_reason": self.selection_reason,
            "selected_candidate_id": self.selected_candidate_id,
            "selected_proposal_sha256": self.selected_proposal_sha256,
            "selected_alpha": self.selected_alpha,
            "candidate_decisions": [c.to_dict() for c in self.candidate_decisions],
            "repair_acceptance_validated": self.repair_acceptance_validated,
        }

    @property
    def sha256(self) -> str:
        return hashlib.sha256(_canonical_json(self.to_dict()).encode("ascii")).hexdigest()

    def to_json(self) -> str:
        payload = self.to_dict()
        payload["artifact_sha256"] = self.sha256
        return _canonical_json(payload)

    @classmethod
    def from_json(cls, raw: str, *, expected_sha256: str | None = None) -> "FrozenSelectionArtifact":
        data = json.loads(raw, object_pairs_hook=_unique_object, parse_constant=_reject_constant)
        if type(data) is not dict:
            raise ValueError("FrozenSelectionArtifact JSON must be an object")
        embedded_sha = data.pop("artifact_sha256", None)
        policy_sha = data.pop("policy_sha256", None)
        policy = DevelopmentSelectionPolicy.from_dict(data.get("policy"))
        if policy_sha is not None and policy_sha != policy.sha256:
            raise ValueError("FrozenSelectionArtifact policy_sha256 mismatch")
        decisions_raw = data.get("candidate_decisions")
        if type(decisions_raw) is not list:
            raise ValueError("FrozenSelectionArtifact candidate_decisions must be a list")
        artifact = cls(
            schema_version=data.get("schema_version"),
            record_type=data.get("record_type"),
            development_run_sha256=data.get("development_run_sha256"),
            development_grid_sha256=data.get("development_grid_sha256"),
            policy=policy,
            baseline_candidate_id=data.get("baseline_candidate_id"),
            baseline_clean_perplexity=data.get("baseline_clean_perplexity"),
            outcome=data.get("outcome"),
            selection_reason=data.get("selection_reason"),
            selected_candidate_id=data.get("selected_candidate_id"),
            selected_proposal_sha256=data.get("selected_proposal_sha256"),
            selected_alpha=data.get("selected_alpha"),
            candidate_decisions=tuple(CandidateDecision.from_dict(item) for item in decisions_raw),
            repair_acceptance_validated=data.get("repair_acceptance_validated", False),
        )
        if embedded_sha is not None and embedded_sha != artifact.sha256:
            raise ValueError("FrozenSelectionArtifact embedded artifact_sha256 mismatch")
        if expected_sha256 is not None:
            if not _is_sha256(expected_sha256) or artifact.sha256 != expected_sha256:
                raise ValueError("FrozenSelectionArtifact expected_sha256 mismatch")
        return artifact


def select_development_candidate(
    run_identity: EvaluationRunIdentity,
    baseline_records: Sequence[GenerationRecord],
    *,
    baseline_candidate_id: str,
    candidates: Sequence[tuple[CandidateSelectionSpec, Sequence[GenerationRecord]]],
    policy: DevelopmentSelectionPolicy | None = None,
    baseline_clean_perplexity: float | None = None,
    expected_prompt_contexts: dict[str, tuple[tuple[int, ...], bool]] | None = None,
    limits: BatchLimits | None = None,
    development_grid_sha256: str | None = None,
) -> FrozenSelectionArtifact:
    """Deterministically evaluate all development candidates against an explicit zero baseline and freeze the winner."""
    if type(run_identity) is not EvaluationRunIdentity:
        raise ValueError("Development selection requires a frozen EvaluationRunIdentity")
    if run_identity.profile.track != "validated_repair":
        raise ValueError("Development selection requires a validated_repair profile")
    if any(item.role != "development" for item in run_identity.dataset.items):
        raise ValueError("Development selection requires exclusively development-role items")
    if type(baseline_candidate_id) is not str or not baseline_candidate_id.strip():
        raise ValueError("baseline_candidate_id must be a nonempty string")
    if limits is not None and type(limits) is not BatchLimits:
        raise ValueError("limits must be a BatchLimits instance")
    if development_grid_sha256 is not None and not _is_sha256(development_grid_sha256):
        raise ValueError("development_grid_sha256 must be a lowercase SHA-256")

    active_policy = DevelopmentSelectionPolicy() if policy is None else policy
    if type(active_policy) is not DevelopmentSelectionPolicy:
        raise ValueError("policy must be a DevelopmentSelectionPolicy")
    if baseline_clean_perplexity is not None:
        if not _is_plain_finite(baseline_clean_perplexity) or baseline_clean_perplexity < 1.0:
            raise ValueError("baseline_clean_perplexity must be finite and >= 1.0")
        baseline_clean_perplexity = float(baseline_clean_perplexity)

    cand_list = list(candidates)
    if not cand_list:
        raise ValueError("Development selection requires at least one candidate arm")
    seen_ids: set[str] = set()
    seen_alphas: set[float] = set()
    for spec, _records in cand_list:
        if type(spec) is not CandidateSelectionSpec:
            raise ValueError("Each candidate entry requires a CandidateSelectionSpec")
        if spec.candidate_id == baseline_candidate_id:
            raise ValueError("Candidate ID cannot match baseline_candidate_id")
        if spec.candidate_id in seen_ids:
            raise ValueError(f"Duplicate candidate_id: {spec.candidate_id}")
        if spec.alpha in seen_alphas:
            raise ValueError(f"Duplicate candidate alpha: {spec.alpha}")
        seen_ids.add(spec.candidate_id)
        seen_alphas.add(spec.alpha)

    # Sort canonically by (alpha, candidate_id) so output is 100% grid-order invariant
    cand_list.sort(key=lambda entry: (entry[0].alpha, entry[0].candidate_id))

    contexts = run_identity.snapshot_prompt_contexts(expected_prompt_contexts, limits=limits)
    validated_baseline = run_identity.validate_generations(
        baseline_records,
        candidate_id=baseline_candidate_id,
        expected_prompt_contexts=contexts,
        limits=limits,
    )

    decisions: list[CandidateDecision] = []
    passing: list[CandidateDecision] = []
    for spec, cand_records in cand_list:
        validated_cand = run_identity.validate_generations(
            cand_records,
            candidate_id=spec.candidate_id,
            expected_prompt_contexts=contexts,
            limits=limits,
        )
        pairs = pair_generation_records(
            validated_baseline,
            validated_cand,
            expected_keys=run_identity.expected_keys,
        )
        summary = _summarize_paired_batch(pairs)
        reasons: list[str] = []

        if not summary["quality_complete"]:
            reasons.append("quality_incomplete")
        else:
            net_correct = summary["net_correct_samples"]
            net_gain = summary["net_accuracy_gain"]
            reg_rate = summary["correctness_regression_rate"]
            if net_correct <= 0:
                reasons.append("no_net_correctness_gain")
            elif active_policy.min_net_accuracy_gain > 0.0 and net_gain < active_policy.min_net_accuracy_gain:
                reasons.append("below_min_net_accuracy_gain")
            if reg_rate > active_policy.max_correctness_regression_rate:
                reasons.append("correctness_regression_rate_exceeded")

        if active_policy.require_usable_answers:
            if not summary["usability_complete"]:
                reasons.append("usability_incomplete")
            else:
                if summary["unusable_rescued_answers"] > 0:
                    reasons.append("unusable_rescued_answer")
                if summary["usable_regressions"] > active_policy.max_usability_regressions:
                    reasons.append("usability_regression_exceeded")

        if not summary["tail_health_complete"]:
            if not active_policy.allow_unavailable_tail_health:
                reasons.append("tail_health_unavailable")
        elif summary["new_tail_degenerations"] > active_policy.max_new_tail_degenerations:
            reasons.append("new_tail_degeneration_exceeded")

        ppl_ratio: float | None = None
        if baseline_clean_perplexity is not None and spec.clean_perplexity is not None:
            ppl_ratio = spec.clean_perplexity / baseline_clean_perplexity
            if not math.isfinite(ppl_ratio) or ppl_ratio > active_policy.max_clean_perplexity_ratio:
                reasons.append("clean_perplexity_ratio_exceeded")
        elif active_policy.require_clean_perplexity or spec.clean_perplexity is not None:
            reasons.append("clean_perplexity_missing")

        decision = CandidateDecision(
            candidate_id=spec.candidate_id,
            alpha=spec.alpha,
            proposal_sha256=spec.proposal_sha256,
            stored_delta_frobenius_norm=spec.stored_delta_frobenius_norm,
            eligible=not reasons,
            rejection_reasons=tuple(reasons),
            paired_samples=summary["paired_samples"],
            problem_count=summary["problem_count"],
            baseline_accuracy=summary["baseline_accuracy"],
            candidate_accuracy=summary["candidate_accuracy"],
            net_accuracy_gain=summary["net_accuracy_gain"],
            net_correct_samples=summary["net_correct_samples"],
            rescued=summary["rescued"],
            regressed=summary["regressed"],
            correctness_regression_rate=summary["correctness_regression_rate"],
            usable_regressions=summary["usable_regressions"],
            unusable_rescued_answers=summary["unusable_rescued_answers"],
            new_tail_degenerations=summary["new_tail_degenerations"],
            clean_perplexity_ratio=ppl_ratio,
        )
        decisions.append(decision)
        if decision.eligible:
            passing.append(decision)

    if not passing:
        all_incomplete = all("quality_incomplete" in d.rejection_reasons for d in decisions)
        outcome: Literal["selected", "no_patch", "insufficient_evidence"] = (
            "insufficient_evidence" if all_incomplete else "no_patch"
        )
        reason = (
            "all_development_candidates_missing_comparable_quality"
            if all_incomplete
            else "no_candidate_passed_development_gates"
        )
        return FrozenSelectionArtifact(
            schema_version=1,
            record_type="wp07_development_selection",
            development_run_sha256=run_identity.sha256,
            development_grid_sha256=development_grid_sha256,
            policy=active_policy,
            baseline_candidate_id=baseline_candidate_id,
            baseline_clean_perplexity=baseline_clean_perplexity,
            outcome=outcome,
            selection_reason=reason,
            selected_candidate_id=None,
            selected_proposal_sha256=None,
            selected_alpha=None,
            candidate_decisions=tuple(decisions),
        )

    # Select highest net accuracy gain; break ties by smallest effective stored perturbation, then smallest alpha
    winner = min(
        passing,
        key=lambda d: (
            -(d.net_accuracy_gain if d.net_accuracy_gain is not None else -math.inf),
            d.stored_delta_frobenius_norm if d.stored_delta_frobenius_norm is not None else math.inf,
            d.alpha,
            d.candidate_id,
        ),
    )
    return FrozenSelectionArtifact(
        schema_version=1,
        record_type="wp07_development_selection",
        development_run_sha256=run_identity.sha256,
        development_grid_sha256=development_grid_sha256,
        policy=active_policy,
        baseline_candidate_id=baseline_candidate_id,
        baseline_clean_perplexity=baseline_clean_perplexity,
        outcome="selected",
        selection_reason="highest_net_accuracy_gain_smallest_perturbation_tiebreak",
        selected_candidate_id=winner.candidate_id,
        selected_proposal_sha256=winner.proposal_sha256,
        selected_alpha=winner.alpha,
        candidate_decisions=tuple(decisions),
    )


@dataclass(frozen=True)
class ConfirmationPolicy:
    """Immutable predeclared WP07 calibrated confirmation and clean-preservation policy."""

    min_problems: int = 32
    confidence_level: float = 0.95
    min_ci_lower_bound: float = 0.0
    permutation_replicates: int = 4096
    permutation_seed: int = 0
    max_permutation_p_value: float = 0.025
    require_usable_answers: bool = True
    max_confirmation_usability_regressions: int = 0
    max_confirmation_new_tail_degenerations: int = 0
    allow_unavailable_tail_health: bool = False
    require_clean_preservation: bool = True
    max_clean_correctness_regressions: int = 0
    min_clean_net_accuracy_gain: float | None = None
    max_clean_tail_degenerations: int = 0
    max_clean_usability_regressions: int = 0
    max_clean_net_usability_drop: int | None = None
    require_clean_perplexity: bool = False
    max_clean_perplexity_ratio: float = 1.25
    near_duplicate_threshold: float = 0.9
    schema_version: int = 1

    def __post_init__(self) -> None:
        if type(self.min_problems) is not int or self.min_problems < _MIN_CONFIRMATION_PROBLEMS_FLOOR:
            raise ValueError(f"min_problems must be an integer >= {_MIN_CONFIRMATION_PROBLEMS_FLOOR}")
        if not _is_plain_finite(self.confidence_level) or not 0.5 < self.confidence_level <= 0.9999:
            raise ValueError("confidence_level must be finite and in (0.5, 0.9999]")
        if not _is_plain_finite(self.min_ci_lower_bound) or not 0.0 <= self.min_ci_lower_bound < 1.0:
            raise ValueError("min_ci_lower_bound must be finite and in [0, 1)")
        if type(self.permutation_replicates) is not int or not 512 <= self.permutation_replicates <= 100000:
            raise ValueError("permutation_replicates must be an integer in [512, 100000]")
        if type(self.permutation_seed) is not int or not 0 <= self.permutation_seed < 2 ** 32:
            raise ValueError("permutation_seed must be a bounded plain integer")
        if not _is_plain_finite(self.max_permutation_p_value) or not 0.0 < self.max_permutation_p_value <= 0.5:
            raise ValueError("max_permutation_p_value must be finite and in (0, 0.5]")
        for name in (
            "require_usable_answers",
            "allow_unavailable_tail_health",
            "require_clean_preservation",
            "require_clean_perplexity",
        ):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be a boolean")
        for name in (
            "max_confirmation_usability_regressions",
            "max_confirmation_new_tail_degenerations",
            "max_clean_correctness_regressions",
            "max_clean_tail_degenerations",
            "max_clean_usability_regressions",
        ):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if self.max_clean_net_usability_drop is not None:
            if type(self.max_clean_net_usability_drop) is not int or self.max_clean_net_usability_drop < 0:
                raise ValueError("max_clean_net_usability_drop must be a nonnegative integer")
        if self.min_clean_net_accuracy_gain is not None:
            if not _is_plain_finite(self.min_clean_net_accuracy_gain) or not -1.0 <= float(self.min_clean_net_accuracy_gain) <= 1.0:
                raise ValueError("min_clean_net_accuracy_gain must be finite and in [-1.0, 1.0]")
        if not _is_plain_finite(self.max_clean_perplexity_ratio) or self.max_clean_perplexity_ratio < 1.0:
            raise ValueError("max_clean_perplexity_ratio must be finite and >= 1.0")
        if not _is_plain_finite(self.near_duplicate_threshold) or not 0.0 < self.near_duplicate_threshold <= 1.0:
            raise ValueError("near_duplicate_threshold must be finite and in (0, 1]")
        if type(self.schema_version) is not int or self.schema_version != 1:
            raise ValueError("schema_version must be 1")

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "schema_version": self.schema_version,
            "min_problems": self.min_problems,
            "confidence_level": float(self.confidence_level),
            "min_ci_lower_bound": float(self.min_ci_lower_bound),
            "permutation_replicates": self.permutation_replicates,
            "permutation_seed": self.permutation_seed,
            "max_permutation_p_value": float(self.max_permutation_p_value),
            "require_usable_answers": self.require_usable_answers,
            "max_confirmation_usability_regressions": self.max_confirmation_usability_regressions,
            "max_confirmation_new_tail_degenerations": self.max_confirmation_new_tail_degenerations,
            "allow_unavailable_tail_health": self.allow_unavailable_tail_health,
            "require_clean_preservation": self.require_clean_preservation,
            "max_clean_correctness_regressions": self.max_clean_correctness_regressions,
            "max_clean_tail_degenerations": self.max_clean_tail_degenerations,
            "max_clean_usability_regressions": self.max_clean_usability_regressions,
            "require_clean_perplexity": self.require_clean_perplexity,
            "max_clean_perplexity_ratio": float(self.max_clean_perplexity_ratio),
            "near_duplicate_threshold": float(self.near_duplicate_threshold),
        }
        if self.max_clean_net_usability_drop is not None:
            payload["max_clean_net_usability_drop"] = self.max_clean_net_usability_drop
        if self.min_clean_net_accuracy_gain is not None:
            payload["min_clean_net_accuracy_gain"] = float(self.min_clean_net_accuracy_gain)
        return payload

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ConfirmationPolicy":
        if type(data) is not dict:
            raise ValueError("ConfirmationPolicy requires a JSON object")
        return cls(**data)

    @property
    def sha256(self) -> str:
        return hashlib.sha256(_canonical_json(self.to_dict()).encode("ascii")).hexdigest()


@dataclass(frozen=True)
class ConfirmationReport:
    """Immutable hash-pinned WP07 confirmation and clean-preservation report."""

    schema_version: int
    record_type: Literal["wp07_confirmation_report"]
    selection_artifact_sha256: str
    development_run_sha256: str
    confirmation_run_sha256: str
    clean_run_sha256: str | None
    policy: ConfirmationPolicy
    selected_candidate_id: str
    selected_proposal_sha256: str | None
    selected_alpha: float
    outcome: Literal["confirmed", "no_patch", "insufficient_evidence", "validation_failed"]
    failure_reasons: tuple[str, ...]
    overlap_disjoint: bool
    confirmation_summary: dict[str, Any] | None
    stats: ProblemClusteredStats | None
    clean_preservation_summary: dict[str, Any] | None
    clean_perplexity_ratio: float | None
    eligible_for_validated_export: bool
    export_status: str = "validated_export_disabled_pending_empirical_gate"

    def to_dict(self) -> dict[str, Any]:
        conf_summary = None
        if self.confirmation_summary is not None:
            conf_summary = dict(self.confirmation_summary)
            conf_summary["by_item"] = list(conf_summary["by_item"])
        clean_summary = None
        if self.clean_preservation_summary is not None:
            clean_summary = dict(self.clean_preservation_summary)
            clean_summary["by_item"] = list(clean_summary["by_item"])
        return {
            "schema_version": self.schema_version,
            "record_type": self.record_type,
            "selection_artifact_sha256": self.selection_artifact_sha256,
            "development_run_sha256": self.development_run_sha256,
            "confirmation_run_sha256": self.confirmation_run_sha256,
            "clean_run_sha256": self.clean_run_sha256,
            "policy_sha256": self.policy.sha256,
            "policy": self.policy.to_dict(),
            "selected_candidate_id": self.selected_candidate_id,
            "selected_proposal_sha256": self.selected_proposal_sha256,
            "selected_alpha": self.selected_alpha,
            "outcome": self.outcome,
            "failure_reasons": list(self.failure_reasons),
            "overlap_disjoint": self.overlap_disjoint,
            "confirmation_summary": conf_summary,
            "stats": None if self.stats is None else self.stats.to_dict(),
            "clean_preservation_summary": clean_summary,
            "clean_perplexity_ratio": self.clean_perplexity_ratio,
            "eligible_for_validated_export": self.eligible_for_validated_export,
            "export_status": self.export_status,
        }

    @property
    def sha256(self) -> str:
        return hashlib.sha256(_canonical_json(self.to_dict()).encode("ascii")).hexdigest()

    def to_json(self) -> str:
        payload = self.to_dict()
        payload["report_sha256"] = self.sha256
        return _canonical_json(payload)


def _check_profile_compatibility(dev_run: EvaluationRunIdentity, conf_run: EvaluationRunIdentity) -> None:
    dp = dev_run.profile
    cp = conf_run.profile
    comparable_fields = (
        ("track", dp.track, cp.track),
        ("model_repo", dp.model_repo, cp.model_repo),
        ("model_revision", dp.model_revision, cp.model_revision),
        ("tokenizer_repo", dp.tokenizer_repo, cp.tokenizer_repo),
        ("tokenizer_revision", dp.tokenizer_revision, cp.tokenizer_revision),
        ("chat_template_sha256", dp.chat_template_sha256, cp.chat_template_sha256),
        ("thinking", dp.thinking, cp.thinking),
        ("add_generation_prompt", dp.add_generation_prompt, cp.add_generation_prompt),
        ("dtype", dp.dtype, cp.dtype),
        ("backend", dp.backend, cp.backend),
        ("backend_version", dp.backend_version, cp.backend_version),
        ("grader", dp.grader, cp.grader),
        ("grader_version", dp.grader_version, cp.grader_version),
        ("temperature", dp.temperature, cp.temperature),
        ("top_p", dp.top_p, cp.top_p),
        ("top_k", dp.top_k, cp.top_k),
        ("presence_penalty", dp.presence_penalty, cp.presence_penalty),
        ("max_new_tokens", dp.max_new_tokens, cp.max_new_tokens),
        ("eos_token_ids", dp.eos_token_ids, cp.eos_token_ids),
        ("stop_sequences", dp.stop_sequences, cp.stop_sequences),
        ("prompt_template", dp.prompt_template, cp.prompt_template),
        ("extraction_version", dp.extraction_version, cp.extraction_version),
    )
    mismatches = [name for name, left, right in comparable_fields if left != right]
    if mismatches:
        raise ValueError(
            "Confirmation profile must match frozen development profile (" + ", ".join(mismatches) + ")"
        )


def evaluate_confirmation_gate(
    selection: FrozenSelectionArtifact,
    *,
    development_run: EvaluationRunIdentity,
    confirmation_run: EvaluationRunIdentity,
    confirmation_baseline_records: Sequence[GenerationRecord],
    confirmation_candidate_records: Sequence[GenerationRecord],
    policy: ConfirmationPolicy | None = None,
    clean_run: EvaluationRunIdentity | None = None,
    clean_baseline_records: Sequence[GenerationRecord] | None = None,
    clean_candidate_records: Sequence[GenerationRecord] | None = None,
    baseline_clean_perplexity: float | None = None,
    candidate_clean_perplexity: float | None = None,
    confirmation_prompt_contexts: dict[str, tuple[tuple[int, ...], bool]] | None = None,
    clean_prompt_contexts: dict[str, tuple[tuple[int, ...], bool]] | None = None,
    limits: BatchLimits | None = None,
    clean_limits: BatchLimits | None = None,
    confirmation_baseline_candidate_id: str | None = None,
    confirmation_candidate_id: str | None = None,
) -> ConfirmationReport:
    """Audit split disjointness, problem-clustered paired statistics, and clean preservation on untouched confirmation."""
    if type(selection) is not FrozenSelectionArtifact:
        raise ValueError("Confirmation requires a FrozenSelectionArtifact")
    if selection.outcome != "selected" or selection.selected_candidate_id is None or selection.selected_alpha is None:
        raise ValueError("Confirmation requires a selected development artifact")
    if type(development_run) is not EvaluationRunIdentity or type(confirmation_run) is not EvaluationRunIdentity:
        raise ValueError("Confirmation requires frozen development and confirmation runs")
    if development_run.sha256 != selection.development_run_sha256:
        raise ValueError("development_run SHA-256 does not match the frozen selection artifact")
    if any(item.role != "development" for item in development_run.dataset.items):
        raise ValueError("development_run must contain only development-role items")
    if confirmation_run.profile.track != "validated_repair":
        raise ValueError("Confirmation requires a validated_repair profile")
    if any(item.role != "confirmation" for item in confirmation_run.dataset.items):
        raise ValueError("confirmation_run must contain only confirmation-role items")
    _check_profile_compatibility(development_run, confirmation_run)

    active_policy = ConfirmationPolicy() if policy is None else policy
    if type(active_policy) is not ConfirmationPolicy:
        raise ValueError("policy must be a ConfirmationPolicy")
    if limits is not None and type(limits) is not BatchLimits:
        raise ValueError("limits must be a BatchLimits instance")
    if clean_limits is not None and type(clean_limits) is not BatchLimits:
        raise ValueError("clean_limits must be a BatchLimits instance")

    if baseline_clean_perplexity is not None:
        if not _is_plain_finite(baseline_clean_perplexity) or baseline_clean_perplexity < 1.0:
            raise ValueError("baseline_clean_perplexity must be finite and >= 1.0")
        baseline_clean_perplexity = float(baseline_clean_perplexity)
    if candidate_clean_perplexity is not None:
        if not _is_plain_finite(candidate_clean_perplexity) or candidate_clean_perplexity < 1.0:
            raise ValueError("candidate_clean_perplexity must be finite and >= 1.0")
        candidate_clean_perplexity = float(candidate_clean_perplexity)

    if clean_run is not None:
        if type(clean_run) is not EvaluationRunIdentity or clean_run.profile.track != "validated_repair":
            raise ValueError("clean_run must be a validated_repair EvaluationRunIdentity")
        if any(item.role != "clean_reference" for item in clean_run.dataset.items):
            raise ValueError("clean_run must contain only clean_reference-role items")
        if clean_baseline_records is None or clean_candidate_records is None:
            raise ValueError("clean_run requires both clean_baseline_records and clean_candidate_records")
    elif clean_baseline_records is not None or clean_candidate_records is not None:
        raise ValueError("clean_baseline_records/clean_candidate_records require clean_run")

    base_cid = selection.baseline_candidate_id if confirmation_baseline_candidate_id is None else confirmation_baseline_candidate_id
    cand_cid = selection.selected_candidate_id if confirmation_candidate_id is None else confirmation_candidate_id
    if base_cid == cand_cid:
        raise ValueError("Confirmation baseline and candidate IDs must be distinct")

    def _build_report(
        *,
        outcome: Literal["confirmed", "no_patch", "insufficient_evidence", "validation_failed"],
        reasons: Sequence[str],
        overlap_disjoint: bool,
        conf_summary: dict[str, Any] | None = None,
        stats: ProblemClusteredStats | None = None,
        clean_summary: dict[str, Any] | None = None,
        ppl_ratio: float | None = None,
    ) -> ConfirmationReport:
        return ConfirmationReport(
            schema_version=1,
            record_type="wp07_confirmation_report",
            selection_artifact_sha256=selection.sha256,
            development_run_sha256=development_run.sha256,
            confirmation_run_sha256=confirmation_run.sha256,
            clean_run_sha256=None if clean_run is None else clean_run.sha256,
            policy=active_policy,
            selected_candidate_id=selection.selected_candidate_id,
            selected_proposal_sha256=selection.selected_proposal_sha256,
            selected_alpha=selection.selected_alpha,
            outcome=outcome,
            failure_reasons=tuple(reasons),
            overlap_disjoint=overlap_disjoint,
            confirmation_summary=conf_summary,
            stats=stats,
            clean_preservation_summary=clean_summary,
            clean_perplexity_ratio=ppl_ratio,
            eligible_for_validated_export=(outcome == "confirmed"),
        )

    # 1. Strict disjointness audit between development and confirmation items
    dev_ids = {item.item_id for item in development_run.dataset.items}
    conf_ids = {item.item_id for item in confirmation_run.dataset.items}
    if dev_ids & conf_ids:
        return _build_report(
            outcome="validation_failed",
            reasons=("development_confirmation_item_id_overlap",),
            overlap_disjoint=False,
        )
    dev_contents = {(item.prompt, item.messages) for item in development_run.dataset.items}
    conf_contents = {(item.prompt, item.messages) for item in confirmation_run.dataset.items}
    if dev_contents & conf_contents:
        return _build_report(
            outcome="validation_failed",
            reasons=("development_confirmation_prompt_overlap",),
            overlap_disjoint=False,
        )
    if clean_run is not None:
        clean_ids = {item.item_id for item in clean_run.dataset.items}
        if clean_ids & (dev_ids | conf_ids):
            return _build_report(
                outcome="validation_failed",
                reasons=("clean_preservation_item_id_overlap",),
                overlap_disjoint=False,
            )
        clean_contents = {(item.prompt, item.messages) for item in clean_run.dataset.items}
        if clean_contents & (dev_contents | conf_contents):
            return _build_report(
                outcome="validation_failed",
                reasons=("clean_preservation_prompt_overlap",),
                overlap_disjoint=False,
            )
    combined_items = development_run.dataset.items + confirmation_run.dataset.items
    if clean_run is not None:
        combined_items = combined_items + clean_run.dataset.items
    combined_manifest = DatasetManifest(combined_items)
    n_combined = len(combined_manifest.items)
    max_cmp = max(100000, n_combined * (n_combined - 1) // 2)
    overlap_audit = audit_dataset_overlaps(
        combined_manifest,
        near_duplicate_threshold=active_policy.near_duplicate_threshold,
        max_comparisons=max_cmp,
    )
    if overlap_audit.review_required:
        overlap_reasons: list[str] = []
        if any({f.left_role, f.right_role} == {"development", "confirmation"} for f in overlap_audit.findings):
            overlap_reasons.append("development_confirmation_prompt_overlap")
        if any("clean_reference" in (f.left_role, f.right_role) for f in overlap_audit.findings):
            overlap_reasons.append("clean_preservation_prompt_overlap")
        if not overlap_reasons:
            overlap_reasons.append("development_confirmation_prompt_overlap")
        return _build_report(
            outcome="validation_failed",
            reasons=tuple(overlap_reasons),
            overlap_disjoint=False,
        )

    # 2. Validate and pair confirmation baseline and candidate batches
    conf_contexts = confirmation_run.snapshot_prompt_contexts(confirmation_prompt_contexts, limits=limits)
    val_base = confirmation_run.validate_generations(
        confirmation_baseline_records,
        candidate_id=base_cid,
        expected_prompt_contexts=conf_contexts,
        limits=limits,
    )
    val_cand = confirmation_run.validate_generations(
        confirmation_candidate_records,
        candidate_id=cand_cid,
        expected_prompt_contexts=conf_contexts,
        limits=limits,
    )
    conf_pairs = pair_generation_records(
        val_base, val_cand, expected_keys=confirmation_run.expected_keys
    )
    conf_summary = _summarize_paired_batch(conf_pairs)

    validation_failures: list[str] = []
    insufficient_reasons: list[str] = []
    gate_failures: list[str] = []

    if not conf_summary["quality_complete"]:
        validation_failures.append("confirmation_quality_incomplete")
    if active_policy.require_usable_answers:
        if not conf_summary["usability_complete"]:
            validation_failures.append("confirmation_usability_incomplete")
        else:
            if conf_summary["unusable_rescued_answers"] > 0:
                gate_failures.append("confirmation_unusable_rescued_answer")
            if conf_summary["usable_regressions"] > active_policy.max_confirmation_usability_regressions:
                gate_failures.append("confirmation_usability_regression_exceeded")
            if (
                conf_summary["usable_regressions"] > 0
                and conf_summary["usable_rescues"] <= conf_summary["usable_regressions"]
            ):
                gate_failures.append("confirmation_net_usability_not_improved")
    if not conf_summary["tail_health_complete"]:
        if not active_policy.allow_unavailable_tail_health:
            validation_failures.append("confirmation_tail_health_unavailable")
    elif conf_summary["new_tail_degenerations"] > active_policy.max_confirmation_new_tail_degenerations:
        gate_failures.append("confirmation_new_tail_degeneration_exceeded")

    # 3. Calibrated problem-clustered statistics with explicit min_problems guard
    stats: ProblemClusteredStats | None = None
    if conf_summary["problem_count"] < active_policy.min_problems:
        insufficient_reasons.append("below_min_confirmation_problems")
    elif conf_summary["quality_complete"]:
        problem_deltas = [row["accuracy_delta"] for row in conf_summary["by_item"]]
        stats = compute_problem_clustered_stats(
            problem_deltas,
            confidence_level=active_policy.confidence_level,
            permutation_replicates=active_policy.permutation_replicates,
            permutation_seed=active_policy.permutation_seed,
        )
        if not (stats.ci_lower > active_policy.min_ci_lower_bound):
            gate_failures.append("confirmation_ci_lower_not_positive")
        if stats.permutation_p_value > active_policy.max_permutation_p_value:
            gate_failures.append("confirmation_permutation_p_exceeded")

    # 4. Clean-preservation suite gate
    clean_summary: dict[str, Any] | None = None
    if clean_run is None:
        if active_policy.require_clean_preservation:
            validation_failures.append("clean_preservation_suite_missing")
    else:
        effective_clean_limits = clean_limits if clean_limits is not None else BatchLimits.for_run(clean_run)
        clean_contexts = clean_run.snapshot_prompt_contexts(clean_prompt_contexts, limits=effective_clean_limits)
        val_clean_base = clean_run.validate_generations(
            clean_baseline_records,
            candidate_id=base_cid,
            expected_prompt_contexts=clean_contexts,
            limits=effective_clean_limits,
        )
        val_clean_cand = clean_run.validate_generations(
            clean_candidate_records,
            candidate_id=cand_cid,
            expected_prompt_contexts=clean_contexts,
            limits=effective_clean_limits,
        )
        clean_pairs = pair_generation_records(
            val_clean_base, val_clean_cand, expected_keys=clean_run.expected_keys
        )
        clean_summary = _summarize_paired_batch(clean_pairs)
        if not clean_summary["quality_complete"]:
            validation_failures.append("clean_preservation_quality_incomplete")
        else:
            if clean_summary["regressed"] > active_policy.max_clean_correctness_regressions:
                gate_failures.append("clean_preservation_correctness_regression")
            if (
                active_policy.min_clean_net_accuracy_gain is not None
                and clean_summary["net_accuracy_gain"] < active_policy.min_clean_net_accuracy_gain
            ):
                gate_failures.append("clean_preservation_net_accuracy_regression")
        if active_policy.require_usable_answers:
            if not clean_summary["usability_complete"]:
                validation_failures.append("clean_preservation_usability_incomplete")
            else:
                if clean_summary["usable_regressions"] > active_policy.max_clean_usability_regressions:
                    gate_failures.append("clean_preservation_usability_regression")
                if (
                    active_policy.max_clean_net_usability_drop is not None
                    and (clean_summary["usable_regressions"] - clean_summary["usable_rescues"])
                    > active_policy.max_clean_net_usability_drop
                ):
                    gate_failures.append("clean_preservation_net_usability_regression")
        if not clean_summary["tail_health_complete"]:
            if not active_policy.allow_unavailable_tail_health:
                validation_failures.append("clean_preservation_tail_health_unavailable")
        elif clean_summary["new_tail_degenerations"] > active_policy.max_clean_tail_degenerations:
            gate_failures.append("clean_preservation_new_tail_degeneration")

    # 5. Clean-corpus perplexity gate
    ppl_ratio: float | None = None
    if baseline_clean_perplexity is not None and candidate_clean_perplexity is not None:
        ppl_ratio = candidate_clean_perplexity / baseline_clean_perplexity
        if not math.isfinite(ppl_ratio) or ppl_ratio > active_policy.max_clean_perplexity_ratio:
            gate_failures.append("clean_perplexity_ratio_exceeded")
    elif active_policy.require_clean_perplexity or (
        (baseline_clean_perplexity is None) != (candidate_clean_perplexity is None)
    ):
        validation_failures.append("clean_perplexity_missing")

    # 6. Terminal outcome classification
    all_reasons = tuple(validation_failures + insufficient_reasons + gate_failures)
    if validation_failures:
        outcome: Literal["confirmed", "no_patch", "insufficient_evidence", "validation_failed"] = "validation_failed"
    elif insufficient_reasons:
        outcome = "insufficient_evidence"
    elif gate_failures:
        outcome = "no_patch"
    else:
        outcome = "confirmed"

    return _build_report(
        outcome=outcome,
        reasons=all_reasons,
        overlap_disjoint=True,
        conf_summary=conf_summary,
        stats=stats,
        clean_summary=clean_summary,
        ppl_ratio=ppl_ratio,
    )
