"""Hospital and patient role assignment without overlap between roles."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np


def allocate_counts(n: int, fractions: Sequence[float]) -> list[int]:
    """Allocate ``n`` units by largest remainder so counts sum exactly to ``n``."""
    if n < 0:
        raise ValueError("n must be non-negative")
    if not fractions or any(f < 0.0 for f in fractions):
        raise ValueError("fractions must be non-negative")
    total = float(sum(fractions))
    if not math.isclose(total, 1.0, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError("fractions must sum to 1")
    raw = [n * float(f) for f in fractions]
    counts = [int(math.floor(value)) for value in raw]
    remainder = n - sum(counts)
    order = sorted(range(len(fractions)), key=lambda i: (-(raw[i] - counts[i]), i))
    for index in order[:remainder]:
        counts[index] += 1
    return counts


@dataclass(frozen=True)
class RoleAssignment:
    """One disjoint assignment of hospitals to roles."""

    roles: dict[str, str]
    seed: int

    def hospitals_in(self, role: str) -> tuple[str, ...]:
        return tuple(sorted(h for h, assigned in self.roles.items() if assigned == role))

    def role_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for role in self.roles.values():
            counts[role] = counts.get(role, 0) + 1
        return counts


@dataclass(frozen=True)
class SplitPlan:
    """Development split plus repeated confirmatory B/C/D re-splits."""

    base: RoleAssignment
    resplits: tuple[RoleAssignment, ...]


def assign_development_split(
    hospital_ids: Sequence[str],
    eligible_hospitals: Sequence[str],
    seed: int,
    development_fraction: float = 0.30,
    confirmatory_fraction: float = 0.70,
) -> RoleAssignment:
    """Split eligible hospitals into development and confirmatory; rest are train-only."""
    ids = list(hospital_ids)
    if len(set(ids)) != len(ids):
        raise ValueError("hospital_ids must be unique")
    eligible = list(eligible_hospitals)
    if len(set(eligible)) != len(eligible):
        raise ValueError("eligible_hospitals must be unique")
    if not set(eligible).issubset(set(ids)):
        raise ValueError("eligible_hospitals must be a subset of hospital_ids")
    fractions = [development_fraction, confirmatory_fraction]
    if not math.isclose(sum(fractions), 1.0, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError("development_fraction + confirmatory_fraction must equal 1")
    rng = np.random.default_rng(seed)
    shuffled = [eligible[i] for i in rng.permutation(len(eligible))]
    n_dev, _n_conf = allocate_counts(len(shuffled), fractions)
    development = set(shuffled[:n_dev])
    eligible_set = set(eligible)
    roles: dict[str, str] = {}
    for hospital_id in ids:
        if hospital_id not in eligible_set:
            roles[hospital_id] = "train"
        elif hospital_id in development:
            roles[hospital_id] = "development"
        else:
            roles[hospital_id] = "confirmatory"
    return RoleAssignment(roles=roles, seed=int(seed))


def resplit_confirmatory(
    hospital_ids: Sequence[str],
    confirmatory_hospitals: Sequence[str],
    seed: int,
    n_resplits: int = 200,
    b_fraction: float = 0.35,
    c_fraction: float = 0.40,
    d_fraction: float = 0.25,
) -> tuple[RoleAssignment, ...]:
    """Re-split confirmatory hospitals into disjoint B/C/D; all others are train."""
    ids = list(hospital_ids)
    confirmatory = list(confirmatory_hospitals)
    if len(set(ids)) != len(ids):
        raise ValueError("hospital_ids must be unique")
    if len(set(confirmatory)) != len(confirmatory):
        raise ValueError("confirmatory_hospitals must be unique")
    if not set(confirmatory).issubset(set(ids)):
        raise ValueError("confirmatory_hospitals must be a subset of hospital_ids")
    fractions = [b_fraction, c_fraction, d_fraction]
    if not math.isclose(sum(fractions), 1.0, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError("b_fraction + c_fraction + d_fraction must equal 1")
    if n_resplits < 1:
        raise ValueError("n_resplits must be positive")
    non_confirmatory = [h for h in ids if h not in set(confirmatory)]
    assignments: list[RoleAssignment] = []
    for split_index in range(n_resplits):
        rng = np.random.default_rng([int(seed), split_index])
        shuffled = [confirmatory[i] for i in rng.permutation(len(confirmatory))]
        n_b, n_c, n_d = allocate_counts(len(shuffled), fractions)
        b_set = set(shuffled[:n_b])
        c_set = set(shuffled[n_b : n_b + n_c])
        d_set = set(shuffled[n_b + n_c : n_b + n_c + n_d])
        roles: dict[str, str] = {h: "train" for h in non_confirmatory}
        for hospital_id in shuffled:
            if hospital_id in b_set:
                roles[hospital_id] = "B"
            elif hospital_id in c_set:
                roles[hospital_id] = "C"
            elif hospital_id in d_set:
                roles[hospital_id] = "D"
        assignments.append(RoleAssignment(roles=roles, seed=int(seed) + split_index + 1))
    return tuple(assignments)


def build_split_plan(
    hospital_ids: Sequence[str],
    eligible_hospitals: Sequence[str],
    seed: int,
    development_fraction: float = 0.30,
    confirmatory_fraction: float = 0.70,
    n_resplits: int = 200,
    b_fraction: float = 0.35,
    c_fraction: float = 0.40,
    d_fraction: float = 0.25,
) -> SplitPlan:
    """Build the development split and repeated B/C/D confirmatory re-splits."""
    base = assign_development_split(
        hospital_ids=hospital_ids,
        eligible_hospitals=eligible_hospitals,
        seed=seed,
        development_fraction=development_fraction,
        confirmatory_fraction=confirmatory_fraction,
    )
    resplits = resplit_confirmatory(
        hospital_ids=hospital_ids,
        confirmatory_hospitals=base.hospitals_in("confirmatory"),
        seed=seed,
        n_resplits=n_resplits,
        b_fraction=b_fraction,
        c_fraction=c_fraction,
        d_fraction=d_fraction,
    )
    return SplitPlan(base=base, resplits=resplits)


def map_patient_roles(
    patient_to_hospital: Mapping[str, str], hospital_roles: Mapping[str, str]
) -> dict[str, str]:
    """Assign each patient the role of their unique hospital."""
    patient_roles: dict[str, str] = {}
    for patient_id, hospital_id in patient_to_hospital.items():
        if hospital_id not in hospital_roles:
            raise KeyError(
                f"Patient {patient_id!r} maps to hospital without a role: {hospital_id!r}"
            )
        patient_roles[patient_id] = hospital_roles[hospital_id]
    return patient_roles


def validate_role_partition(
    hospital_ids: Sequence[str], hospital_roles: Mapping[str, str]
) -> None:
    """Assert that every hospital appears in exactly one role and no extra ids exist."""
    ids = set(hospital_ids)
    assigned = set(hospital_roles)
    if ids != assigned:
        missing = sorted(ids - assigned)
        extra = sorted(assigned - ids)
        raise AssertionError(f"Role partition mismatch; missing={missing}, extra={extra}")
