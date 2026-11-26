"""Sparse branch-safe finite differences and bounded constrained correction.

The public API is intentionally sparse-object based.  ``SparseJacobian`` stores
only verified row/column evidence; it can materialize a dense array for the
small numerical QP, but callers should publish/use its sparse rows.

The module has no SciPy dependency.  NumPy is used for linear algebra.
"""

from __future__ import annotations

import json
import math
import inspect
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

SCHEMA_VERSION = "cloud-assimilator-report/v1"

# Evidence / pair statuses.
VERIFIED = "verified"
PROVISIONAL = "provisional"
BRANCH_CROSSED = "branch_crossed"
CROSSTALK = "crosstalk"
INCONSISTENT = "inconsistent"
NONFINITE = "nonfinite"
INFEASIBLE_PERTURBATION = "infeasible_perturbation"
BUDGET_EXHAUSTED = "budget_exhausted"
CALLBACK_ERROR = "callback_error"
UNAVAILABLE = "unavailable"
NOT_ATTEMPTED = "not_attempted"

USABLE_STATUSES = {VERIFIED}
FAILURE_STATUSES = {
    BRANCH_CROSSED,
    CROSSTALK,
    INCONSISTENT,
    NONFINITE,
    INFEASIBLE_PERTURBATION,
    BUDGET_EXHAUSTED,
    CALLBACK_ERROR,
    UNAVAILABLE,
    NOT_ATTEMPTED,
}

DEFAULT_FD_RTOL = 1e-6
DEFAULT_FD_ATOL = 1e-8
RANK_SINGULAR_TOL = 1e-8


class AssimilatorError(RuntimeError):
    """Base error for callers that prefer exceptions over result records."""


class EvaluationBudgetExceeded(AssimilatorError):
    pass


class UnsafeCorrection(AssimilatorError):
    pass


def _finite_number(value: Any) -> float:
    out = float(value)
    if not math.isfinite(out):
        raise ValueError("value is not finite")
    return out


def _as_name_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    return [str(v) for v in value]


def load_exchange(source: str | Path | Mapping[str, Any]) -> dict[str, Any]:
    """Load exchange JSON from a path or pass through an existing mapping."""
    if isinstance(source, Mapping):
        return dict(source)
    path = Path(source)
    return json.loads(path.read_text(encoding="utf-8"))


def normalize_variables(data: Mapping[str, Any]) -> list[dict[str, Any]]:
    variables: list[dict[str, Any]] = []
    for item in data.get("variables", []):
        if isinstance(item, Mapping):
            name = str(item.get("name") or item.get("id"))
            initial = item.get("initial", item.get("value", item.get("x", 0.0)))
            lower = item.get("lower", item.get("min", item.get("lo", -np.inf)))
            upper = item.get("upper", item.get("max", item.get("hi", np.inf)))
        else:
            # Exchange contract: [name, initial, lower, upper].
            name, initial, lower, upper = item
        variables.append(
            {
                "name": str(name),
                "initial": float(initial),
                "lower": float(lower),
                "upper": float(upper),
            }
        )
    return variables


def normalize_rows(data: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for item in data.get("rows", []):
        row = dict(item)
        row["id"] = str(row.get("id") or row.get("row_id") or row.get("name"))
        row.setdefault("linear", {})
        row.setdefault("threshold", {})
        row.setdefault("gain", 0.0)
        rows.append(row)
    return rows


def row_support(row: Mapping[str, Any]) -> tuple[str, ...]:
    """Dependency upper bound for a row.

    Explicit ``support``/``dependencies`` may encode a spatial upper bound.
    Otherwise the exchange contract says the support is the union of the
    ``linear`` and ``threshold`` weight tables.
    """
    explicit = None
    for key in (
        "support",
        "dependencies",
        "supported_variables",
        "dependency_upper_bound",
        "upper_bound",
        "spatial_dependencies",
        "stencil",
    ):
        if row.get(key) is not None:
            explicit = row[key]
            break
    if explicit is not None:
        if isinstance(explicit, Mapping):
            explicit = explicit.get("variables", explicit.get("columns", list(explicit.keys())))
        return tuple(dict.fromkeys(_as_name_list(explicit)))
    support = set(_as_name_list(row.get("linear", {}).keys()))
    support.update(_as_name_list(row.get("threshold", {}).keys()))
    return tuple(sorted(support))


class SupportPattern:
    """Sparse row/column support and orthogonal perturbation coloring.

    The pattern depends only on the declared dependency upper bounds, so one
    instance can be reused at multiple states.
    """

    def __init__(
        self,
        row_specs: Sequence[Mapping[str, Any]],
        variable_names: Sequence[str] | None = None,
        support: Mapping[str, Sequence[str]] | None = None,
    ):
        self.row_specs = [dict(r) for r in row_specs]
        self.row_ids = [str(r.get("id") or r.get("row_id") or r.get("name")) for r in self.row_specs]
        if len(set(self.row_ids)) != len(self.row_ids):
            raise ValueError("row ids must be unique")

        if variable_names is None:
            names: list[str] = []
            for row in self.row_specs:
                names.extend(row_support(row))
            if support:
                for cols in support.values():
                    names.extend(_as_name_list(cols))
            variable_names = list(dict.fromkeys(names))
        self.variable_names = [str(v) for v in variable_names]
        self.col_index = {name: i for i, name in enumerate(self.variable_names)}
        self.row_index = {rid: i for i, rid in enumerate(self.row_ids)}

        self.row_support: dict[str, tuple[str, ...]] = {}
        for row in self.row_specs:
            rid = str(row.get("id") or row.get("row_id") or row.get("name"))
            cols = row_support(row)
            if support and rid in support:
                cols = tuple(dict.fromkeys([*cols, *_as_name_list(support[rid])]))
            unknown = [c for c in cols if c not in self.col_index]
            if unknown:
                # Extend rather than reject: sparse materials may list a
                # dependency that was omitted from the variable table.
                for c in unknown:
                    self.col_index[c] = len(self.variable_names)
                    self.variable_names.append(c)
            self.row_support[rid] = cols

        self.col_support: dict[str, list[str]] = {c: [] for c in self.variable_names}
        for rid, cols in self.row_support.items():
            for c in cols:
                self.col_support.setdefault(c, []).append(rid)

        self.conflicts = self._build_conflicts()
        self.colors = self.color()

    @classmethod
    def from_exchange(cls, data: Mapping[str, Any]) -> "SupportPattern":
        variables = normalize_variables(data)
        support: dict[str, Sequence[str]] = {}
        for key in (
            "support_pattern",
            "dependency_upper_bounds",
            "dependency_upper_bound",
            "spatial_support",
            "row_support",
        ):
            value = data.get(key)
            if isinstance(value, Mapping):
                for row_id, cols in value.items():
                    support.setdefault(str(row_id), _as_name_list(cols))
            elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
                for item in value:
                    if isinstance(item, Mapping):
                        rid = item.get("row", item.get("id", item.get("row_id")))
                        cols = item.get("variables", item.get("support", item.get("columns")))
                        if rid is not None and cols is not None:
                            support[str(rid)] = _as_name_list(cols)
        return cls(
            normalize_rows(data),
            [v["name"] for v in variables],
            support or None,
        )

    def _build_conflicts(self) -> dict[str, set[str]]:
        conflicts: dict[str, set[str]] = {c: set() for c in self.variable_names}
        for cols in self.row_support.values():
            cols = list(cols)
            for i, a in enumerate(cols):
                conflicts.setdefault(a, set())
                for b in cols[i + 1 :]:
                    conflicts[a].add(b)
                    conflicts.setdefault(b, set()).add(a)
        return conflicts

    def color(self, columns: Sequence[str] | None = None) -> dict[str, int]:
        """DSATUR coloring; same-color columns never share a supported row."""
        cols = list(columns) if columns is not None else list(self.variable_names)
        colored: dict[str, int] = {}
        # Deterministic DSATUR.  Degree is a useful tie-breaker for sparse
        # stencils; declaration order breaks remaining ties.
        order_index = {c: i for i, c in enumerate(cols)}
        while len(colored) < len(cols):
            uncolored = [c for c in cols if c not in colored]

            def saturation(c: str) -> tuple[int, int, int]:
                neighbor_colors = {colored[n] for n in self.conflicts.get(c, ()) if n in colored}
                return (len(neighbor_colors), len(self.conflicts.get(c, ())), -order_index[c])

            c = max(uncolored, key=saturation)
            used = {colored[n] for n in self.conflicts.get(c, ()) if n in colored}
            color = 0
            while color in used:
                color += 1
            colored[c] = color
        return colored

    def make_batches(
        self,
        primary_columns: Sequence[str] | None = None,
        *,
        extra_columns: Sequence[str] | None = None,
        priority: Sequence[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Priority-aware orthogonal batches.

        Primary columns are each included once.  Extra columns (typically
        locked controls) are inserted into an already-compatible batch when
        possible, but never create a billable batch of their own.
        """
        if primary_columns is None:
            primary_columns = list(self.variable_names)
        primary = [c for c in _as_name_list(primary_columns) if c in self.col_index]
        extras = [c for c in _as_name_list(extra_columns) if c in self.col_index and c not in primary]

        priority = _as_name_list(priority)
        row_rank = {rid: i for i, rid in enumerate(priority)}
        declaration_order = {c: i for i, c in enumerate(self.variable_names)}

        def col_rank(c: str) -> tuple[int, int]:
            ranks = [row_rank[r] for r in self.col_support.get(c, []) if r in row_rank]
            return (min(ranks) if ranks else len(row_rank) + 1, declaration_order[c])

        pending = sorted(dict.fromkeys(primary), key=col_rank)
        extra_pending = list(dict.fromkeys(extras))
        batches: list[dict[str, Any]] = []
        batch_no = 0
        while pending:
            first = pending.pop(0)
            cols = [first]
            i = 0
            while i < len(pending):
                c = pending[i]
                if all(c not in self.conflicts.get(b, ()) for b in cols):
                    cols.append(c)
                    pending.pop(i)
                else:
                    i += 1
            # Opportunistically add extras.  They cannot make a primary row
            # ambiguous because compatibility is checked against all members.
            i = 0
            while i < len(extra_pending):
                c = extra_pending[i]
                if all(c not in self.conflicts.get(b, ()) for b in cols):
                    cols.append(c)
                    extra_pending.pop(i)
                else:
                    i += 1
            batches.append({"id": f"batch-{batch_no}", "columns": cols})
            batch_no += 1
        return batches

    def dense_support_mask(self, rows: Sequence[str] | None = None) -> np.ndarray:
        rids = list(rows) if rows is not None else self.row_ids
        mask = np.zeros((len(rids), len(self.variable_names)), dtype=bool)
        for i, rid in enumerate(rids):
            for c in self.row_support.get(str(rid), ()):  # type: ignore[arg-type]
                if c in self.col_index:
                    mask[i, self.col_index[c]] = True
        return mask


class EvaluationLedger:
    """Count every physical/local trial callback and explain the spend."""

    def __init__(self, budget: int | float | None = None):
        self.budget = None if budget is None else float(budget)
        self.records: list[dict[str, Any]] = []
        self.denied: list[dict[str, Any]] = []

    @property
    def used(self) -> int:
        return len(self.records)

    @property
    def remaining(self) -> float | None:
        if self.budget is None:
            return None
        return self.budget - self.used

    def can_spend(self, n: int = 1) -> bool:
        return self.budget is None or self.used + n <= self.budget + 1e-12

    def record(
        self,
        *,
        kind: str,
        state: Mapping[str, float],
        delta: Mapping[str, float] | None = None,
        columns: Sequence[str] | None = None,
        sides: Mapping[str, int] | None = None,
        requested_step: float | Mapping[str, float] | None = None,
        actual_step: Mapping[str, float] | None = None,
        group: str | int | None = None,
        branch_changes: Sequence[str] | None = None,
        interpreted_rows: Sequence[str] | None = None,
        note: str | None = None,
        counted: bool = True,
        result_summary: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        rec = {
            "index": len(self.records),
            "counted": counted,
            "kind": kind,
            "group": group,
            "columns": list(columns or []),
            "sides": dict(sides or {}),
            "requested_step": requested_step,
            "actual_step": dict(actual_step or {}),
            "delta": {k: float(v) for k, v in (delta or {}).items() if abs(float(v)) > 0.0},
            "state": {k: float(v) for k, v in state.items()},
            "branch_changes": list(branch_changes or []),
            "interpreted_rows": list(interpreted_rows or []),
            "note": note,
            "result_summary": dict(result_summary or {}),
        }
        if counted:
            if not self.can_spend():
                denied = dict(rec)
                denied["reason"] = "budget_exhausted"
                self.denied.append(denied)
                raise EvaluationBudgetExceeded(f"evaluation budget {self.budget} exhausted")
            rec["index"] = len(self.records)
            self.records.append(rec)
        return rec

    def counts_by_kind(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for rec in self.records:
            if rec.get("counted", True):
                out[rec["kind"]] = out.get(rec["kind"], 0) + 1
        return dict(sorted(out.items()))

    def summary(self) -> dict[str, Any]:
        return {
            "budget": self.budget,
            "used": self.used,
            "evaluations_used": self.used,
            "total_evaluations": self.used,
            "calls": self.used,
            "remaining": self.remaining,
            "by_kind": self.counts_by_kind(),
            "denied_count": len(self.denied),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            **self.summary(),
            "evaluations": self.records,
            "denied": self.denied,
        }


class TrialInterface:
    """Adapter for the repository contract and common one-argument callbacks."""

    def __init__(
        self,
        callback: Callable[..., Any],
        row_specs: Sequence[Mapping[str, Any]] | None = None,
        *,
        parameter_format: str = "auto",
    ):
        self.callback = callback
        self.row_specs = list(row_specs or [])
        self.parameter_format = parameter_format

    def _call(self, values: Mapping[str, float]) -> Any:
        fmt = self.parameter_format
        if fmt == "values":
            return self.callback(dict(values))
        if fmt in {"rows_values", "physics"}:
            return self.callback(self.row_specs, dict(values))
        if fmt == "values_rows":
            return self.callback(dict(values), self.row_specs)
        if fmt == "trial":
            return self.callback({"rows": self.row_specs, "values": dict(values)})

        # auto
        try:
            sig = inspect.signature(self.callback)
            required = [
                p
                for p in sig.parameters.values()
                if p.default is inspect.Parameter.empty
                and p.kind
                in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            ]
            n_required = len(required)
        except (TypeError, ValueError):
            n_required = 1
        if n_required >= 2:
            return self.callback(self.row_specs, dict(values))
        return self.callback(dict(values))

    @staticmethod
    def normalize_result(raw: Any, row_ids: Sequence[str]) -> dict[str, tuple[float, Any]]:
        if not isinstance(raw, Mapping):
            raise TypeError("trial callback must return a mapping keyed by row id")
        out: dict[str, tuple[float, Any]] = {}
        for rid in row_ids:
            if rid not in raw:
                continue
            item = raw[rid]
            if isinstance(item, tuple) and len(item) >= 2:
                value, branch = item[0], item[1]
            elif isinstance(item, Sequence) and not isinstance(item, (str, bytes)) and len(item) >= 2:
                value, branch = item[0], item[1]
            elif isinstance(item, Mapping):
                value = item.get("value", item.get("tendency", item.get("y")))
                branch = item.get("branch", item.get("phase", item.get("branch_id")))
            else:
                value = getattr(item, "value", getattr(item, "tendency", None))
                branch = getattr(item, "branch", getattr(item, "branch_id", None))
            if value is None or branch is None:
                raise TypeError(f"row {rid!r} result lacks value/branch")
            try:
                finite_value = _finite_number(value)
            except (TypeError, ValueError):
                finite_value = float("nan")
            out[str(rid)] = (finite_value, branch)
        return out

    def __call__(self, values: Mapping[str, float], row_ids: Sequence[str]) -> dict[str, tuple[float, Any]]:
        raw = self._call(values)
        return self.normalize_result(raw, row_ids)


class SparseJacobian:
    """Sparse verified derivatives plus evidence and rejection metadata."""

    def __init__(
        self,
        pattern: SupportPattern,
        *,
        state: Mapping[str, float],
        baseline: Mapping[str, tuple[float, Any]],
        evidence: dict[tuple[str, str], dict[str, Any]] | None = None,
        row_status: dict[str, dict[str, Any]] | None = None,
        report: dict[str, Any] | None = None,
    ):
        self.pattern = pattern
        self.state = {k: float(v) for k, v in state.items()}
        self.baseline = dict(baseline)
        self.evidence = evidence or {}
        self.row_status = row_status or {}
        self.report = report or {}

    @property
    def row_ids(self) -> list[str]:
        return list(self.pattern.row_ids)

    @property
    def variable_names(self) -> list[str]:
        return list(self.pattern.variable_names)

    @property
    def columns(self) -> list[str]:
        return self.variable_names

    @property
    def shape(self) -> tuple[int, int]:
        return (len(self.row_ids), len(self.variable_names))

    @property
    def rows(self) -> dict[str, dict[str, float]]:
        return self.sparse_payload()["rows"]

    def get(self, row: str, column: str) -> float | None:
        item = self.evidence.get((row, column))
        if item and item.get("status") == VERIFIED:
            return float(item["value"])
        return None

    def verified_pairs(self) -> list[tuple[str, str, float]]:
        return [
            (r, c, float(e["value"]))
            for (r, c), e in self.evidence.items()
            if e.get("status") == VERIFIED and e.get("value") is not None
        ]

    def usable_rows(
        self,
        *,
        active_columns: Sequence[str] | None = None,
        require_all_active_support: bool = True,
    ) -> list[str]:
        active = set(self.variable_names if active_columns is None else _as_name_list(active_columns))
        out: list[str] = []
        for rid in self.row_ids:
            status = self.row_status.get(rid, {}).get("status")
            if status == VERIFIED:
                out.append(rid)
                continue
            if not require_all_active_support:
                has_any = any(
                    self.evidence.get((rid, c), {}).get("status") == VERIFIED
                    for c in self.pattern.row_support.get(rid, ())
                    if c in active
                )
                if has_any:
                    out.append(rid)
        return out

    def to_dense(
        self,
        rows: Sequence[str] | None = None,
        columns: Sequence[str] | None = None,
        *,
        missing: float | None = np.nan,
        verified_only: bool = True,
    ) -> np.ndarray:
        """Materialize a small matrix.

        Missing derivatives are NaN by default, never silently zero.  Columns
        outside a row's declared support are exact structural zeros.
        """
        rids = list(self.row_ids if rows is None else rows)
        cols = list(self.variable_names if columns is None else columns)
        mat = np.full((len(rids), len(cols)), np.nan if missing is None else missing, dtype=float)
        for i, rid in enumerate(rids):
            support = set(self.pattern.row_support.get(rid, ()))
            for j, col in enumerate(cols):
                if col not in support:
                    mat[i, j] = 0.0
                    continue
                ev = self.evidence.get((rid, col))
                if ev is not None and (not verified_only or ev.get("status") == VERIFIED):
                    if ev.get("value") is not None:
                        mat[i, j] = float(ev["value"])
        return mat

    toarray = to_dense
    as_dense = to_dense
    dense = to_dense

    def sparse_payload(self) -> dict[str, Any]:
        rows: dict[str, dict[str, float]] = {}
        evidence: list[dict[str, Any]] = []
        evidence_by_row: dict[str, dict[str, dict[str, Any]]] = {}
        for (rid, col), ev in sorted(self.evidence.items(), key=lambda x: (x[0][0], x[0][1])):
            item = dict(ev)
            item["row"] = rid
            item["column"] = col
            evidence.append(_jsonable(item))
            evidence_by_row.setdefault(rid, {})[col] = {
                "status": ev.get("status"),
                "side": ev.get("side"),
                "value": ev.get("value") if ev.get("status") == VERIFIED else None,
                "evaluation_index": ev.get("evaluation_index"),
                "reason": ev.get("reason"),
            }
            if ev.get("status") == VERIFIED and ev.get("value") is not None:
                rows.setdefault(rid, {})[col] = float(ev["value"])
        return {
            "format": "sparse_verified_rows/v1",
            "rows": rows,
            "evidence": evidence,
            "evidence_by_row": evidence_by_row,
            "row_status": _jsonable(self.row_status),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            **self.sparse_payload(),
            "state": self.state,
            "baseline": {
                rid: {"value": float(v), "branch": branch}
                for rid, (v, branch) in self.baseline.items()
            },
            "report": _jsonable(self.report),
        }


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, Mapping):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _jsonable(obj.tolist())
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, (float, int, str, bool)) or obj is None:
        return obj
    if isinstance(obj, Path):
        return str(obj)
    if hasattr(obj, "to_dict"):
        return _jsonable(obj.to_dict())
    return str(obj)


def decode_probe(
    pattern: SupportPattern,
    baseline: Mapping[str, tuple[float, Any]],
    probe: Mapping[str, tuple[float, Any]],
    delta: Mapping[str, float],
    *,
    group: str | int | None = None,
    tolerance: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Decode one sparse/merged trial without attributing crosstalk.

    Returns separate lists for clean derivatives, branch-changed rows, and
    rows for which multiple perturbed columns intersect the support.
    """
    delta = {c: float(v) for c, v in delta.items() if abs(float(v)) > 0.0}
    clean: list[dict[str, Any]] = []
    branch_changed: list[dict[str, Any]] = []
    crosstalk: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    tol = dict(tolerance or {})

    for rid in pattern.row_ids:
        if rid not in baseline or rid not in probe:
            continue
        supported_hits = [c for c in delta if c in set(pattern.row_support.get(rid, ()))]
        base_value, base_branch = baseline[rid]
        probe_value, probe_branch = probe[rid]
        rec = {
            "row": rid,
            "group": group,
            "columns": supported_hits,
            "baseline_branch": base_branch,
            "probe_branch": probe_branch,
        }
        if len(supported_hits) > 1:
            rec["reason"] = "multiple perturbed columns intersect declared support"
            crosstalk.append(rec)
            continue
        if len(supported_hits) != 1:
            continue
        col = supported_hits[0]
        signed_delta = delta[col]
        rec["column"] = col
        rec["side"] = int(np.sign(signed_delta))
        rec["step"] = abs(signed_delta)
        if base_branch != probe_branch:
            rec["reason"] = "branch changed during grouped perturbation"
            rec["contaminated_difference"] = probe_value - base_value
            branch_changed.append(rec)
            continue
        value = (probe_value - base_value) / signed_delta
        if not math.isfinite(value):
            rec["reason"] = "non-finite derivative"
            rec["status"] = NONFINITE
            errors.append(rec)
            continue
        rec["value"] = value
        rec["status"] = VERIFIED
        rec["tolerance"] = tol
        clean.append(rec)

    return {
        "clean": clean,
        "branch_changed": branch_changed,
        "crosstalk": crosstalk,
        "errors": errors,
        "interpreted_rows": [r["row"] for r in clean],
        "branch_changed_rows": [r["row"] for r in branch_changed],
        "crosstalk_rows": [r["row"] for r in crosstalk],
        "error_rows": [r["row"] for r in errors],
    }


class SparseJacobianBuilder:
    """Evaluate a branch-safe sparse finite-difference Jacobian."""

    def __init__(
        self,
        pattern: SupportPattern,
        trial: Callable[..., Any] | TrialInterface,
        *,
        lower: Mapping[str, float] | None = None,
        upper: Mapping[str, float] | None = None,
        ledger: EvaluationLedger | None = None,
        step: float = 0.01,
        fd_rtol: float = DEFAULT_FD_RTOL,
        fd_atol: float = DEFAULT_FD_ATOL,
        tolerance: float | Mapping[str, float] | None = None,
        rtol: float | None = None,
        atol: float | None = None,
        branch_eps: float = 1e-10,
        min_step: float = 1e-9,
        max_retries: int = 3,
        parameter_format: str = "auto",
    ):
        self.pattern = pattern
        if isinstance(trial, TrialInterface):
            self.trial = trial
        else:
            self.trial = TrialInterface(
                trial,
                pattern.row_specs,
                parameter_format=parameter_format,
            )
        self.lower = {c: -np.inf for c in pattern.variable_names}
        self.upper = {c: np.inf for c in pattern.variable_names}
        if lower:
            self.lower.update({k: float(v) for k, v in lower.items()})
        if upper:
            self.upper.update({k: float(v) for k, v in upper.items()})
        self.ledger = ledger or EvaluationLedger()
        if rtol is not None:
            fd_rtol = rtol
        if atol is not None:
            fd_atol = atol
        if tolerance is not None:
            if isinstance(tolerance, Mapping):
                fd_rtol = tolerance.get("rtol", tolerance.get("relative", fd_rtol))
                fd_atol = tolerance.get("atol", tolerance.get("absolute", fd_atol))
            else:
                # A single requested tolerance is interpreted as both the
                # absolute and relative comparison scale.
                fd_rtol = float(tolerance)
                fd_atol = float(tolerance)
        self.step = float(step)
        self.fd_rtol = float(fd_rtol)
        self.fd_atol = float(fd_atol)
        self.branch_eps = branch_eps
        self.min_step = min_step
        self.max_retries = max_retries
        self.evidence: dict[tuple[str, str], dict[str, Any]] = {}
        self.row_status: dict[str, dict[str, Any]] = {}

    def _threshold_margin(self, rid: str, state: Mapping[str, float]) -> float | None:
        spec = next((r for r in self.pattern.row_specs if str(r.get("id")) == rid), None)
        if spec is None:
            return None
        th = spec.get("threshold") or {}
        if not th:
            return None
        try:
            return math.fsum(float(state[c]) * float(w) for c, w in th.items())
        except KeyError:
            return None

    def _feasible_magnitude(self, col: str, state: Mapping[str, float], side: int, requested: float) -> float | None:
        x = float(state[col])
        h = abs(float(requested))
        if side > 0:
            room = self.upper.get(col, np.inf) - x
        else:
            room = x - self.lower.get(col, -np.inf)
        if not math.isfinite(room):
            return h
        # Prefer exactly the requested step.  If near a bound, use the distance
        # to the bound only when it remains numerically resolvable.
        if room + 1e-12 >= h:
            return h
        if room >= self.min_step:
            return max(room, self.min_step)
        return None

    def _row_safe_side(
        self,
        rid: str,
        col: str,
        state: Mapping[str, float],
        baseline_branch: Any,
        requested: float,
    ) -> int | None:
        """Return the side predicted to remain in the baseline branch."""
        spec = next((r for r in self.pattern.row_specs if str(r.get("id")) == rid), None)
        if spec is None:
            return None
        coeff = float((spec.get("threshold") or {}).get(col, 0.0))
        margin = self._threshold_margin(rid, state)
        if coeff == 0.0 or margin is None:
            return None

        candidates: list[tuple[bool, int]] = []
        for side in (-1, 1):
            mag = self._feasible_magnitude(col, state, side, requested)
            if mag is None:
                continue
            new_margin = margin + coeff * side * mag
            if margin > self.branch_eps:
                safe = new_margin > self.branch_eps
            elif margin < -self.branch_eps:
                safe = new_margin < -self.branch_eps
            else:
                # Contract: threshold > 0 is the extra/active branch.  At the
                # boundary the baseline result is therefore non-positive.
                safe = new_margin < -self.branch_eps
            candidates.append((safe, side))
        safe_sides = [side for safe, side in candidates if safe]
        if len(safe_sides) == 1:
            return safe_sides[0]
        if len(safe_sides) == 2:
            return None  # either is acceptable
        # No full safe candidate.  Choose the direction that moves away from
        # the boundary; adaptive shortening may still verify it.
        if margin > self.branch_eps:
            return 1 if coeff > 0 else -1
        return -1 if coeff > 0 else 1

    def choose_side(
        self,
        col: str,
        state: Mapping[str, float],
        baseline: Mapping[str, tuple[float, Any]],
        *,
        priority: Sequence[str] | None = None,
        requested: float | None = None,
        force_side: int | None = None,
        shrink: float = 1.0,
    ) -> tuple[int | None, float | None, dict[str, Any]]:
        h = abs(self.step if requested is None else requested) * shrink
        if force_side is not None:
            mag = self._feasible_magnitude(col, state, force_side, h)
            return force_side, mag, {"forced": True}

        priority = _as_name_list(priority)
        row_rank = {rid: i for i, rid in enumerate(priority)}
        support_rows = list(self.pattern.col_support.get(col, []))
        best: tuple[tuple[Any, ...], int, float] | None = None
        meta: dict[str, Any] = {"row_predictions": {}}
        for side in (1, -1):  # default preference is forward when tied
            mag = self._feasible_magnitude(col, state, side, h)
            if mag is None:
                continue
            unsafe: list[str] = []
            safe: list[str] = []
            for rid in support_rows:
                base_branch = baseline.get(rid, (None, None))[1]
                preferred = self._row_safe_side(rid, col, state, base_branch, h)
                if preferred is None:
                    safe.append(rid)
                elif preferred == side:
                    safe.append(rid)
                else:
                    unsafe.append(rid)
            # Protect business-priority rows first.  The tuple compares whether
            # the highest-priority supported row is unsafe, then counts.
            ranked = sorted(support_rows, key=lambda r: row_rank.get(r, 10**9))
            priority_flags = tuple(
                1 if r in unsafe else 0 for r in ranked[: min(4, len(ranked))]
            )
            score_key = (priority_flags, len(unsafe), -mag)
            meta["row_predictions"][str(side)] = {"safe": safe, "unsafe": unsafe, "magnitude": mag}
            candidate = (score_key, side, mag)
            if best is None or score_key < best[0]:
                best = candidate
        if best is None:
            return None, None, {"reason": INFEASIBLE_PERTURBATION}
        _, side, mag = best
        return side, mag, meta

    def _evaluate(
        self,
        state: Mapping[str, float],
        *,
        kind: str,
        delta: Mapping[str, float] | None = None,
        group: str | int | None = None,
        columns: Sequence[str] | None = None,
        sides: Mapping[str, int] | None = None,
        requested_step: Any = None,
        actual_step: Mapping[str, float] | None = None,
        note: str | None = None,
    ) -> tuple[dict[str, tuple[float, Any]] | None, dict[str, Any] | None]:
        if not self.ledger.can_spend(1):
            self.ledger.denied.append(
                {
                    "kind": kind,
                    "group": group,
                    "columns": list(columns or []),
                    "reason": "budget_exhausted",
                    "delta": dict(delta or {}),
                }
            )
            return None, None
        rec = self.ledger.record(
            kind=kind,
            state=state,
            delta=delta,
            columns=columns,
            sides=sides,
            requested_step=requested_step if requested_step is not None else self.step,
            actual_step=actual_step,
            group=group,
            note=note,
        )
        try:
            result = self.trial(state, self.pattern.row_ids)
        except Exception as exc:  # callback failure is a rejection, not a crash
            rec["error"] = f"{type(exc).__name__}: {exc}"
            return None, rec
        rec["result_summary"] = {
            rid: {"value": value, "branch": branch} for rid, (value, branch) in result.items()
        }
        return result, rec

    def _make_trial_state(self, state: Mapping[str, float], delta: Mapping[str, float]) -> dict[str, float]:
        trial_state = {c: float(v) for c, v in state.items()}
        for c, d in delta.items():
            trial_state[c] = float(trial_state.get(c, 0.0)) + float(d)
            lo = self.lower.get(c, -np.inf)
            hi = self.upper.get(c, np.inf)
            if trial_state[c] < lo - 1e-9 or trial_state[c] > hi + 1e-9:
                raise ValueError(f"perturbation for {c} leaves bounds")
        return trial_state

    def _merge_evidence(self, key: tuple[str, str], attempt: dict[str, Any]) -> dict[str, Any]:
        existing = self.evidence.get(key)
        if existing is None:
            ev = {
                "status": attempt.pop("status", NOT_ATTEMPTED),
                "value": attempt.pop("value", None),
                "attempts": [],
            }
        else:
            ev = existing
        # Never downgrade a verified pair because a later deliberately
        # different-side probe crossed a branch.
        old_status = ev.get("status")
        new_status = attempt.get("status")
        if old_status == VERIFIED and new_status == INCONSISTENT:
            ev["status"] = INCONSISTENT
            ev["value"] = None
            ev["reason"] = attempt.get("reason")
        elif old_status == VERIFIED and new_status != VERIFIED:
            # A later deliberately different-side probe crossing a branch does
            # not impeach an earlier same-branch verified probe.
            attempt["does_not_invalidate_existing_evidence"] = True
        else:
            if new_status == VERIFIED:
                ev["status"] = VERIFIED
                if attempt.get("value") is not None:
                    ev["value"] = attempt["value"]
            elif old_status != VERIFIED:
                ev["status"] = new_status or old_status
                ev["value"] = None
                ev["reason"] = attempt.get("reason")
        is_verification = bool(attempt.get("cross_check")) and ev.get("status") == VERIFIED
        if is_verification:
            for field_name in ("error_estimate", "cross_check"):
                if field_name in attempt:
                    ev[field_name] = attempt[field_name]
            if attempt.get("verification_evaluation_index") is not None:
                ev["verification_evaluation_index"] = attempt["verification_evaluation_index"]
        else:
            for field_name in (
                "side",
                "step",
                "signed_delta",
                "evaluation_index",
                "group",
                "baseline_branch",
                "probe_branch",
                "error_estimate",
                "cross_check",
                "method",
            ):
                if field_name in attempt:
                    ev[field_name] = attempt[field_name]
        ev.setdefault("attempts", []).append(_jsonable(attempt))
        self.evidence[key] = ev
        return ev

    def _ingest_probe(
        self,
        *,
        probe: Mapping[str, tuple[float, Any]],
        baseline: Mapping[str, tuple[float, Any]],
        delta: Mapping[str, float],
        evaluation_index: int,
        group: str | int,
        kind: str,
    ) -> dict[str, Any]:
        decoded = decode_probe(self.pattern, baseline, probe, delta, group=group)
        for item in decoded["clean"]:
            key = (item["row"], item["column"])
            self._merge_evidence(
                key,
                {
                    "status": VERIFIED,
                    "value": item["value"],
                    "side": item["side"],
                    "step": item["step"],
                    "signed_delta": delta[item["column"]],
                    "evaluation_index": evaluation_index,
                    "group": group,
                    "baseline_branch": item["baseline_branch"],
                    "probe_branch": item["probe_branch"],
                    "method": "one_sided_difference",
                    "probe_kind": kind,
                },
            )
        for item in decoded["branch_changed"]:
            for col in item["columns"]:
                key = (item["row"], col)
                self._merge_evidence(
                    key,
                    {
                        "status": BRANCH_CROSSED,
                        "value": None,
                        "side": int(np.sign(delta[col])),
                        "step": abs(delta[col]),
                        "signed_delta": delta[col],
                        "evaluation_index": evaluation_index,
                        "group": group,
                        "baseline_branch": item["baseline_branch"],
                        "probe_branch": item["probe_branch"],
                        "reason": item["reason"],
                        "contaminated_difference": item.get("contaminated_difference"),
                        "probe_kind": kind,
                    },
                )
        for item in decoded["crosstalk"]:
            for col in item["columns"]:
                key = (item["row"], col)
                self._merge_evidence(
                    key,
                    {
                        "status": CROSSTALK,
                        "value": None,
                        "side": int(np.sign(delta[col])),
                        "step": abs(delta[col]),
                        "signed_delta": delta[col],
                        "evaluation_index": evaluation_index,
                        "group": group,
                        "baseline_branch": item.get("baseline_branch"),
                        "probe_branch": item.get("probe_branch"),
                        "reason": item["reason"],
                        "probe_kind": kind,
                    },
                )
        for item in decoded.get("errors", []):
            col = item["column"]
            self._merge_evidence(
                (item["row"], col),
                {
                    "status": NONFINITE,
                    "value": None,
                    "side": item["side"],
                    "step": item["step"],
                    "signed_delta": delta[col],
                    "evaluation_index": evaluation_index,
                    "group": group,
                    "baseline_branch": item.get("baseline_branch"),
                    "probe_branch": item.get("probe_branch"),
                    "reason": item.get("reason", "non-finite result"),
                    "probe_kind": kind,
                },
            )
        return decoded

    def _execute_batch(
        self,
        batch: Mapping[str, Any],
        state: Mapping[str, float],
        baseline: Mapping[str, tuple[float, Any]],
        *,
        priority: Sequence[str] | None,
        kind: str = "group_probe",
        force_sides: Mapping[str, int] | None = None,
        shrink: float = 1.0,
        requested_step: float | Mapping[str, float] | None = None,
    ) -> dict[str, Any] | None:
        cols = list(batch["columns"])
        delta: dict[str, float] = {}
        sides: dict[str, int] = {}
        actual_steps: dict[str, float] = {}
        plan_meta: dict[str, Any] = {}
        for col in cols:
            req = requested_step[col] if isinstance(requested_step, Mapping) else requested_step
            side, mag, meta = self.choose_side(
                col,
                state,
                baseline,
                priority=priority,
                requested=req if req is not None else self.step,
                force_side=(force_sides or {}).get(col),
                shrink=shrink,
            )
            plan_meta[col] = meta
            if side is None or mag is None:
                # Mark every supported row pair for this unprobeable column.
                for rid in self.pattern.col_support.get(col, []):
                    self._merge_evidence(
                        (rid, col),
                        {"status": INFEASIBLE_PERTURBATION, "value": None, "reason": meta.get("reason")},
                    )
                continue
            delta[col] = side * mag
            sides[col] = side
            actual_steps[col] = mag
        if not delta:
            return None
        try:
            trial_state = self._make_trial_state(state, delta)
        except Exception as exc:
            for col in delta:
                for rid in self.pattern.col_support.get(col, []):
                    self._merge_evidence(
                        (rid, col),
                        {"status": INFEASIBLE_PERTURBATION, "value": None, "reason": str(exc)},
                    )
            return None
        probe, rec = self._evaluate(
            trial_state,
            kind=kind,
            delta=delta,
            group=batch.get("id"),
            columns=list(delta),
            sides=sides,
            requested_step=requested_step,
            actual_step=actual_steps,
        )
        if rec is None:
            for col in cols:
                for rid in self.pattern.col_support.get(col, []):
                    self._merge_evidence(
                        (rid, col),
                        {"status": BUDGET_EXHAUSTED, "value": None, "reason": "no evaluation budget for probe"},
                    )
            return None
        if probe is None:
            for col in delta:
                for rid in self.pattern.col_support.get(col, []):
                    self._merge_evidence(
                        (rid, col),
                        {"status": CALLBACK_ERROR, "value": None, "reason": rec.get("error", "callback failed")},
                    )
            return {"record": rec, "decoded": None, "plan_meta": plan_meta}
        decoded = self._ingest_probe(
            probe=probe,
            baseline=baseline,
            delta=delta,
            evaluation_index=rec["index"],
            group=batch.get("id"),
            kind=kind,
        )
        rec["branch_changes"] = decoded["branch_changed_rows"]
        rec["interpreted_rows"] = decoded["interpreted_rows"]
        return {"record": rec, "decoded": decoded, "plan_meta": plan_meta}

    def _retry_failed(
        self,
        state: Mapping[str, float],
        baseline: Mapping[str, tuple[float, Any]],
        *,
        priority: Sequence[str] | None,
    ) -> None:
        priority = _as_name_list(priority)
        row_rank = {rid: i for i, rid in enumerate(priority)}
        for _ in range(max(1, self.max_retries * max(1, len(self.pattern.variable_names)))):
            if not self.ledger.can_spend(1):
                break
            candidates = []
            for (rid, col), ev in self.evidence.items():
                if ev.get("status") in {BRANCH_CROSSED, CROSSTALK, INCONSISTENT, CALLBACK_ERROR, NONFINITE}:
                    attempts = ev.get("attempts", [])
                    if len(attempts) >= self.max_retries + 1:
                        continue
                    candidates.append((row_rank.get(rid, 10**9), rid, col, ev))
            if not candidates:
                return
            _, rid, col, ev = min(candidates, key=lambda x: (x[0], x[1], x[2]))
            tried_deltas = {
                round(float(a.get("signed_delta", 0.0)), 14)
                for a in ev.get("attempts", [])
                if a.get("signed_delta") is not None
            }
            last_side = ev.get("side")
            options: list[dict[str, Any]] = []
            # First try the opposite side at full step.
            if last_side in (-1, 1):
                options.append({"force_side": -int(last_side), "shrink": 1.0})
            # Then ask the threshold contract for this specific row.
            preferred = self._row_safe_side(rid, col, state, baseline.get(rid, (None, None))[1], self.step)
            if preferred is not None:
                options.append({"force_side": preferred, "shrink": 1.0})
            # Finally shorten, preferring the row-safe side.
            safe_side = preferred or (int(last_side) if last_side in (-1, 1) else 1)
            for shrink in (0.5, 0.25, 0.125):
                options.append({"force_side": safe_side, "shrink": shrink})

            chosen = None
            for opt in options:
                side, mag, _ = self.choose_side(
                    col,
                    state,
                    baseline,
                    priority=priority,
                    force_side=opt["force_side"],
                    shrink=opt["shrink"],
                )
                if side is None:
                    continue
                signed = round(side * mag, 14)
                if signed in tried_deltas or abs(signed) < self.min_step:
                    continue
                chosen = opt
                break
            if chosen is None:
                self._merge_evidence(
                    (rid, col),
                    {"status": UNAVAILABLE, "value": None, "reason": "no distinct feasible branch-preserving probe"},
                )
                continue
            batch = {"id": f"retry-{rid}-{col}-{self.ledger.used}", "columns": [col]}
            self._execute_batch(
                batch,
                state,
                baseline,
                priority=priority,
                kind="branch_or_crosstalk_retry",
                force_sides={col: chosen["force_side"]},
                shrink=chosen["shrink"],
            )

    def _crosscheck(
        self,
        state: Mapping[str, float],
        baseline: Mapping[str, tuple[float, Any]],
        *,
        priority: Sequence[str] | None,
        reserve_evaluations: int = 1,
    ) -> None:
        # Re-probe each original orthogonal batch at half amplitude.  A batch is
        # checked only if every pair it was meant to establish is verified.
        batches: dict[Any, list[str]] = {}
        for (rid, col), ev in self.evidence.items():
            if ev.get("status") != VERIFIED:
                continue
            gid = ev.get("group")
            batches.setdefault(gid, []).append(col)
        ordered = sorted(batches.items(), key=lambda kv: kv[0] or "")
        for gid, cols in ordered:
            if self.ledger.remaining is not None and self.ledger.remaining < 1 + reserve_evaluations:
                break
            cols = list(dict.fromkeys(cols))
            # Do not combine columns that were not structurally orthogonal in
            # the first place.
            safe_cols: list[str] = []
            for c in cols:
                if all(c not in self.pattern.conflicts.get(o, ()) for o in safe_cols):
                    safe_cols.append(c)
            delta: dict[str, float] = {}
            for c in safe_cols:
                evs = [
                    e
                    for (r, cc), e in self.evidence.items()
                    if cc == c and e.get("group") == gid and e.get("signed_delta") is not None
                ]
                if not evs:
                    continue
                signed = float(evs[0]["signed_delta"]) / 2.0
                if abs(signed) >= self.min_step:
                    delta[c] = signed
            if not delta:
                continue
            trial_state = self._make_trial_state(state, delta)
            probe, rec = self._evaluate(
                trial_state,
                kind="smooth_branch_verification",
                delta=delta,
                group=f"half-{gid}",
                columns=list(delta),
                actual_step={c: abs(d) for c, d in delta.items()},
                note="half-step consistency probe",
            )
            if probe is None or rec is None:
                continue
            decoded = decode_probe(self.pattern, baseline, probe, delta, group=f"half-{gid}")
            rec["interpreted_rows"] = decoded["interpreted_rows"]
            rec["branch_changes"] = decoded["branch_changed_rows"]
            for item in decoded["clean"]:
                key = (item["row"], item["column"])
                old = self.evidence.get(key)
                if not old or old.get("status") != VERIFIED:
                    continue
                d1 = float(old["value"])
                d2 = float(item["value"])
                err = abs(d1 - d2)
                tol = self.fd_atol + self.fd_rtol * max(1.0, abs(d1), abs(d2))
                attempt = {
                    "status": VERIFIED if err <= tol else INCONSISTENT,
                    "value": d1 if err <= tol else None,
                    "verification_side": item["side"],
                    "verification_step": item["step"],
                    "verification_signed_delta": delta[item["column"]],
                    "verification_evaluation_index": rec["index"],
                    "verification_group": f"half-{gid}",
                    "error_estimate": err,
                    "cross_check": "half_step",
                    "reason": None if err <= tol else f"FD estimates differ by {err:g} > tolerance {tol:g}",
                }
                self._merge_evidence(key, attempt)

    def _finalize_row_status(
        self,
        probe_columns: Sequence[str],
        active_columns: Sequence[str] | None,
    ) -> dict[str, dict[str, Any]]:
        scope = list(probe_columns)
        active = set(scope if active_columns is None else _as_name_list(active_columns))
        status: dict[str, dict[str, Any]] = {}
        for rid in self.pattern.row_ids:
            support = list(self.pattern.row_support.get(rid, ()))
            scoped_support = [c for c in support if c in scope]
            active_support = [c for c in support if c in active]
            missing_all: list[str] = []
            missing_active: list[str] = []
            reasons: dict[str, str] = {}
            for c in scoped_support:
                ev = self.evidence.get((rid, c), {})
                if ev.get("status") != VERIFIED:
                    missing_all.append(c)
                    reasons[c] = ev.get("status", NOT_ATTEMPTED)
            for c in active_support:
                ev = self.evidence.get((rid, c), {})
                if ev.get("status") != VERIFIED:
                    missing_active.append(c)
                    reasons[c] = ev.get("status", NOT_ATTEMPTED)
            row_verified = not missing_active
            status[rid] = {
                "status": VERIFIED if row_verified else "unverified",
                "active_support": active_support,
                "missing_active_support": missing_active,
                "all_scoped_support_verified": not missing_all,
                "missing_scoped_support": missing_all,
                "reasons": reasons,
                "evidence_sides": {
                    c: self.evidence[(rid, c)].get("side")
                    for c in active_support
                    if (rid, c) in self.evidence
                },
            }
        self.row_status = status
        return status

    def build(
        self,
        state: Mapping[str, float],
        *,
        baseline: Mapping[str, tuple[float, Any]] | None = None,
        priority: Sequence[str] | None = None,
        columns: Sequence[str] | None = None,
        active_columns: Sequence[str] | None = None,
        extra_columns: Sequence[str] | None = None,
        verify: bool = True,
        crosscheck_reserve: int = 1,
    ) -> SparseJacobian:
        state = {c: float(state.get(c, 0.0)) for c in self.pattern.variable_names}
        priority = _as_name_list(priority)
        if columns is None:
            columns = list(self.pattern.variable_names)
        scope = list(dict.fromkeys(_as_name_list(columns)))
        if extra_columns is None:
            # Common call pattern: locked columns are not primary controls but
            # may be inserted for free into an orthogonal existing batch.
            extra_columns = []
        batches = self.pattern.make_batches(scope, extra_columns=extra_columns, priority=priority)

        if baseline is None:
            result, rec = self._evaluate(
                state,
                kind="baseline",
                group="baseline",
                note="current-state tendencies and branch ids",
            )
            if result is None:
                baseline = {}
            else:
                baseline = result
        # Baseline supplied by caller is not a new ledger evaluation.
        assert baseline is not None

        for batch in batches:
            if not self.ledger.can_spend(1):
                for col in batch["columns"]:
                    for rid in self.pattern.col_support.get(col, []):
                        self._merge_evidence(
                            (rid, col),
                            {"status": BUDGET_EXHAUSTED, "value": None, "reason": "budget exhausted before batch"},
                        )
                continue
            self._execute_batch(batch, state, baseline, priority=priority)

        self._retry_failed(state, baseline, priority=priority)

        if verify:
            self._crosscheck(state, baseline, priority=priority, reserve_evaluations=crosscheck_reserve)

        # Ensure every scoped structural pair has an explicit status.  Missing
        # derivatives remain absent/NaN, never an implicit zero.
        for rid in self.pattern.row_ids:
            for col in self.pattern.row_support.get(rid, ()):
                if col not in scope and col not in _as_name_list(extra_columns):
                    continue
                if (rid, col) not in self.evidence:
                    self._merge_evidence(
                        (rid, col),
                        {"status": NOT_ATTEMPTED, "value": None, "reason": "no probe covered pair"},
                    )

        active = scope if active_columns is None else _as_name_list(active_columns)
        row_status = self._finalize_row_status(scope + _as_name_list(extra_columns), active)
        coverage = self._coverage(scope, active, row_status)
        report = {
            "budget": self.ledger.budget,
            "evaluation_summary": self.ledger.summary(),
            "batches": batches,
            "coverage": coverage,
            "tolerance": {"rtol": self.fd_rtol, "atol": self.fd_atol},
            "rank_singular_tol": RANK_SINGULAR_TOL,
        }
        jac = SparseJacobian(
            self.pattern,
            state=state,
            baseline=baseline,
            evidence=self.evidence,
            row_status=row_status,
            report=report,
        )
        jac.report = report
        return jac

    def resolve_merged_probe(
        self,
        state: Mapping[str, float],
        delta: Mapping[str, float],
        *,
        baseline: Mapping[str, tuple[float, Any]] | None = None,
        priority: Sequence[str] | None = None,
        group: str = "merged",
        split_unsafe: bool = True,
    ) -> dict[str, Any]:
        """Run one deliberately merged probe and safely split unsafe rows.

        A row is never assigned a derivative from a probe where either its
        branch changed or multiple perturbed columns intersect its support.
        When budget permits, :meth:`_retry_failed` issues isolated/alternative
        probes and records every evaluation in the ledger.
        """
        full_state = {c: float(state.get(c, 0.0)) for c in self.pattern.variable_names}
        delta = {c: float(v) for c, v in delta.items() if abs(float(v)) > 0.0}
        if baseline is None:
            baseline_result, baseline_rec = self._evaluate(
                full_state, kind="baseline", group="baseline"
            )
            baseline = baseline_result or {}
            if baseline_rec is None and baseline_result is None and not self.ledger.can_spend():
                return {"ok": False, "reason": BUDGET_EXHAUSTED, "decoded": None}
        assert baseline is not None

        try:
            trial_state = self._make_trial_state(full_state, delta)
        except Exception as exc:
            return {"ok": False, "reason": INFEASIBLE_PERTURBATION, "error": str(exc), "decoded": None}

        probe, rec = self._evaluate(
            trial_state,
            kind="merged_probe",
            delta=delta,
            group=group,
            columns=list(delta),
            sides={c: int(np.sign(v)) for c, v in delta.items()},
        )
        if rec is None:
            for col in delta:
                for rid in self.pattern.col_support.get(col, []):
                    self._merge_evidence(
                        (rid, col),
                        {"status": BUDGET_EXHAUSTED, "value": None, "reason": "no budget for merged probe"},
                    )
            return {"ok": False, "reason": BUDGET_EXHAUSTED, "decoded": None}
        if probe is None:
            return {"ok": False, "reason": CALLBACK_ERROR, "error": rec.get("error"), "decoded": None}

        decoded = self._ingest_probe(
            probe=probe,
            baseline=baseline,
            delta=delta,
            evaluation_index=rec["index"],
            group=group,
            kind="merged_probe",
        )
        rec["interpreted_rows"] = decoded["interpreted_rows"]
        rec["branch_changes"] = decoded["branch_changed_rows"]
        rec["crosstalk_rows"] = decoded["crosstalk_rows"]

        if split_unsafe:
            self._retry_failed(full_state, baseline, priority=priority)

        row_status = self._finalize_row_status(list(delta), list(delta))
        jac = SparseJacobian(
            self.pattern,
            state=full_state,
            baseline=baseline,
            evidence=self.evidence,
            row_status=row_status,
            report={"evaluation_summary": self.ledger.summary()},
        )
        return {"ok": True, "decoded": decoded, "jacobian": jac, "evidence": self.evidence}

    def _coverage(
        self,
        scope: Sequence[str],
        active: Sequence[str],
        row_status: Mapping[str, Mapping[str, Any]],
    ) -> dict[str, Any]:
        eligible_pairs = 0
        verified_pairs = 0
        cross_checked_pairs = 0
        sides = {"-1": 0, "1": 0}
        for rid in self.pattern.row_ids:
            for col in self.pattern.row_support.get(rid, ()):
                if col not in scope:
                    continue
                if col in active:
                    eligible_pairs += 1
                    ev = self.evidence.get((rid, col), {})
                    if ev.get("status") == VERIFIED:
                        verified_pairs += 1
                        side = str(ev.get("side"))
                        if side in sides:
                            sides[side] += 1
                        if ev.get("cross_check"):
                            cross_checked_pairs += 1
        usable_rows = [rid for rid, st in row_status.items() if st.get("status") == VERIFIED]
        smooth_rows = []
        branch_stable_rows = []
        for spec in self.pattern.row_specs:
            rid = str(spec.get("id"))
            if not (spec.get("threshold") or {}):
                smooth_rows.append(rid)
            st = row_status.get(rid, {})
            if st.get("status") == VERIFIED:
                branch_stable_rows.append(rid)
        return {
            "eligible_active_pairs": eligible_pairs,
            "verified_active_pairs": verified_pairs,
            "pair_fraction": (verified_pairs / eligible_pairs) if eligible_pairs else 1.0,
            "cross_checked_active_pairs": cross_checked_pairs,
            "cross_check_fraction": (cross_checked_pairs / verified_pairs) if verified_pairs else 0.0,
            "known_globally_smooth_rows": smooth_rows,
            "branch_stable_verified_rows": branch_stable_rows,
            "usable_rows": usable_rows,
            "usable_row_count": len(usable_rows),
            "row_fraction": len(usable_rows) / max(1, len(self.pattern.row_ids)),
            "evidence_sides": sides,
            "probe_coverage": {
                "used_evaluations": self.ledger.used,
                "budget": self.ledger.budget,
                "group_batches": len({e.get("group") for e in self.ledger.records if e.get("kind") == "group_probe"}),
            },
        }


def _null_space(matrix: np.ndarray, rank_tol: float = 1e-11) -> np.ndarray:
    if matrix.size == 0:
        return np.eye(matrix.shape[1] if matrix.ndim == 2 else 0)
    _, s, vh = np.linalg.svd(matrix, full_matrices=True)
    rank = int(np.count_nonzero(s > rank_tol))
    return vh[rank:].T


def solve_bounded_equality_qp(
    H: np.ndarray,
    g: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    A: np.ndarray | None = None,
    *,
    max_iter: int = 500,
    tol: float = 1e-10,
) -> dict[str, Any]:
    """Active-set solver for 0.5 z'H z + g'z with bounds and A z = 0.

    The starting point z=0 is always feasible for assimilation increments
    (current state is in bounds and conservation equations are homogeneous).
    H is positive definite after adding the control-scale penalty.
    """
    n = H.shape[0]
    z = np.zeros(n, dtype=float)
    z = np.minimum(np.maximum(z, lower), upper)
    A = np.zeros((0, n)) if A is None else np.asarray(A, dtype=float).reshape(-1, n)
    eq_rows = [row.copy() for row in A if np.linalg.norm(row) > 0]

    active: dict[int, str] = {}
    for i in range(n):
        if abs(z[i] - lower[i]) <= 1e-9 * max(1.0, abs(lower[i])):
            active[i] = "lower"
        elif abs(z[i] - upper[i]) <= 1e-9 * max(1.0, abs(upper[i])):
            active[i] = "upper"
        if abs(upper[i] - lower[i]) <= 1e-12:
            active[i] = "fixed"

    def working_matrix() -> np.ndarray:
        rows = list(eq_rows)
        for i, kind in active.items():
            if kind in {"lower", "upper", "fixed"}:
                row = np.zeros(n)
                row[i] = 1.0
                rows.append(row)
        return np.asarray(rows, dtype=float).reshape(-1, n)

    iterations = 0
    released: list[int] = []
    while iterations < max_iter:
        iterations += 1
        E = working_matrix()
        Z = _null_space(E)
        grad = H @ z + g
        if Z.size:
            q = np.linalg.solve(Z.T @ H @ Z + np.eye(Z.shape[1]) * 1e-12, -Z.T @ grad)
            p = Z @ q
        else:
            p = np.zeros(n)

        if np.linalg.norm(p) <= tol * max(1.0, np.linalg.norm(grad)):
            # Find a bound whose release gives a feasible descent direction.
            release_choice: tuple[float, int, np.ndarray] | None = None
            for i, kind in list(active.items()):
                if kind == "fixed":
                    continue
                trial_active = {k: v for k, v in active.items() if k != i}
                rows = list(eq_rows)
                for k in trial_active:
                    row = np.zeros(n)
                    row[k] = 1.0
                    rows.append(row)
                Ei = np.asarray(rows, dtype=float).reshape(-1, n)
                Zi = _null_space(Ei)
                if Zi.size == 0:
                    continue
                qi = np.linalg.solve(Zi.T @ H @ Zi + np.eye(Zi.shape[1]) * 1e-12, -Zi.T @ grad)
                pi = Zi @ qi
                if np.linalg.norm(pi) <= tol:
                    continue
                directional = float(grad @ pi)
                if directional >= -1e-9:
                    continue
                if kind == "lower" and pi[i] < -1e-8:
                    continue
                if kind == "upper" and pi[i] > 1e-8:
                    continue
                score = directional / max(1.0, np.linalg.norm(pi))
                if release_choice is None or score < release_choice[0]:
                    release_choice = (score, i, pi)
            if release_choice is None:
                return {
                    "z": z,
                    "converged": True,
                    "iterations": iterations,
                    "active_bounds": dict(active),
                }
            _, remove_i, _ = release_choice
            active.pop(remove_i, None)
            released.append(remove_i)
            continue

        alpha = 1.0
        hit: int | None = None
        for i in range(n):
            if p[i] < -tol:
                candidate = (lower[i] - z[i]) / p[i]
                if candidate < alpha:
                    alpha, hit = max(0.0, candidate), i
            elif p[i] > tol:
                candidate = (upper[i] - z[i]) / p[i]
                if candidate < alpha:
                    alpha, hit = max(0.0, candidate), i
        alpha = float(min(1.0, max(0.0, alpha)))
        z = z + alpha * p
        if hit is not None and alpha < 1.0 - 1e-10:
            if p[hit] > 0:
                z[hit] = upper[hit]
                active[hit] = "upper"
            else:
                z[hit] = lower[hit]
                active[hit] = "lower"
        else:
            # Remove tiny numerical violations.
            z = np.minimum(np.maximum(z, lower), upper)

    return {
        "z": z,
        "converged": False,
        "iterations": iterations,
        "active_bounds": dict(active),
    }


def constraint_support_report(
    jac: SparseJacobian,
    constraint: Mapping[str, Any],
    *,
    locked: Sequence[str] = (),
    singular_tol: float = RANK_SINGULAR_TOL,
) -> dict[str, Any]:
    """Check required-row coverage and numerical rank for one conservation group."""
    name = str(constraint.get("name", "constraint"))
    terms = {str(k): float(v) for k, v in (constraint.get("terms") or {}).items()}
    required = _as_name_list(constraint.get("required_rows", []))
    locked_set = set(_as_name_list(locked))
    names = jac.variable_names

    term_cols = [c for c in terms if c in jac.pattern.col_index and c not in locked_set]
    explicit_value = None
    for key in ("rows", "member_rows", "row_ids", "covered_rows", "observation_rows"):
        if constraint.get(key) is not None:
            explicit_value = constraint[key]
            break
    explicit_rows = _as_name_list(explicit_value)
    usable = set(jac.usable_rows(active_columns=[c for c in names if c not in locked_set]))

    if explicit_rows:
        member_rows = [r for r in explicit_rows if r in jac.row_ids]
    else:
        member_rows = []
        for rid in jac.row_ids:
            support = set(jac.pattern.row_support.get(rid, ()))
            if support.intersection(term_cols) and rid in usable:
                member_rows.append(rid)
        # Required rows are members even if inference missed an explicit key.
        for rid in required:
            if rid in jac.row_ids and rid not in member_rows:
                member_rows.append(rid)

    required_present = [r for r in required if r in usable]
    missing_required = [r for r in required if r not in usable]
    available_rows = [r for r in member_rows if r in usable]

    # Conservative rank: constraint-term columns are the declared impact
    # columns.  Also report the rank over all unlocked columns touched by the
    # available rows for auditability.
    J_terms = jac.to_dense(rows=available_rows, columns=term_cols, missing=np.nan)
    if J_terms.size and not np.any(np.isnan(J_terms)):
        sv_terms = np.linalg.svd(J_terms, compute_uv=False)
        rank_terms = int(np.count_nonzero(sv_terms > singular_tol))
    else:
        sv_terms = np.asarray([])
        rank_terms = 0

    touched_cols = list(
        dict.fromkeys(
            c
            for r in available_rows
            for c in jac.pattern.row_support.get(r, ())
            if c in names and c not in locked_set
        )
    )
    J_touched = jac.to_dense(rows=available_rows, columns=touched_cols, missing=np.nan)
    if J_touched.size and not np.any(np.isnan(J_touched)):
        sv_touched = np.linalg.svd(J_touched, compute_uv=False)
        rank_touched = int(np.count_nonzero(sv_touched > singular_tol))
    else:
        sv_touched = np.asarray([])
        rank_touched = 0

    min_rank = int(constraint.get("min_rank", 0))
    coverage_ok = not missing_required
    rank_ok = rank_terms >= min_rank
    return {
        "name": name,
        "terms": terms,
        "term_columns_unlocked": term_cols,
        "required_rows": required,
        "required_rows_present": required_present,
        "missing_required_rows": missing_required,
        "available_rows": available_rows,
        "rank": rank_terms,
        "rank_on_terms": rank_terms,
        "rank_on_touched_unlocked_columns": rank_touched,
        "minimum_rank": min_rank,
        "min_rank": min_rank,
        "singular_values_on_terms": _jsonable(sv_terms),
        "singular_value_tolerance": singular_tol,
        "coverage_ok": coverage_ok,
        "required_rows_coverage": coverage_ok,
        "rank_ok": rank_ok,
        "usable": coverage_ok and rank_ok,
    }


class Corrector:
    """Weighted, scaled, bounded correction using only verified sparse rows."""

    def __init__(
        self,
        data: Mapping[str, Any],
        *,
        control_penalty: float = 1.0,
        armijo_fraction: float = 0.1,
        cost_atol: float = 1e-10,
        prediction_rtol: float = 1e-5,
        max_line_search_steps: int = 6,
        singular_tol: float = RANK_SINGULAR_TOL,
        invalid_constraint_policy: str = "reject",
    ):
        self.data = data
        self.variables = normalize_variables(data)
        self.names = [v["name"] for v in self.variables]
        self.initial = {v["name"]: v["initial"] for v in self.variables}
        self.lower = {v["name"]: v["lower"] for v in self.variables}
        self.upper = {v["name"]: v["upper"] for v in self.variables}
        self.scales = {k: float(v) for k, v in (data.get("control_scale") or {}).items()}
        self.control_penalty = float(control_penalty)
        self.armijo_fraction = float(armijo_fraction)
        self.cost_atol = float(cost_atol)
        self.prediction_rtol = float(prediction_rtol)
        self.max_line_search_steps = int(max_line_search_steps)
        self.singular_tol = singular_tol
        self.invalid_constraint_policy = invalid_constraint_policy

    def _scale_vector(self, names: Sequence[str]) -> np.ndarray:
        scales = []
        for name in names:
            s = float(self.scales.get(name, 1.0))
            if not math.isfinite(s) or s <= 0:
                raise ValueError(f"control_scale for {name!r} must be positive")
            scales.append(s)
        return np.asarray(scales, dtype=float)

    def constraint_reports(
        self, jac: SparseJacobian, locked: Sequence[str]
    ) -> list[dict[str, Any]]:
        return [
            constraint_support_report(
                jac,
                c,
                locked=locked,
                singular_tol=self.singular_tol,
            )
            for c in self.data.get("constraints", [])
        ]

    def solve_candidate(
        self,
        jac: SparseJacobian,
        *,
        locked: Sequence[str] = (),
    ) -> dict[str, Any]:
        locked_set = set(_as_name_list(locked))
        names = jac.variable_names
        n = len(names)
        x = np.asarray([jac.state.get(c, self.initial.get(c, 0.0)) for c in names], dtype=float)
        lo = np.asarray([self.lower.get(c, -np.inf) for c in names], dtype=float)
        hi = np.asarray([self.upper.get(c, np.inf) for c in names], dtype=float)
        # Materialize finite bounds for the active-set implementation.  The
        # exchange data in this task always supplies finite ranges.
        big = 1e12
        lo = np.where(np.isfinite(lo), lo, -big)
        hi = np.where(np.isfinite(hi), hi, big)
        scales = self._scale_vector(names)

        active_columns = [c for c in names if c not in locked_set]
        usable_rows = jac.usable_rows(active_columns=active_columns)
        row_specs = {str(r.get("id")): r for r in normalize_rows(self.data)}
        obs = np.asarray([float(row_specs[r].get("observed", 0.0)) for r in usable_rows])
        weights = np.asarray([float(row_specs[r].get("weight", 1.0)) for r in usable_rows])
        y0 = np.asarray([jac.baseline[r][0] for r in usable_rows])
        innov = obs - y0  # desired linear change

        J = jac.to_dense(rows=usable_rows, columns=names, missing=np.nan)
        # Locked columns are fixed at zero increment; missing derivatives there
        # cannot affect this candidate.
        for j, c in enumerate(names):
            if c in locked_set:
                J[:, j] = np.where(np.isnan(J[:, j]), 0.0, J[:, j])
        if np.isnan(J).any():
            bad = []
            for i, r in enumerate(usable_rows):
                for j, c in enumerate(names):
                    if np.isnan(J[i, j]):
                        bad.append((r, c))
            return {
                "converged": False,
                "increment": {c: 0.0 for c in names},
                "error": "missing verified derivatives in usable rows",
                "missing": bad,
                "usable_rows": usable_rows,
            }

        W = np.diag(weights)
        B = J * scales[None, :]
        H = B.T @ W @ B + self.control_penalty * np.eye(n)
        g = -B.T @ W @ innov

        zlo = (lo - x) / scales
        zhi = (hi - x) / scales
        for j, c in enumerate(names):
            if c in locked_set:
                zlo[j] = zhi[j] = 0.0

        A_rows = []
        for con in self.data.get("constraints", []):
            report = constraint_support_report(jac, con, locked=locked, singular_tol=self.singular_tol)
            if not report["usable"]:
                if self.invalid_constraint_policy == "reject":
                    return {
                        "converged": False,
                        "increment": {c: 0.0 for c in names},
                        "error": f"constraint group {report['name']} failed coverage/rank requirements",
                        "constraint_report": report,
                        "usable_rows": usable_rows,
                    }
                # Explicit opt-in diagnostic policy only.  The default safe
                # policy rejects before calling the solver.
                continue
            row = np.zeros(n)
            for c, coef in (con.get("terms") or {}).items():
                if c in jac.pattern.col_index:
                    row[jac.pattern.col_index[c]] = float(coef) * scales[jac.pattern.col_index[c]]
            A_rows.append(row)
        A = np.asarray(A_rows, dtype=float).reshape(-1, n) if A_rows else None

        qp = solve_bounded_equality_qp(H, g, zlo, zhi, A)
        z = qp["z"]
        d = scales * z
        for j, c in enumerate(names):
            if c in locked_set or abs(d[j]) < 1e-11:
                d[j] = 0.0
        increment = {c: float(d[j]) for j, c in enumerate(names)}
        scaled_increment = {c: float(z[j]) for j, c in enumerate(names)}

        active_bounds = []
        for j, kind in qp.get("active_bounds", {}).items():
            if abs(d[j]) > 1e-10 or names[j] in locked_set:
                active_bounds.append({"column": names[j], "side": kind, "increment": float(d[j])})
        return {
            "converged": bool(qp["converged"]),
            "qp_iterations": qp["iterations"],
            "increment": increment,
            "scaled_increment": scaled_increment,
            "usable_rows": usable_rows,
            "active_bounds": active_bounds,
            "H_diagonal": _jsonable(np.diag(H)),
            "innovation_norm": float(np.linalg.norm(innov)),
        }

    def objective_parts(
        self,
        values: Mapping[str, tuple[float, Any]],
        increment: Mapping[str, float],
        rows: Sequence[str],
    ) -> dict[str, float]:
        row_specs = {str(r.get("id")): r for r in normalize_rows(self.data)}
        obs_cost = 0.0
        residuals: dict[str, float] = {}
        for rid in rows:
            spec = row_specs[rid]
            observed = float(spec.get("observed", 0.0))
            weight = float(spec.get("weight", 1.0))
            model_value = float(values[rid][0])
            residual = model_value - observed
            residuals[rid] = residual
            obs_cost += weight * residual * residual
        control_cost = 0.0
        for c, dv in increment.items():
            s = float(self.scales.get(c, 1.0))
            if s > 0:
                control_cost += self.control_penalty * (float(dv) / s) ** 2
        return {
            "observation_cost": float(obs_cost),
            "control_cost": float(control_cost),
            "total_cost": float(obs_cost + control_cost),
            "max_abs_residual": float(max((abs(v) for v in residuals.values()), default=0.0)),
        }

    def correct(
        self,
        jac: SparseJacobian,
        *,
        locked: Sequence[str] = (),
        trial: Callable[..., Any] | TrialInterface | None = None,
        ledger: EvaluationLedger | None = None,
        budget: int | float | None = None,
        validate: bool = True,
        current: Mapping[str, float] | None = None,
        constraint_reports: Sequence[Mapping[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Solve the constrained QP and, by default, callback-verify the step."""
        solution = self.solve_candidate(jac, locked=locked)
        if not solution.get("converged", False) or solution.get("error"):
            return {
                "accepted": False,
                "returned_to_current": True,
                "increment": {c: 0.0 for c in jac.variable_names},
                "reasons": [solution.get("error", "QP did not converge")],
                "solution": solution,
            }
        if not validate or trial is None:
            return {"accepted": True, "callback_validated": False, **solution}

        ledger = ledger or EvaluationLedger(budget)
        runner = CloudAssimilator(
            self.data,
            trial,
            control_penalty=self.control_penalty,
            armijo_fraction=self.armijo_fraction,
            invalid_constraint_policy=self.invalid_constraint_policy,
        )
        reports = list(constraint_reports or self.constraint_reports(jac, locked))
        return runner._validate_and_apply(
            jac=jac,
            solution=solution,
            ledger=ledger,
            locked=locked,
            constraint_reports=reports,
            current=current or jac.state,
        )


class CloudAssimilator:
    """End-to-end sparse Jacobian request -> verified corrected state."""

    def __init__(
        self,
        data: str | Path | Mapping[str, Any],
        trial: Callable[..., Any] | TrialInterface | None = None,
        *,
        control_penalty: float = 1.0,
        invalid_constraint_policy: str = "reject",
        armijo_fraction: float = 0.1,
        fd_rtol: float = DEFAULT_FD_RTOL,
        fd_atol: float = DEFAULT_FD_ATOL,
        tolerance: float | Mapping[str, float] | None = None,
        parameter_format: str = "auto",
    ):
        if tolerance is not None:
            if isinstance(tolerance, Mapping):
                fd_rtol = tolerance.get("rtol", tolerance.get("relative", fd_rtol))
                fd_atol = tolerance.get("atol", tolerance.get("absolute", fd_atol))
            else:
                fd_rtol = float(tolerance)
                fd_atol = float(tolerance)
        self.data = load_exchange(data)
        self.variables = normalize_variables(self.data)
        self.names = [v["name"] for v in self.variables]
        self.initial = {v["name"]: v["initial"] for v in self.variables}
        self.pattern = SupportPattern.from_exchange(self.data)
        if trial is None:
            try:
                from physics import outcomes as physics_outcomes  # type: ignore

                trial = physics_outcomes
            except Exception:  # pragma: no cover - alternate layout
                try:
                    from .physics import outcomes as physics_outcomes  # type: ignore

                    trial = physics_outcomes
                except Exception as exc:
                    raise AssimilatorError("a trial callback is required") from exc
        if isinstance(trial, TrialInterface):
            self.trial = trial
        else:
            self.trial = TrialInterface(
                trial,
                normalize_rows(self.data),
                parameter_format=parameter_format,
            )
        self.corrector = Corrector(
            self.data,
            control_penalty=control_penalty,
            armijo_fraction=armijo_fraction,
            invalid_constraint_policy=invalid_constraint_policy,
        )
        self.fd_rtol = fd_rtol
        self.fd_atol = fd_atol

    def run_request(
        self,
        request: Mapping[str, Any] | None = None,
        *,
        state: Mapping[str, float] | None = None,
        baseline: Mapping[str, tuple[float, Any]] | None = None,
        budget: int | float | None = None,
        step: float | None = None,
        locked: Sequence[str] | None = None,
        priority: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        req = dict(request or {})
        budget = req.get("budget", budget)
        step = float(req.get("step", step if step is not None else 0.01))
        locked = _as_name_list(req.get("locked", locked or []))
        priority = _as_name_list(req.get("priority", priority or []))
        current = dict(self.initial)
        if state is not None:
            current.update({k: float(v) for k, v in state.items()})
        elif isinstance(req.get("state"), Mapping):
            current.update({k: float(v) for k, v in req["state"].items()})
        elif isinstance(req.get("values"), Mapping):
            current.update({k: float(v) for k, v in req["values"].items()})

        ledger = EvaluationLedger(budget)
        fd_rtol, fd_atol = self.fd_rtol, self.fd_atol
        request_tolerance = req.get("tolerance", req.get("fd_tolerance"))
        if isinstance(request_tolerance, Mapping):
            fd_rtol = request_tolerance.get("rtol", request_tolerance.get("relative", fd_rtol))
            fd_atol = request_tolerance.get("atol", request_tolerance.get("absolute", fd_atol))
        elif request_tolerance is not None:
            fd_rtol = fd_atol = float(request_tolerance)
        builder = SparseJacobianBuilder(
            self.pattern,
            self.trial,
            lower={v["name"]: v["lower"] for v in self.variables},
            upper={v["name"]: v["upper"] for v in self.variables},
            ledger=ledger,
            step=step,
            fd_rtol=fd_rtol,
            fd_atol=fd_atol,
        )
        locked_set = set(locked)
        unlocked = [c for c in self.pattern.variable_names if c not in locked_set]
        locked_known = [c for c in locked if c in self.pattern.col_index]
        jac = builder.build(
            current,
            baseline=baseline,
            priority=priority,
            columns=unlocked,
            active_columns=unlocked,
            extra_columns=locked_known,
            verify=True,
            # Always preserve at least one callback for candidate validation.
            crosscheck_reserve=1,
        )

        constraint_reports = self.corrector.constraint_reports(jac, locked)
        invalid_constraints = [r for r in constraint_reports if not r["usable"]]
        rejection_reasons: list[str] = []
        for rep in invalid_constraints:
            if rep["missing_required_rows"]:
                rejection_reasons.append(
                    f"constraint {rep['name']} loses required rows {rep['missing_required_rows']}"
                )
            if not rep["rank_ok"]:
                rejection_reasons.append(
                    f"constraint {rep['name']} rank {rep['rank_on_terms']} < min_rank {rep['minimum_rank']}"
                )

        zero_increment = {c: 0.0 for c in self.pattern.variable_names}
        correction: dict[str, Any]
        solution: dict[str, Any] | None = None
        if invalid_constraints and self.corrector.invalid_constraint_policy == "reject":
            correction = {
                "accepted": False,
                "returned_to_current": True,
                "increment": zero_increment,
                "state": dict(current),
                "alpha": 0.0,
                "reasons": rejection_reasons,
                "line_search": [],
                "effective_support": {
                    "format": "sparse_verified_rows/v1",
                    "rows": [],
                    "pairs": [],
                    "constraints": [],
                    "note": "No increment accepted because conservation coverage/rank failed.",
                },
                "evaluated_but_rejected_support": self._support_payload(jac, [], constraint_reports, locked),
                "jacobian_valid_for_next_iteration": True,
                "requires_jacobian_rebuild": False,
            }
        else:
            solution = self.corrector.solve_candidate(jac, locked=locked)
            if not solution.get("converged", False) or solution.get("error"):
                reason = solution.get("error", "bound/equality QP did not converge")
                correction = {
                    "accepted": False,
                    "returned_to_current": True,
                    "increment": zero_increment,
                    "state": dict(current),
                    "alpha": 0.0,
                    "reasons": [reason],
                    "line_search": [],
                    "solution": _jsonable(solution),
                    "effective_support": {"rows": [], "pairs": [], "constraints": []},
                    "jacobian_valid_for_next_iteration": True,
                    "requires_jacobian_rebuild": False,
                }
                rejection_reasons.append(str(reason))
            else:
                correction = self._validate_and_apply(
                    jac=jac,
                    solution=solution,
                    ledger=ledger,
                    locked=locked,
                    constraint_reports=constraint_reports,
                    current=current,
                )

        jacobian_rejection_reasons: list[str] = []
        for rid, status in jac.row_status.items():
            if status.get("status") != VERIFIED:
                missing = status.get("missing_active_support", [])
                detail = ", ".join(f"{col}:{status.get('reasons', {}).get(col, 'unavailable')}" for col in missing)
                jacobian_rejection_reasons.append(f"row {rid} is not verified ({detail})")
        if ledger.budget is not None and ledger.remaining == 0 and jacobian_rejection_reasons:
            jacobian_rejection_reasons.append("evaluation budget exhausted before all evidence was resolved")

        all_rejection_reasons = list(
            dict.fromkeys(
                rejection_reasons
                + list(correction.get("reasons", []))
                + jacobian_rejection_reasons
            )
        )
        report = {
            "schema": SCHEMA_VERSION,
            "request": _jsonable(req),
            "initial_state": dict(current),
            "locked": locked,
            "priority": priority,
            "jacobian": jac.to_dict(),
            "jacobian_rejection_reasons": jacobian_rejection_reasons,
            "constraints": constraint_reports,
            "correction": correction,
            "evaluation_ledger": ledger.to_dict(),
            "rejection_reasons": all_rejection_reasons,
        }
        report["effective_support"] = correction.get("effective_support", {})
        report["evaluation_summary"] = ledger.summary()
        return report

    def _support_payload(
        self,
        jac: SparseJacobian,
        used_rows: Sequence[str],
        constraint_reports: Sequence[Mapping[str, Any]],
        locked: Sequence[str],
        *,
        enforced_constraints: Sequence[str] | None = None,
        alpha: float | None = None,
        active_bounds: Sequence[Mapping[str, Any]] | None = None,
    ) -> dict[str, Any]:
        used = list(used_rows)
        pairs: list[dict[str, Any]] = []
        locked_set = set(_as_name_list(locked))
        for rid in used:
            for col in jac.pattern.row_support.get(rid, ()):
                ev = jac.evidence.get((rid, col))
                if not ev or ev.get("status") != VERIFIED:
                    continue
                if col in locked_set:
                    # Locked derivative may be evidence but does not enter the
                    # increment because its increment is exactly zero.
                    role = "locked_evidence_not_used_in_increment"
                else:
                    role = "used"
                pairs.append(
                    {
                        "row": rid,
                        "column": col,
                        "value": ev.get("value"),
                        "side": ev.get("side"),
                        "step": ev.get("step"),
                        "evaluation_index": ev.get("evaluation_index"),
                        "cross_check": ev.get("cross_check"),
                        "error_estimate": ev.get("error_estimate"),
                        "role": role,
                    }
                )
        enforced = set(enforced_constraints or [])
        constraints = [
            {
                "name": r.get("name"),
                "rank_on_terms": r.get("rank_on_terms"),
                "minimum_rank": r.get("minimum_rank"),
                "required_rows_present": r.get("required_rows_present"),
                "available_rows": r.get("available_rows"),
                "enforced": (r.get("name") in enforced) if enforced else bool(r.get("usable")),
            }
            for r in constraint_reports
        ]
        return {
            "format": "sparse_verified_rows/v1",
            "rows": used,
            "used_rows": used,
            "effective_rows": used,
            "pair_count": len([p for p in pairs if p["role"] == "used"]),
            "pairs": pairs,
            "evidence": pairs,
            "constraints": constraints,
            "locked": _as_name_list(locked),
            "locked_columns": _as_name_list(locked),
            "active_bounds": list(active_bounds or []),
            "accepted_alpha": alpha,
        }

    def _validate_and_apply(
        self,
        *,
        jac: SparseJacobian,
        solution: Mapping[str, Any],
        ledger: EvaluationLedger,
        locked: Sequence[str],
        constraint_reports: Sequence[Mapping[str, Any]],
        current: Mapping[str, float],
    ) -> dict[str, Any]:
        full_increment = dict(solution["increment"])
        used_rows = list(solution["usable_rows"])
        active_constraint_names = [
            r["name"]
            for r in constraint_reports
            if r["usable"]
            and (
                self.corrector.invalid_constraint_policy != "reject"
                or True  # run_request only calls this when all groups are usable
            )
        ]
        support = self._support_payload(
            jac,
            used_rows,
            constraint_reports,
            locked,
            enforced_constraints=active_constraint_names,
            active_bounds=solution.get("active_bounds", []),
        )
        zero = {c: 0.0 for c in jac.variable_names}
        max_inc = max(abs(v) for v in full_increment.values()) if full_increment else 0.0
        if max_inc <= 1e-12:
            parts = self.corrector.objective_parts(jac.baseline, zero, used_rows)
            return {
                "accepted": True,
                "returned_to_current": True,
                "increment": zero,
                "state": dict(current),
                "alpha": 0.0,
                "reasons": [],
                "line_search": [],
                "cost": parts,
                "solver_support": support,
                "effective_support": {
                    **support,
                    "accepted_alpha": 0.0,
                    "note": "QP candidate is zero; listed sparse support was used in the optimality check.",
                },
                "jacobian_valid_for_next_iteration": True,
                "requires_jacobian_rebuild": False,
            }

        if not ledger.can_spend(1):
            return {
                "accepted": False,
                "returned_to_current": True,
                "increment": zero,
                "state": dict(current),
                "alpha": 0.0,
                "reasons": ["budget_exhausted_before_candidate_validation"],
                "line_search": [],
                "candidate_increment": _jsonable(full_increment),
                "solver_support": support,
                "effective_support": {
                    "rows": [],
                    "pairs": [],
                    "constraints": [],
                    "note": "Computed candidate was not callback-verified.",
                },
                "jacobian_valid_for_next_iteration": True,
                "requires_jacobian_rebuild": False,
            }

        base_cost = self.corrector.objective_parts(jac.baseline, zero, used_rows)
        J = jac.to_dense(rows=used_rows, columns=jac.variable_names, missing=0.0)
        # Missing locked entries were set to zero in the QP; for prediction use
        # structural zeros outside support and zero locked increments.
        y0 = np.asarray([jac.baseline[r][0] for r in used_rows])
        line_search: list[dict[str, Any]] = []
        alphas = [0.5**k for k in range(max(1, self.corrector.max_line_search_steps))]
        last_budget_reason: str | None = None

        for step_no, alpha in enumerate(alphas):
            inc = {c: float(alpha * full_increment.get(c, 0.0)) for c in jac.variable_names}
            for c in locked:
                inc[c] = 0.0
            candidate_state = {c: float(current.get(c, jac.state.get(c, 0.0))) + inc[c] for c in jac.variable_names}
            # Hard feasibility audit.
            bound_violations = []
            for v in self.variables:
                val = candidate_state[v["name"]]
                if val < v["lower"] - 1e-8 or val > v["upper"] + 1e-8:
                    bound_violations.append(v["name"])
            constraint_residuals = {}
            for con in self.data.get("constraints", []):
                val = sum(float(coef) * inc.get(c, 0.0) for c, coef in (con.get("terms") or {}).items())
                constraint_residuals[con.get("name", "constraint")] = val
            if bound_violations or any(abs(v) > 1e-8 for v in constraint_residuals.values()):
                line_search.append(
                    {
                        "alpha": alpha,
                        "accepted": False,
                        "reason": "hard_bound_or_constraint_violation",
                        "bound_violations": bound_violations,
                        "constraint_residuals": constraint_residuals,
                    }
                )
                continue
            if not ledger.can_spend(1):
                last_budget_reason = "budget_exhausted_during_line_search"
                break
            kind = "candidate_validation" if step_no == 0 else "line_search"
            rec = ledger.record(
                kind=kind,
                state=candidate_state,
                delta=inc,
                columns=[c for c, v in inc.items() if abs(v) > 0],
                group=f"correction-alpha-{alpha:g}",
                note="original physics callback verification",
            )
            try:
                raw = self.trial(candidate_state, self.pattern.row_ids)
            except Exception as exc:
                rec["error"] = f"{type(exc).__name__}: {exc}"
                line_search.append({"alpha": alpha, "accepted": False, "reason": "callback_error", "error": str(exc)})
                continue
            rec["result_summary"] = {rid: {"value": v, "branch": b} for rid, (v, b) in raw.items()}

            branch_changes = []
            for rid in self.pattern.row_ids:
                if rid in raw and rid in jac.baseline and raw[rid][1] != jac.baseline[rid][1]:
                    branch_changes.append(
                        {"row": rid, "baseline_branch": jac.baseline[rid][1], "candidate_branch": raw[rid][1]}
                    )
            predicted_values = y0 + alpha * (J @ np.asarray([full_increment[c] for c in jac.variable_names]))
            predicted_map = {
                rid: (float(predicted_values[i]), jac.baseline[rid][1]) for i, rid in enumerate(used_rows)
            }
            predicted_cost = self.corrector.objective_parts(predicted_map, inc, used_rows)
            actual_cost = self.corrector.objective_parts(raw, inc, used_rows)
            linear_error = 0.0
            for i, rid in enumerate(used_rows):
                if rid in raw:
                    linear_error = max(linear_error, abs(raw[rid][0] - predicted_values[i]))
            pred_reduction = base_cost["total_cost"] - predicted_cost["total_cost"]
            actual_reduction = base_cost["total_cost"] - actual_cost["total_cost"]
            ratio = actual_reduction / pred_reduction if abs(pred_reduction) > self.corrector.cost_atol else None
            tolerance = self.fd_atol + self.fd_rtol * max(1.0, float(np.max(np.abs(predicted_values))))
            improvement_ok = (
                actual_cost["total_cost"] <= base_cost["total_cost"] + self.corrector.cost_atol
                and (
                    pred_reduction <= 10.0 * self.corrector.cost_atol
                    or actual_reduction
                    >= self.corrector.armijo_fraction * pred_reduction - self.corrector.cost_atol
                )
            )
            record = {
                "alpha": alpha,
                "accepted": False,
                "evaluation_index": rec["index"],
                "branch_changes": branch_changes,
                "base_cost": base_cost,
                "predicted_cost": predicted_cost,
                "actual_cost": actual_cost,
                "predicted_reduction": pred_reduction,
                "actual_reduction": actual_reduction,
                "reduction_ratio": ratio,
                "linearization_error": linear_error,
                "linearization_tolerance": tolerance,
                "constraint_residuals": constraint_residuals,
            }
            if branch_changes:
                record["reason"] = "branch_crossed"
            elif not improvement_ok:
                record["reason"] = "predicted_improvement_not_realized"
            elif linear_error > max(tolerance, 100.0 * self.fd_atol):
                # A large direct mismatch is treated as stale linearization even
                # if scalar cost happens to improve.
                record["reason"] = "linearization_mismatch"
            else:
                record["accepted"] = True
                record["reason"] = "accepted"
                line_search.append(record)
                accepted_support = dict(support)
                accepted_support["accepted_alpha"] = alpha
                return {
                    "accepted": True,
                    "returned_to_current": False,
                    "increment": inc,
                    "state": candidate_state,
                    "alpha": alpha,
                    "reasons": [],
                    "line_search": line_search,
                    "cost": actual_cost,
                    "base_cost": base_cost,
                    "solver_support": support,
                    "effective_support": accepted_support,
                    "jacobian_valid_for_next_iteration": False,
                    "requires_jacobian_rebuild": True,
                    "next_jacobian": None,
                }
            line_search.append(record)

        reasons = ["all_line_search_steps_rejected"]
        if last_budget_reason:
            reasons.append(last_budget_reason)
        return {
            "accepted": False,
            "returned_to_current": True,
            "increment": zero,
            "state": dict(current),
            "alpha": 0.0,
            "reasons": reasons,
            "line_search": line_search,
            "candidate_increment": _jsonable(full_increment),
            "base_cost": base_cost,
            "solver_support": support,
            "effective_support": {
                "rows": [],
                "pairs": [],
                "constraints": [],
                "note": "Candidate was not accepted; current verified state retained.",
            },
            # A rejected callback validation means the old linearization must
            # not be carried into another iteration.  The state has safely
            # returned to current, but the next iteration should rebuild.
            "jacobian_valid_for_next_iteration": False,
            "requires_jacobian_rebuild": True,
            "next_jacobian": None,
        }


def run_request(
    data: str | Path | Mapping[str, Any],
    request: Mapping[str, Any] | None = None,
    trial: Callable[..., Any] | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Convenience functional entry point."""
    return CloudAssimilator(data, trial=trial, **kwargs).run_request(request)


# ---------------------------------------------------------------------------
# Compatibility aliases: downstream tests/examples may use domain-language
# names.  The implementations above remain the canonical API.
# ---------------------------------------------------------------------------
Assimilator = CloudAssimilator
CloudMicrophysicsAssimilator = CloudAssimilator
CloudAssimilator.assimilate = CloudAssimilator.run_request
CloudAssimilator.assimilate_request = CloudAssimilator.run_request
CloudAssimilator.run = CloudAssimilator.run_request
CloudAssimilator.correct_request = CloudAssimilator.run_request
SparseDifferenceJacobian = SparseJacobian
SparseFiniteDifferenceJacobian = SparseJacobian
BranchSafeJacobianBuilder = SparseJacobianBuilder
FiniteDifferenceJacobianBuilder = SparseJacobianBuilder
SparseJacobianBuilder.compute = SparseJacobianBuilder.build
SparseJacobianBuilder.differences = SparseJacobianBuilder.build
IncrementCorrector = Corrector
ConstrainedCorrector = Corrector


def build_jacobian(
    data: Mapping[str, Any] | SupportPattern,
    trial: Callable[..., Any] | None = None,
    state: Mapping[str, float] | None = None,
    **kwargs: Any,
) -> SparseJacobian:
    """Functional wrapper around :class:`SparseJacobianBuilder`."""
    if isinstance(data, SupportPattern):
        pattern = data
        exchange: Mapping[str, Any] = {}
        variables = kwargs.pop("variables", None)
        lower = kwargs.pop("lower", None)
        upper = kwargs.pop("upper", None)
        if variables is not None:
            vars_norm = normalize_variables({"variables": variables})
            lower = {v["name"]: v["lower"] for v in vars_norm} if lower is None else lower
            upper = {v["name"]: v["upper"] for v in vars_norm} if upper is None else upper
    else:
        exchange = load_exchange(data)
        pattern = SupportPattern.from_exchange(exchange)
        vars_norm = normalize_variables(exchange)
        lower = {v["name"]: v["lower"] for v in vars_norm}
        upper = {v["name"]: v["upper"] for v in vars_norm}
    if trial is None:
        asm = CloudAssimilator(exchange or {"rows": pattern.row_specs, "variables": []})
        trial = asm.trial
    ledger = kwargs.pop("ledger", None) or EvaluationLedger(kwargs.pop("budget", None))
    current = {c: 0.0 for c in pattern.variable_names}
    if not isinstance(data, SupportPattern):
        current.update({v["name"]: v["initial"] for v in vars_norm})
    if state:
        current.update(state)
    builder = SparseJacobianBuilder(
        pattern,
        trial,
        lower=lower,
        upper=upper,
        ledger=ledger,
        **kwargs,
    )
    return builder.build(current)


def correct_increment(
    data: Mapping[str, Any],
    jacobian: SparseJacobian,
    *,
    locked: Sequence[str] = (),
    trial: Callable[..., Any] | TrialInterface | None = None,
    ledger: EvaluationLedger | None = None,
    validate: bool = True,
    **kwargs: Any,
) -> dict[str, Any]:
    """Solve and optionally callback-validate a correction from a sparse J."""
    asm = CloudAssimilator(data, trial=trial, **{k: v for k, v in kwargs.items() if k in {"control_penalty", "armijo_fraction", "invalid_constraint_policy", "fd_rtol", "fd_atol"}})
    ledger = ledger or EvaluationLedger((kwargs.get("budget") if "budget" in kwargs else None))
    reports = asm.corrector.constraint_reports(jacobian, locked)
    if any(not r["usable"] for r in reports) and asm.corrector.invalid_constraint_policy == "reject":
        return {
            "accepted": False,
            "returned_to_current": True,
            "increment": {c: 0.0 for c in jacobian.variable_names},
            "constraints": reports,
            "reasons": [
                f"constraint {r['name']} unusable" for r in reports if not r["usable"]
            ],
        }
    sol = asm.corrector.solve_candidate(jacobian, locked=locked)
    if not validate or trial is None:
        return {"accepted": sol.get("converged", False), "solution": sol, "constraints": reports}
    return asm._validate_and_apply(
        jac=jacobian,
        solution=sol,
        ledger=ledger,
        locked=locked,
        constraint_reports=reports,
        current=jacobian.state,
    )


def main(argv: Sequence[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Run sparse branch-safe cloud assimilation requests")
    parser.add_argument("data", nargs="?", default=None, help="exchange JSON path")
    parser.add_argument("--input", dest="input_path", default=None, help="exchange JSON path")
    parser.add_argument("--request-index", "--request", dest="request_index", type=int, default=None)
    parser.add_argument("--budget", type=float, default=None, help="override request budget")
    parser.add_argument("--output", default=None, help="write JSON report to this path")
    args = parser.parse_args(argv)

    source = load_exchange(args.input_path or args.data or "data/exchange.json")
    asm = CloudAssimilator(source)
    requests = source.get("requests", [{}])
    if args.request_index is not None:
        requests = [requests[args.request_index]]
    reports = []
    for req in requests:
        req = dict(req)
        if args.budget is not None:
            req["budget"] = args.budget
        reports.append(asm.run_request(req))
    payload = _jsonable(reports[0] if len(reports) == 1 else {"reports": reports})
    text = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=False)
    if args.output:
        Path(args.output).write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
