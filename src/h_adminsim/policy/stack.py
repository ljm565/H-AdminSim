import os
import math
import hashlib
from dataclasses import replace
from typing import Any, Optional, Sequence, Iterable, Union

from h_adminsim.utils import colorstr
from h_adminsim.policy.base import Policy, Decision
from h_adminsim.registry.errors import PolicyError, PolicyCompositionError, PolicyRequirementError
from h_adminsim.registry.policy import (
    POLICY_HOOKS,
    POLICY_ACTIONS,
    POLICY_VISIT_HOOKS,
    POLICY_BUILTIN_METRIC_IDS,
    POLICY_METRIC_VALUE_TYPES,
    POLICY_METRIC_RESERVED_IDS,
    POLICY_SUPPORTED_OBJECTIVES,
    POLICY_RESERVED_RECORD_KEYS,
    POLICY_FIRST_VISIT_OBJECTIVES,
    POLICY_FIRST_VISIT_METRIC_IDS,
    POLICY_FIRST_VISIT_HIDDEN_FIELDS,
    POLICY_REQUIRES_METRIC_PREFIX,
    POLICY_REQUIRES_PATIENT_PREFIX,
)
from h_adminsim.policy.metric import Metric
from h_adminsim.policy.evaluation import Evaluation
from h_adminsim.policy.context import RestrictContext, ReviewContext, FirstVisitReviewContext, _declared

# Objectives a review hook's decisions may book (the first one is the default of a decision without one)
_REVIEW_OBJECTIVES = {'follow_up_review': POLICY_SUPPORTED_OBJECTIVES, 'first_visit_review': POLICY_FIRST_VISIT_OBJECTIVES}
# The review hook and the built-in metrics of each visit type (user metrics of a visit type serve its review hook)
_REVIEW_HOOKS = {'follow_up_visit': 'follow_up_review', 'first_visit': 'first_visit_review'}
_BUILTIN_METRICS = {'follow_up_visit': POLICY_BUILTIN_METRIC_IDS, 'first_visit': POLICY_FIRST_VISIT_METRIC_IDS}



def _file_fingerprints(params: dict) -> dict:
    """
    Path and sha256 of every parameter that names an existing file (e.g. a negotiation prompt), so the run metadata
    tells exactly which file content a run used.

    Args:
        params (dict): A policy's, metric's or evaluation's parameters.

    Returns:
        dict: ``{param: {'path', 'sha256'}}`` (empty when no parameter names a file).
    """
    files = {}
    for key, value in params.items():
        if isinstance(value, str) and value and os.path.isfile(value):
            with open(value, 'rb') as f:
                files[key] = {'path': os.path.abspath(value), 'sha256': hashlib.sha256(f.read()).hexdigest()}
    return files



def _with_files(record: dict) -> dict:
    """
    A metadata record with the fingerprints of its parameter files added under ``files`` (left out when none).

    Args:
        record (dict): A `describe*` record holding ``params``.

    Returns:
        dict: The record.
    """
    files = _file_fingerprints(record['params'])
    return {**record, 'files': files} if files else record



class PolicyStack:
    """
    The policies of one run, in priority order, and the only object the simulation talks to.

    Several policies may serve the same hook:
        - ``follow_up_review`` / ``first_visit_review``: asked in priority order; the first policy that returns a
          `Decision` decides, and a policy returns None to abstain (pass the patient on to the next one). If every
          policy abstains, the patient keeps their preference.
        - ``follow_up_restrict``: every policy applies; the blocked pairs are combined (union), so order does not matter.

    User-defined metrics (`Metric`) are computed for each review of their visit type before its review policies are
    asked (follow-up: `follow_up_review`, first-visit: `first_visit_review`), and every such policy sees them in
    ``ctx.metrics``.

    Outputs are validated here, so a misbehaving policy fails loudly at the call that produced the bad value rather
    than deep inside scheduling.
    """
    def __init__(self,
                 policies: Sequence[Policy] = (),
                 metrics: Sequence[Metric] = (),
                 evaluations: Sequence[Evaluation] = ()):
        """
        Args:
            policies (Sequence[Policy], optional): The run's policies in priority order. A policy without an `id`
                                                   (built without the builder) gets its `name`. Defaults to ().
            metrics (Sequence[Metric], optional): User-defined negotiation metrics, computed in this order for the
                                                  reviews of each one's `visit_type`. A metric's `id` is its key in
                                                  ``ctx.metrics``. Defaults to ().
            evaluations (Sequence[Evaluation], optional): User-defined evaluations of the finished run (not used during
                                                          the simulation; see `run_evaluations`). Defaults to ().

        Raises:
            PolicyCompositionError: If two policies, metrics or evaluations share an id, or a metric id is a reserved name
                                    (a built-in metric or a record field the simulation owns).
            PolicyRequirementError: If a policy or metric requires a metric that is not computed for the reviews it
                                    serves (neither built-in for them nor listed; for a metric: listed before it).
        """
        self.policies = list(policies)
        self.metrics = list(metrics)
        self.evaluations = list(evaluations)
        for obj in self.policies + self.metrics + self.evaluations:
            if not obj.id:
                obj.id = obj.name     # built without the builder

        for kind, objs in (('policy', self.policies), ('metric', self.metrics), ('evaluation', self.evaluations)):
            ids = [o.id for o in objs]
            duplicated = sorted({i for i in ids if ids.count(i) > 1})
            if duplicated:
                raise PolicyCompositionError(colorstr("red", f"Duplicate {kind} ids {duplicated}; give each {kind} a unique `id`."))
        
        # Check whether metric ID duplicates with reserved keys
        reserved = sorted(m.id for m in self.metrics if m.id in POLICY_RESERVED_RECORD_KEYS | POLICY_METRIC_RESERVED_IDS)
        if reserved:
            raise PolicyCompositionError(colorstr("red", f"Metric ids {reserved} are reserved names (built-in metrics or record "
                                                         f"fields); choose other ids."))

        # Check that every required metric is computed for the review that reads it: a review of one visit type sees
        # that visit type's built-in metrics and user metrics (a metric: those listed before it)
        user = {vt: [m.id for m in self.metrics_of(vt)] for vt in _REVIEW_HOOKS}
        readers = [(m, _BUILTIN_METRICS[vt] | set(user[vt][:i])) for vt in _REVIEW_HOOKS for i, m in enumerate(self.metrics_of(vt))]
        for p in self.policies:
            visible = set()
            for vt, hook in _REVIEW_HOOKS.items():
                if p.implements(hook):
                    visible |= _BUILTIN_METRICS[vt] | set(user[vt])
            readers.append((p, visible))
        everything = set().union(*_BUILTIN_METRICS.values(), *map(set, user.values()))
        missing = []
        for obj, visible in readers:
            for m in sorted(_declared(obj, POLICY_REQUIRES_METRIC_PREFIX) - visible - {'preference'}):
                if isinstance(obj, Metric) and m in user[obj.visit_type]:
                    why = 'must be listed before it under `metrics:`'
                elif isinstance(obj, Metric) and m in everything:
                    why = f"is not computed for its `visit_type` ({obj.visit_type})"
                elif m in everything:
                    why = 'is not computed for the review hook(s) it implements'
                else:
                    why = 'is neither built-in nor listed under `metrics:`'
                missing.append(f"  - `{obj.id}` requires `metric.{m}`, which {why}")
        if missing:
            lines = '\n'.join(missing)
            raise PolicyRequirementError(colorstr("red", f"Required metrics are not computed:\n{lines}\n"
                                                         f"Built-in metrics: follow-up {sorted(POLICY_BUILTIN_METRIC_IDS)}, "
                                                         f"first-visit {sorted(POLICY_FIRST_VISIT_METRIC_IDS)} (and the user "
                                                         f"metrics of each visit type)."))

        self._by_hook = {hook: [p for p in self.policies if p.implements(hook)] for hook in POLICY_HOOKS}


    @property
    def follow_up_reviewers(self) -> list:
        """Policies serving `follow_up_review`, in priority order."""
        return list(self._by_hook['follow_up_review'])


    @property
    def follow_up_restrictors(self) -> list:
        """Policies serving `follow_up_restrict`, in priority order."""
        return list(self._by_hook['follow_up_restrict'])


    @property
    def first_visit_reviewers(self) -> list:
        """Policies serving `first_visit_review`, in priority order."""
        return list(self._by_hook['first_visit_review'])


    def metrics_of(self, visit_type: str) -> list:
        """
        The user-defined metrics of one visit type's reviews, in order.

        Args:
            visit_type (str): ``'follow_up_visit'`` or ``'first_visit'``.

        Returns:
            list: The metrics.
        """
        return [m for m in self.metrics if m.visit_type == visit_type]


    @property
    def follow_up_metrics(self) -> list:
        """User-defined metrics of the follow-up negotiations, in order."""
        return self.metrics_of('follow_up_visit')


    @property
    def first_visit_metrics(self) -> list:
        """User-defined metrics of the first-visit reviews, in order."""
        return self.metrics_of('first_visit')
    

    @property
    def required_patient_fields(self) -> dict:
        """
        Patient fields the policies and metrics declared in `requires`.

        Returns:
            dict: ``{field: [ids of the policies / metrics that require it]}``.
        """
        return self.patient_fields()


    def patient_fields(self, visit_type: Optional[str] = None) -> dict:
        """
        Patient fields declared in `requires` by the policies serving the hooks of one visit type (`POLICY_VISIT_HOOKS`)
        and its metrics, or by all of them.

        Args:
            visit_type (Optional[str], optional): ``'follow_up_visit'`` or ``'first_visit'``; None for every policy and
                                                  metric. Defaults to None.

        Returns:
            dict: ``{field: [ids of the policies / metrics that require it]}``.
        """
        if visit_type is None:
            readers = self.policies + self.metrics
        else:
            readers = [p for p in self.policies if any(p.implements(h) for h in POLICY_VISIT_HOOKS[visit_type])]
            readers += self.metrics_of(visit_type)
        required = {}
        for obj in readers:
            for f in sorted(_declared(obj, POLICY_REQUIRES_PATIENT_PREFIX)):
                required.setdefault(f, []).append(obj.id)
        return required


    def find(self, name: str) -> Optional[Policy]:
        """
        The highest-priority policy whose class `name` matches.

        Args:
            name (str): A policy class name (e.g. ``'result_gain'``, ``'capacity_protection'``).

        Returns:
            Optional[Policy]: The first matching policy in priority order, or None if none matches.
        """
        return next((p for p in self.policies if p.name == name), None)


    def follow_up_restrict_by_policy(self, ctx: RestrictContext) -> dict:
        """
        `(test_code, date)` pairs each `follow_up_restrict` policy blocks for the patient.

        Args:
            ctx (RestrictContext): Snapshot of the hospital state for the patient about to be scheduled.

        Raises:
            PolicyError: If a policy returns something other than `(test_code, date)` pairs.

        Returns:
            dict: ``{policy id: frozenset of pairs}``, one entry per `follow_up_restrict` policy in priority order.
        """
        blocked = {}
        for policy in self._by_hook['follow_up_restrict']:
            pairs = policy.follow_up_restrict(ctx.for_policy(policy))
            try:
                blocked[policy.id] = frozenset((str(code), str(date)) for code, date in (pairs or ()))
            except (TypeError, ValueError) as e:
                raise PolicyError(colorstr("red", f"Policy `{policy.id}`.follow_up_restrict must return (test_code, date) pairs: {e}")) from e
        return blocked


    def follow_up_restrict(self, ctx: RestrictContext) -> frozenset:
        """
        `(test_code, date)` pairs the patient may not book: the union over every `follow_up_restrict` policy.

        Args:
            ctx (RestrictContext): Snapshot of the hospital state for the patient about to be scheduled.

        Returns:
            frozenset: The blocked `(test_code, date)` pairs (empty without a `follow_up_restrict` policy).
        """
        return frozenset().union(*self.follow_up_restrict_by_policy(ctx).values())


    def follow_up_review(self, ctx: ReviewContext) -> Decision:
        """
        The decision of the first `follow_up_review` policy (in priority order) that does not abstain, validated and
        stamped with its id; ``'keep'`` with no `decided_by` when there is none or all abstain.

        Args:
            ctx (ReviewContext): Snapshot of the patient's proposed test schedule and its negotiation metrics.

        Returns:
            Decision: The decision, with `decided_by` set to the deciding policy's id.
        """
        return self._review('follow_up_review', ctx, metric_ids={m.id for m in self.follow_up_metrics})


    def first_visit_review(self, ctx: FirstVisitReviewContext) -> Decision:
        """
        The decision of the first `first_visit_review` policy (in priority order) that does not abstain, validated and
        stamped with its id; ``'keep'`` with no `decided_by` when there is none or all abstain.

        Args:
            ctx (FirstVisitReviewContext): Snapshot of the patient's proposed appointment against the earliest one.

        Returns:
            Decision: The decision, with `decided_by` set to the deciding policy's id.
        """
        return self._review('first_visit_review', ctx, metric_ids={m.id for m in self.first_visit_metrics})


    def _review(self, hook: str, ctx: Union[ReviewContext, FirstVisitReviewContext], metric_ids: Iterable[str] = frozenset()) -> Decision:
        """
        Ask the policies of a review hook in priority order until one decides.

        Args:
            hook (str): ``'follow_up_review'`` or ``'first_visit_review'``.
            ctx (Union[ReviewContext, FirstVisitReviewContext]): The hook's context.
            metric_ids (Iterable[str], optional): Ids of the user-defined metrics, which a record may not overwrite.
                                                  Defaults to frozenset().

        Returns:
            Decision: The decision with `decided_by` and its objective set; ``'keep'`` when every policy abstains.
        """
        for policy in self._by_hook[hook]:
            decision = getattr(policy, hook)(ctx.for_policy(policy))
            if decision is None:
                continue
            if isinstance(decision, Decision) and decision.action != 'keep' and decision.objective is None:
                decision = replace(decision, objective=_REVIEW_OBJECTIVES[hook][0])
            self._validate(decision, policy.id, hook, metric_ids=metric_ids)
            return replace(decision, decided_by=policy.id)
        return Decision.keep()


    def compute_metrics(self, ctx: ReviewContext) -> dict:
        """
        Values of the follow-up user-defined metrics for one negotiation, in order.

        Each metric sees the built-in metrics and the user metrics computed before it.

        Args:
            ctx (ReviewContext): The negotiation, with the built-in metrics in ``ctx.metrics``.

        Returns:
            dict: ``{metric id: value}`` (empty without metrics).
        """
        return self._compute(self.follow_up_metrics, ctx)


    def compute_first_visit_metrics(self, ctx: FirstVisitReviewContext) -> dict:
        """
        Values of the first-visit user-defined metrics for one review, in order.

        Each metric sees the built-in first-visit metrics and the user metrics computed before it.

        Args:
            ctx (FirstVisitReviewContext): The review, with the built-in metrics in ``ctx.metrics``.

        Returns:
            dict: ``{metric id: value}`` (empty without metrics).
        """
        return self._compute(self.first_visit_metrics, ctx)


    def _compute(self, metrics: list, ctx: Union[ReviewContext, FirstVisitReviewContext]) -> dict:
        """
        Values of some user-defined metrics for one review, each seeing those computed before it.

        Args:
            metrics (list): The metrics, in order.
            ctx (Union[ReviewContext, FirstVisitReviewContext]): The review, with the built-in metrics.

        Returns:
            dict: ``{metric id: value}``.
        """
        values = {}
        for metric in metrics:
            current = replace(ctx, metrics={**ctx.metrics.to_dict(), **values}) if values else ctx
            value = metric.compute(current.for_policy(metric))
            self._validate_metric_value(value, metric.id)
            values[metric.id] = value
        return values


    def metrics_params(self, preference: str) -> dict:
        """
        `NegotiationMetrics` keyword arguments from the `follow_up_review` policies. The metrics are computed once for
        all of them, so two policies asking for different values of the same parameter cannot run together.

        Args:
            preference (str): The patient's scheduling preference (``'visit_min'``, ``'stay_min'``, ...).

        Raises:
            PolicyCompositionError: If two `follow_up_review` policies ask for different values of the same parameter.

        Returns:
            dict: The merged keyword arguments (empty without a `follow_up_review` policy).
        """
        merged, owner = {}, {}
        for policy in self._by_hook['follow_up_review']:
            for key, value in dict(policy.metrics_params(preference)).items():
                if key in merged and merged[key] != value:
                    raise PolicyCompositionError(colorstr("red",
                        f"Policies `{owner[key]}` and `{policy.id}` need different `{key}` ({merged[key]} vs {value}) for the "
                        f"shared negotiation metrics; set the same value in both."))
                merged.setdefault(key, value)
                owner.setdefault(key, policy.id)
        return merged


    def check_patient_fields(self, available: Iterable[str], where: str = 'agent data', visit_type: str = 'follow_up_visit') -> None:
        """
        Check that the data provides every patient field the policies of one visit type require, before any patient is
        simulated.

        Args:
            available (Iterable[str]): Patient fields the data provides for every patient of that visit type
                                       (see `available_patient_fields`).
            where (str, optional): Label of the data (e.g. its path), for the error message. Defaults to 'agent data'.
            visit_type (str, optional): ``'follow_up_visit'`` or ``'first_visit'``. Defaults to 'follow_up_visit'.

        Raises:
            PolicyRequirementError: If a required field is missing, listing each one with the policies that need it.
        """
        available = set(available)
        missing = {f: ids for f, ids in self.patient_fields(visit_type).items() if f not in available}
        if missing:
            hidden = POLICY_FIRST_VISIT_HIDDEN_FIELDS if visit_type == 'first_visit' else frozenset()
            lines = '\n'.join(f"  - `patient.{f}` (required by {', '.join(f'`{i}`' for i in ids)})"
                              + (" - not known when a first visit is booked" if f in hidden else '')
                              for f, ids in sorted(missing.items()))
            advice = []
            if set(missing) & hidden:
                advice.append(f"First-visit policies cannot read what is found out only at or after the visit "
                              f"({sorted(hidden)}); drop those fields from `requires`.")
            if set(missing) - hidden:
                advice.append("Add the other field(s) to the agent data (or regenerate it) before using these policies.")
            raise PolicyRequirementError(colorstr("red",
                f"{where} does not provide the {visit_type.replace('_', '-')} patient information the policies require:\n{lines}\n"
                f"{' '.join(advice)} Available patient fields: {sorted(available)}."))


    def describe_metrics(self) -> list:
        """
        Run-metadata description of every user-defined metric, recorded in the result files under ``_metadata.metrics``
        (follow-up) or ``_metadata.first_visit_metrics`` (first-visit).

        Returns:
            list: One ``{'id', 'name', 'source', 'source_sha256', 'api_version', 'visit_type', 'requires', 'params'}``
                  per metric.
        """
        return [
            _with_files({
                'id': m.id, 'name': m.name, 'source': m.source, 
                'source_sha256': m.source_sha256, 'api_version': m.api_version, 'visit_type': m.visit_type,
                'requires': list(m.requires), 'params': m.params()
            }) for m in self.metrics
        ]


    def describe_evaluations(self) -> list:
        """
        Run-metadata description of every user-defined evaluation, recorded under ``_metadata.evaluations``.

        Returns:
            list: One ``{'id', 'name', 'source', 'source_sha256', 'api_version', 'params'}`` per evaluation.
        """
        return [
            _with_files({
                'id': e.id, 'name': e.name, 'source': e.source, 
                'source_sha256': e.source_sha256, 'api_version': e.api_version, 
                'params': e.params()
            }) for e in self.evaluations
        ]


    def describe(self) -> list:
        """
        Run-metadata description of every policy, recorded under ``_metadata.policies`` in the result files.

        Returns:
            list: One ``{'id', 'name', 'source', 'source_sha256', 'api_version', 'hooks', 'requires', 'params'}`` per policy, in
                  priority order, plus ``files`` (``{param: {'path', 'sha256'}}``) for parameters naming a file.
        """
        return [
            _with_files({
                'id': p.id, 'name': p.name, 'source': p.source, 
                'source_sha256': p.source_sha256, 'api_version': p.api_version, 
                'hooks': list(p.hooks()), 'requires': list(p.requires), 'params': p.params()
            }) for p in self.policies
        ]


    @staticmethod
    def _validate(decision: Decision, policy_id: str, hook: str, metric_ids: Iterable[str] = frozenset()) -> None:
        """
        Check that a review decision is something the simulation can carry out.

        Args:
            decision (Decision): The decision a review policy returned (not None; None means abstain).
            policy_id (str): Id of the policy that returned it, for error messages.
            hook (str): The review hook (``'follow_up_review'`` or ``'first_visit_review'``), whose objectives apply.
            metric_ids (Iterable[str], optional): Ids of the user-defined metrics, which the record may not overwrite
                                                  either. Defaults to frozenset().

        Raises:
            PolicyError: If `decision` is not a `Decision`, has an unknown action, asks for an objective the engine
                         cannot book, chooses ``'negotiate'`` without an existing prompt file, or its `record`
                         overwrites a field the simulation owns or a user-defined metric.
        """
        where = f"Policy `{policy_id}`.{hook}"
        if not isinstance(decision, Decision):
            raise PolicyError(colorstr("red", f"{where} must return a Decision (or None to abstain), got {type(decision).__name__}."))
        if decision.action not in POLICY_ACTIONS:
            raise PolicyError(colorstr("red", f"{where} returned unknown action `{decision.action}`; choose one of {list(POLICY_ACTIONS)}."))
        if decision.action != 'keep' and decision.objective not in _REVIEW_OBJECTIVES[hook]:
            raise PolicyError(colorstr("red", f"{where} asked for objective `{decision.objective}`; the simulation can only "
                                              f"book {list(_REVIEW_OBJECTIVES[hook])} there."))
        if decision.action == 'negotiate' and not (decision.prompt_path and os.path.isfile(decision.prompt_path)):
            raise PolicyError(colorstr("red", f"{where} chose 'negotiate' without an existing prompt file (got `{decision.prompt_path}`)."))
        clashes = sorted((POLICY_RESERVED_RECORD_KEYS | set(metric_ids)) & set(decision.record))
        if clashes:
            raise PolicyError(colorstr("red", f"{where} record may not overwrite simulation fields or metrics {clashes}."))


    @staticmethod
    def _validate_metric_value(value: Any, metric_id: str) -> None:
        """
        Check that a user-defined metric produced a value the result files can store.

        Args:
            value (Any): The computed value.
            metric_id (str): Id of the metric, for the error message.

        Raises:
            PolicyError: If the value is not a bool, int, float (NaN excluded), str or None.
        """
        if not isinstance(value, POLICY_METRIC_VALUE_TYPES) or (isinstance(value, float) and math.isnan(value)):
            raise PolicyError(colorstr("red", f"Metric `{metric_id}` must return a bool, int, float (not NaN), str or None, "
                                              f"got {type(value).__name__} {value!r}."))
