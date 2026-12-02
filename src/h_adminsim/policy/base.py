from dataclasses import dataclass, field, fields, is_dataclass
from typing import ClassVar, Iterable, Mapping, Optional, TYPE_CHECKING

from h_adminsim.registry.policy import POLICY_HOOKS

if TYPE_CHECKING:
    from h_adminsim.policy.context import RestrictContext, ReviewContext, FirstVisitReviewContext



@dataclass(frozen=True)
class Decision:
    """
    Outcome of a review hook (`follow_up_review` / `first_visit_review`) for one patient.

    Fields:
        action: ``'keep'`` (book the patient's own preference), ``'auto'`` (book `objective` directly, without
            persuasion) or ``'negotiate'`` (run the persuasion sub-loop toward `objective`).
        objective: Scheduling objective booked on ``'auto'`` / pushed on ``'negotiate'``; None on ``'keep'``, and on the
            others the hook's own (``throughput_max`` on follow-up, ``asap`` on first-visit), filled in by `PolicyStack`.
        prompt_path: Staff persuasion system prompt for ``'negotiate'``.
        record: Extra fields stored on the booking's `negotiation_metrics` (e.g. ``{'ti': 0.8}``).
        decided_by: Id of the policy that made the decision (filled in by `PolicyStack`).
    """
    action: str
    objective: Optional[str] = None
    prompt_path: Optional[str] = None
    record: Mapping = field(default_factory=dict)
    decided_by: Optional[str] = None


    @classmethod
    def keep(cls, **record) -> "Decision":
        """
        Book the patient's own preference.

        Args:
            **record (Any): Extra fields stored on the booking's `negotiation_metrics`.

        Returns:
            Decision: A ``'keep'`` decision.
        """
        return cls('keep', record=record)


    @classmethod
    def auto(cls, objective: Optional[str] = None, **record) -> "Decision":
        """
        Book `objective` directly, without persuasion.

        Args:
            objective (Optional[str], optional): Scheduling objective to book; None books the hook's own. Defaults to None.
            **record (Any): Extra fields stored on the booking's `negotiation_metrics`.

        Returns:
            Decision: An ``'auto'`` decision.
        """
        return cls('auto', objective=objective, record=record)


    @classmethod
    def negotiate(cls, prompt_path: str, objective: Optional[str] = None, **record) -> "Decision":
        """
        Run the persuasion sub-loop toward `objective`.

        Args:
            prompt_path (str): Staff persuasion system prompt.
            objective (Optional[str], optional): Scheduling objective to push; None pushes the hook's own. Defaults to None.
            **record (Any): Extra fields stored on the booking's `negotiation_metrics`.

        Returns:
            Decision: A ``'negotiate'`` decision.
        """
        return cls('negotiate', objective=objective, prompt_path=prompt_path, record=record)


    @property
    def do_negotiate(self) -> bool:
        """Whether the decision runs the persuasion sub-loop."""
        return self.action == 'negotiate'



class Policy:
    """
    Base class of every scheduling policy.

    A policy plugs into the simulation only through hooks, each optional and named after the visit it serves:
        - ``follow_up_restrict(ctx) -> iterable of (test_code, date)``: follow-up test pairs the current patient may not
          book. Every scheduler call made for the patient (staff tools, negotiation counterfactual, sanity checker,
          rescheduling) sees the same restriction.
        - ``follow_up_review(ctx) -> Decision | None``: what to do with a follow-up patient whose preferred test
          schedule differs from the hospital-preferred (``throughput_max``) one.
        - ``first_visit_review(ctx) -> Decision | None``: what to do with a first-visit patient whose preferred
          appointment (a doctor, or a date to start from) is later than the department's earliest one (``asap``).
    A review hook returns None to abstain and let the next policy of that hook (in priority order) decide.

    A run may list several policies per hook (see `PolicyStack`): review policies are asked in priority order until
    one decides, and every `follow_up_restrict` policy applies.

    Hooks receive read-only snapshots (`RestrictContext`, `ReviewContext`, `FirstVisitReviewContext`) and must be pure
    functions of them:
    a policy keeps no state across patients, since patients are split across worker processes and runs resume.
    Configuration lives in the policy's dataclass fields, which `params()` reports for the run metadata.

    Patient information comes from the agent data through `ctx.patient`, and a policy must declare every patient field
    it reads in `requires` (``('patient.department', ...)``). Likewise, a review policy declares the metrics it reads
    from `ctx.metrics` (``('metric.gpc', ...)``, ``('metric.advance_days', ...)``; ``preference`` needs no declaration). A run whose
    agent data lacks a declared field, or that computes no declared metric, fails before it starts, and reading an
    undeclared field or metric raises `PolicyRequirementError`.
    """
    api_version: ClassVar[int] = 1
    name: ClassVar[str] = ''
    requires: ClassVar[tuple] = ()      # what the hooks read, as `patient.<field>` / `metric.<id>`

    # Set by the builder; plain class attributes, not dataclass fields, so `params()` reports configuration only.
    id = ''                 # instance id within a run (defaults to `name`)
    source = None           # `builtin:<name>` or `file:<abs path>:<ClassName>`
    source_sha256 = None    # sha256 of the source file (file sources only)


    @classmethod
    def implements(cls, hook: str) -> bool:
        """
        Whether this policy class overrides `hook`.

        Args:
            hook (str): A hook name (one of `POLICY_HOOKS`).

        Raises:
            ValueError: If `hook` is not a hook name.

        Returns:
            bool: True if the class overrides the hook.
        """
        if hook not in POLICY_HOOKS:
            raise ValueError(f"Unknown policy hook `{hook}`; choose one of {list(POLICY_HOOKS)}")
        return getattr(cls, hook) is not getattr(Policy, hook)


    @classmethod
    def hooks(cls) -> tuple:
        """
        Hooks this policy class overrides, in `POLICY_HOOKS` order.

        Returns:
            tuple: The overridden hook names.
        """
        return tuple(h for h in POLICY_HOOKS if cls.implements(h))


    def follow_up_restrict(self, ctx: "RestrictContext") -> Iterable[tuple]:
        """
        Test pairs the current follow-up patient may not book (optional hook).

        Args:
            ctx (RestrictContext): Read-only snapshot for the patient about to be scheduled.

        Raises:
            NotImplementedError: If the policy does not implement the hook.

        Returns:
            Iterable[tuple]: Blocked ``(test_code, date)`` pairs.
        """
        raise NotImplementedError


    def follow_up_review(self, ctx: "ReviewContext") -> Optional[Decision]:
        """
        What to do with a follow-up patient whose preferred test schedule differs from the hospital-preferred one
        (optional hook).

        Args:
            ctx (ReviewContext): Read-only snapshot of the proposal and its negotiation metrics.

        Raises:
            NotImplementedError: If the policy does not implement the hook.

        Returns:
            Optional[Decision]: The decision, or None to abstain.
        """
        raise NotImplementedError


    def first_visit_review(self, ctx: "FirstVisitReviewContext") -> Optional[Decision]:
        """
        What to do with a first-visit patient whose preferred appointment is later than the department's earliest one
        (optional hook).

        Args:
            ctx (FirstVisitReviewContext): Read-only snapshot of the proposal and how much earlier `asap` would be.

        Raises:
            NotImplementedError: If the policy does not implement the hook.

        Returns:
            Optional[Decision]: The decision, or None to abstain.
        """
        raise NotImplementedError


    def metrics_params(self, preference: str) -> dict:
        """
        Keyword arguments this policy passes to `NegotiationMetrics` for a patient of `preference` (e.g. the TCL
        temperature). Read from `follow_up_review` policies only.

        Args:
            preference (str): The patient's scheduling preference.

        Returns:
            dict: Keyword arguments for `NegotiationMetrics` (empty by default).
        """
        return {}


    def params(self) -> dict:
        """
        The policy's configuration (its dataclass fields), as recorded in the run metadata.

        Returns:
            dict: ``{field name: value}`` (empty for a non-dataclass policy).
        """
        if not is_dataclass(self):
            return {}
        return {f.name: getattr(self, f.name) for f in fields(self)}
