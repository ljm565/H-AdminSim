from dataclasses import dataclass
from typing import ClassVar, Optional

from h_adminsim.registry.errors import PolicyError
from h_adminsim.policy.base import Policy, Decision
from h_adminsim.policy.context import FirstVisitReviewContext
from h_adminsim.utils import log, colorstr
from h_adminsim.utils.filesys_utils import bundled_prompt



@dataclass
class AsapAdvancePolicy(Policy):
    """
    First-visit negotiation policy: how hard the administrative staff pushes a patient who asked for a specific doctor,
    or for a date to start from, toward the department's earliest appointment (``asap``) instead.

    The trigger is how much earlier the earliest appointment starts (``advance_days``). When it is the patient's own
    appointment (``same_slot``), there is nothing to give up, so it is booked as ``asap`` without asking (``auto``).

    ``mode`` selects when the staff negotiates:
        - ``'threshold'``     — negotiate once ``advance_days >= advance_threshold_days``.
        - ``'hospital-side'`` — negotiate whenever the earliest appointment is earlier at all (fully hospital).
        - ``'patient-side'``  — never negotiate, and book what the patient asked for (fully patient).

    Fields:
        mode: ``'threshold'``, ``'hospital-side'``, or ``'patient-side'``.
        advance_threshold_days: Days earlier that start a negotiation in the ``'threshold'`` mode (must be > 0).
        negotiation_prompt_path: Staff persuasion prompt for the ``'threshold'`` mode (None -> the common first-visit
            prompt). The extremes always use their own (``'hospital-side'``: the hospital prompt, ``'patient-side'``:
            none).
    """
    name: ClassVar[str] = 'asap_advance'
    requires: ClassVar[tuple] = ('metric.advance_days', 'metric.same_slot', 'metric.doctor_change', 'metric.before_valid_from')
    MODES: ClassVar[tuple] = ('threshold', 'hospital-side', 'patient-side')
    COMMON_PROMPT: ClassVar[str] = 'negotiation/staff_fv_negotiation_policy_common_system.txt'
    HOSPITAL_PROMPT: ClassVar[str] = 'negotiation/staff_fv_negotiation_policy_hospital_system.txt'

    mode: str = 'threshold'
    advance_threshold_days: float = 3.0
    negotiation_prompt_path: Optional[str] = None


    def __post_init__(self):
        """
        Check the parameters and set the negotiation prompt of the mode when the policy is built.

        Raises:
            PolicyError: If `mode` is unknown or `advance_threshold_days` is not positive.
        """
        if self.mode not in self.MODES:
            raise PolicyError(colorstr("red", f"Unknown negotiation mode `{self.mode}`; choose one of {list(self.MODES)}"))
        if self.advance_threshold_days <= 0:
            raise PolicyError(colorstr("red", f"`advance_threshold_days` must be > 0 (use mode 'hospital-side' to negotiate "
                                              f"any earlier appointment), got {self.advance_threshold_days}."))

        if self.mode == 'patient-side':
            self.negotiation_prompt_path = ''
            log(f"Cleared negotiation prompt for first-visit '{self.mode}' policy (it never negotiates).", level='warning')
        elif self.mode == 'hospital-side':
            self.negotiation_prompt_path = bundled_prompt(self.HOSPITAL_PROMPT)
        elif not self.negotiation_prompt_path:
            self.negotiation_prompt_path = bundled_prompt(self.COMMON_PROMPT)


    def negotiation_action(self, advance_days: float, same_slot: bool) -> str:
        """
        The action for one patient under this policy's mode.

        Args:
            advance_days (float): How many days earlier the department's earliest appointment starts.
            same_slot (bool): Whether the earliest appointment is the patient's own.

        Returns:
            str: ``'keep'`` (book what the patient asked for), ``'auto'`` (the earliest appointment is theirs anyway:
                 book it as ``asap``) or ``'negotiate'`` (run the persuasion sub-loop).
        """
        # patient-side is the no-intervention baseline: book what the patient asked for.
        if self.mode == 'patient-side':
            return 'keep'

        # Nothing to give up: the earliest appointment is the patient's own.
        if same_slot:
            return 'auto'

        if advance_days <= 0:
            return 'keep'
        if self.mode == 'hospital-side':
            return 'negotiate'
        return 'negotiate' if advance_days >= self.advance_threshold_days else 'keep'


    def first_visit_review(self, ctx: FirstVisitReviewContext) -> Decision:
        """
        The decision for a first-visit patient who asked for a doctor or a date.

        Args:
            ctx (FirstVisitReviewContext): The proposal against the department's earliest appointment.

        Returns:
            Decision: The decision.
        """
        action = self.negotiation_action(ctx.metrics['advance_days'], ctx.metrics['same_slot'])
        if action == 'negotiate':
            return Decision.negotiate(self.negotiation_prompt_path)
        if action == 'auto':
            return Decision.auto()
        return Decision.keep()
