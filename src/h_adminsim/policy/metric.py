from dataclasses import fields, is_dataclass
from typing import ClassVar, Union, TYPE_CHECKING

if TYPE_CHECKING:
    from h_adminsim.policy.context import ReviewContext, FirstVisitReviewContext



class Metric:
    """
    Base class of a user-defined negotiation metric.

    A metric turns the facts of one review into one value, for the review hook of its `visit_type`:
        - ``'follow_up_visit'`` (default): a follow-up negotiation, from a `ReviewContext` (the proposed and the
          ``throughput_max`` schedules, the built-in negotiation metrics and the patient record); computed before the
          `follow_up_review` policies are asked.
        - ``'first_visit'``: a first-visit review, from a `FirstVisitReviewContext` (the proposed and the department's
          earliest appointment, the built-in first-visit metrics and the patient record); computed before the
          `first_visit_review` policies are asked.
    Every review policy of that visit type sees the value in ``ctx.metrics[<id>]``, and it is stored in the booking's
    ``negotiation_metrics`` record for evaluation. A metric is listed in the policy config of its visit type's task.

    Like a policy, a metric is a dataclass whose fields are its configuration, declares the patient fields and metrics it
    reads in `requires`, and must be a pure function of the context (no state, no randomness).
    """
    api_version: ClassVar[int] = 1
    name: ClassVar[str] = ''
    requires: ClassVar[tuple] = ()      # what `compute` reads, as `patient.<field>` / `metric.<id>`
    visit_type: ClassVar[str] = 'follow_up_visit'     # the review it serves: 'follow_up_visit' or 'first_visit'

    # Set by the builder (see `Policy`)
    id = ''
    source = None
    source_sha256 = None


    def compute(self, ctx: Union["ReviewContext", "FirstVisitReviewContext"]) -> Union[bool, int, float, str, None]:
        """
        The metric's value for one review.

        Args:
            ctx (Union[ReviewContext, FirstVisitReviewContext]): The review of the metric's `visit_type`
                (``ctx.metrics`` holds the built-in metrics and the user metrics of that visit type listed before this
                one; only the declared ones are readable).

        Raises:
            NotImplementedError: If the subclass does not implement it.

        Returns:
            Union[bool, int, float, str, None]: The value.
        """
        raise NotImplementedError


    def params(self) -> dict:
        """
        The metric's configuration (its dataclass fields), as recorded in the run metadata.

        Returns:
            dict: ``{field: value}``.
        """
        if not is_dataclass(self):
            return {}
        return {f.name: getattr(self, f.name) for f in fields(self)}
