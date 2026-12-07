from typing import Optional



STATUS_CODES = {
    'format': 'incorrect format',
    'department': 'incorrect department',
    'patient': 'incorrect patient information',
    'department & patient': 'incorrect department and patient information',
    'simulation': 'incomplete simulation',
    'schedule': 'invalid schedule',
    'duration': 'wrong duration',
    'deferral': 'deferred although a slot was available',
    'conflict': {
        'physician': 'physician conflict', 
        'time': 'time conflict'
    },
    'preference': {
        'physician': 'mismatched physician',
        'asap': 'not earliest schedule',
        'date': 'not valid date',
    },
    'cancel': {
        'identify': 'cancel: fail to identify requested schedule',
        'type': 'cancel: unexpected tool calling result'
    },
    'reschedule': {
        'identify': 'reschedule: fail to identify requested schedule',
        'schedule': 'reschedule: {status_code}',
        'type': 'reschedule: unexpected tool calling result'
    },
    'test_retrieve': {
        'identify': 'test_retrieve: fail to identify requested schedule',
    },
    'test_schedule': {
        'format': 'test_schedule: incorrect format',
        'coverage': 'test_schedule: required tests not all covered',
        'schedule': 'test_schedule: invalid schedule',
        'duration': 'test_schedule: wrong duration',
        'priority': 'test_schedule: invalid priority order',
        'conflict': 'test_schedule: time conflict',
        'dependency': 'test_schedule: dependency violated',
        'avoid_same_day': 'test_schedule: avoid_same_day violated',
        'unavailable': "test_schedule: scheduled when the patient is unavailable",
        'protection': "test_schedule: booked capacity held back for urgent patients",
        'preference': {
            'throughput_max': 'test_schedule: not earliest result-ready time',
            'visit_min': 'test_schedule: not minimum visit-date count',
            'stay_min': 'test_schedule: not minimum idle waiting time',
        },
        'fu_schedule': 'test_schedule: not earliest follow-up appointment',
    },
    'preceding': 'preceding task failed',
    'agent': 'wrong agent selection',
    'tool': 'wrong scheduling tool for preference',
    'unexpected': "unexpected error: {e}",
    'correct': 'pass',
}


class ToolCallingError(Exception):
    error_code = "TOOL_CALLING_ERROR"

    def __init__(self, message: str):
        """
        Store the error message.

        Args:
            message (str): Error message.
        """
        super().__init__(message)
        self.message = message


class DataNotFoundError(Exception):
    error_code = "DATA_NOT_FOUND_ERROR"

    def __init__(self, message: str):
        """
        Store the error message.

        Args:
            message (str): Error message.
        """
        super().__init__(message)
        self.message = message


class SchedulingError(Exception):
    error_code = "SCHEDULING_ERROR"

    def __init__(self, message: str):
        """
        Store the error message.

        Args:
            message (str): Error message.
        """
        super().__init__(message)
        self.message = message


class ToolSelectionError(Exception):
    """Raised when the scheduling agent calls a tool that does not match the patient's stated preference."""
    error_code = "TOOL_SELECTION_ERROR"

    def __init__(self, message: str):
        """
        Store the error message.

        Args:
            message (str): Error message.
        """
        super().__init__(message)
        self.message = message


class PolicyError(ValueError):
    """
    Raised when a follow-up scheduling policy is misconfigured or returns something the simulation cannot use.
    Subclasses `ValueError`, so callers catching `ValueError` keep working.
    """
    error_code = "POLICY_ERROR"

    def __init__(self, message: str):
        """
        Store the error message.

        Args:
            message (str): Error message.
        """
        super().__init__(message)
        self.message = message


class PolicyCompositionError(PolicyError):
    """
    Raised when policies cannot run together (duplicate ids, or conflicting shared negotiation-metrics parameters).
    """
    error_code = "POLICY_COMPOSITION_ERROR"


class PolicyRequirementError(PolicyError):
    """
    Raised when a policy or metric requires a patient field / metric the run does not provide, or reads one it did not
    declare in `requires`.
    """
    error_code = "POLICY_REQUIREMENT_ERROR"


class AgentSelectionError(Exception):
    error_code = "WRONG_AGENT_SELECTION"

    def __init__(self, message: str, dialog_history: Optional[list] = None):
        """
        Store the error message and the dialog that led to it.

        Args:
            message (str): Error message.
            dialog_history (Optional[list], optional): Dialog up to the failure. Defaults to None.
        """
        super().__init__(message)
        self.message = message
        self.dialog_history = dialog_history
