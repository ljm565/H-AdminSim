import os
import glob
import json
from typing import ClassVar, Iterable, Optional, Union
from dataclasses import dataclass, field, fields, is_dataclass

import yaml

from h_adminsim.registry.errors import PolicyError
from h_adminsim.registry.policy import POLICY_RENAMED_HOOKS
from h_adminsim.registry.variables import SCHEDULE_STATUS
from h_adminsim.utils import log, colorstr
from h_adminsim.utils.common_utils import decode_non_finite
from h_adminsim.utils.filesys_utils import AGENT_DATA_SUFFIX, agent_data_files, get_files, json_load, json_save_fast



TASK = 'follow_up_visit_scheduling'
FIRST_VISIT_TASK = 'first_visit_scheduling'



def _task_records(task: Optional[dict]) -> list:
    """
    The result records of one scheduling task, ``{'gt', 'pred', 'status', 'status_code'}`` each, with the infinite
    metrics saved as 'inf' (a free win's ``gpc`` / ``ti``) turned back into floats.

    Args:
        task (Optional[dict]): The task's columns in a ``*_result.json`` (None without the task).

    Returns:
        list: The records, in order.
    """
    keys = ('gt', 'pred', 'status', 'status_code')
    columns = {k: _flat((task or {}).get(k) or []) for k in keys}
    records = [dict(zip(keys, values)) for values in zip(*(columns[k] for k in keys))]
    for r in records:
        pred = r['pred']
        if isinstance(pred, dict) and isinstance(pred.get('negotiation_metrics'), dict):
            r['pred'] = {**pred, 'negotiation_metrics': decode_non_finite(pred['negotiation_metrics'])}
    return records



def _latest_bookings(records: list) -> list:
    """
    Each patient's latest successful booking of one task, in booking order, with the ``negotiation_metrics`` of the
    patient's original booking when a later one (moved by the simulation) carries none. A deferral (nothing booked,
    the hospital to call back) is no booking: it stays among the records.

    Args:
        records (list): The task's result records.

    Returns:
        list: The booking dicts.
    """
    latest, decided = {}, {}
    for r in records:
        booking = r['pred']
        if r['status'] is not True or not isinstance(booking, dict) or 'patient' not in booking \
                or booking.get('status') == SCHEDULE_STATUS['deferred']:
            continue
        name = booking['patient']
        if 'negotiation_metrics' in booking:
            decided.setdefault(name, booking['negotiation_metrics'])
        elif name in decided:    # a booking moved by the simulation carries no decision of its own
            booking = {**booking, 'negotiation_metrics': decided[name]}
        latest[name] = booking
    return list(latest.values())



def _flat(values: Iterable) -> list:
    """
    Flatten a result column, where one entry may hold several records (a booking and its follow-on events).

    Args:
        values (Iterable): The column's entries (a record or a list / tuple of records each).

    Returns:
        list: The records, in order.
    """
    return [x for y in values for x in (y if isinstance(y, (list, tuple)) else [y])]



@dataclass(frozen=True)
class RunData:
    """
    One simulation run, as an `Evaluation` sees it: its follow-up scheduling (``records``, ``bookings``, ``patients``,
    ``capacity``) and its first-visit scheduling (``first_visit_records``, ``first_visit_bookings``,
    ``first_visit_patients``); the side a run did not simulate is empty.

    Fields:
        path: The run's results directory.
        result_file: The run's ``*_result.json``.
        metadata: The run's ``_metadata`` (operating window, ``policies``, ``metrics``, ``first_visit_policies``,
            ``first_visit_metrics``, ``evaluations``).
        records: Every follow-up result record in order, ``{'gt', 'pred', 'status', 'status_code'}``: the bookings and
            the cancellation / rescheduling / no-show rebooking events, successful or not.
        patients: ``{patient name: patient record}`` of the follow-up patients, the records policies see as
            `ctx.patient` (e.g. ``birthDate``, ``distance``, ``urgency``); a booking's record is
            ``run.patients.get(booking['patient'])``. Empty when the run's agent data is not found.
        capacity: Test capacity of the run's hospital, ``{test_code: {date: {'work_h', 'fixed_h'}}}``: the working
            hours of the devices open that day and the hours already booked before the run (fixed schedule). The
            follow-up bookings' hours are in ``bookings`` (``test[].schedule``), so a (test, date)'s booked share is
            ``(fixed_h + its booked follow-up hours) / work_h``. Empty when the run's agent data is not found.
        first_visit_records: Every first-visit scheduling result record in order, as ``records`` (the bookings and the
            cancellation / rescheduling / no-show rebooking events).
        first_visit_patients: ``{patient name: patient record}`` of the first-visit patients (e.g. ``birthDate``,
            ``distance``, ``occupation``), with the fields the first-visit policies could not see when booking
            (`POLICY_FIRST_VISIT_HIDDEN_FIELDS`: ``urgency``, ``disease``, ``required_tests``), so an evaluation can
            look back with them. Empty when the run's agent data is not found.
    """
    path: str
    result_file: str
    metadata: dict
    records: list = field(default_factory=list)
    patients: dict = field(default_factory=dict)
    capacity: dict = field(default_factory=dict)
    first_visit_records: list = field(default_factory=list)
    first_visit_patients: dict = field(default_factory=dict)

    @property
    def bookings(self) -> list:
        """
        Each follow-up patient's booking, one per patient in booking order: the latest successful one, so a booking
        the simulation moved earlier on its own (automatic rescheduling) is the moved one, with the
        ``negotiation_metrics`` of the patient's original booking (the decision made when booking). A patient who
        cancelled keeps the booking with ``status`` ``'cancelled'``. A patient who missed a booking (``status``
        ``'no_show'``: they did not come to its first appointment) and rebooked has the new booking, with its own
        ``negotiation_metrics`` and ``rebook_of``; one who never rebooked keeps the missed booking.

        Each booking carries ``patient``, ``urgency``, ``preference``, ``test`` (booked slots with ``date``,
        ``schedule`` ``[start_hour, end_hour]`` and ``result_ready_at``), ``negotiation_metrics``, ``restrictions``
        (``{policy id: [[test_code, date], ...]}`` blocked for this booking's tests) and ``capacity_protection``.
        ``negotiation_metrics`` holds the built-in and user metrics (infinite values such as a free win's ``gpc`` are
        floats), the deciding policy's ``record`` fields, ``decided_by`` (its id; None when no policy decided),
        ``negotiation_action`` (``'keep'``, ``'auto'``, ``'negotiate'``; None when there was nothing to review) and
        ``negotiation_outcome`` (``'accepted'`` / ``'forced'``: negotiated onto the hospital schedule, ``'kept'``: the
        patient declined, ``'auto'``: booked the hospital schedule without negotiating, ``'none'``: no negotiation).

        Returns:
            list: The booking dicts.
        """
        return _latest_bookings(self.records)


    @property
    def first_visit_bookings(self) -> list:
        """
        Each first-visit patient's booking, one per patient in booking order: the latest successful one (a booking the
        simulation moved earlier on its own keeps the ``negotiation_metrics`` of the original one; a cancelled one has
        ``status`` ``'cancelled'``, a missed one ``'no_show'`` unless the patient rebooked).

        Each booking carries ``patient``, ``department``, ``attending_physician`` (the booked doctor), ``date``,
        ``schedule`` ``[start_hour, end_hour]``, ``preference`` (what it was booked for: ``'asap'`` once moved to the
        earliest appointment), ``preferred_doctor``, ``valid_from`` and ``negotiation_metrics``: the preference the
        patient asked for, the built-in first-visit metrics (``advance_hours``, ``advance_days``, ``same_slot``,
        ``doctor_change``, ``before_valid_from``; None when there was nothing to review, e.g. an ``asap`` patient),
        ``_P`` / ``_T`` (the proposed and the earliest appointment: ``doctor``, ``date``, ``start``, ``end``,
        ``starts_at``), the first-visit user metrics, the deciding policy's ``record`` fields, ``decided_by``,
        ``negotiation_action``, ``negotiation_outcome`` (``'accepted'`` / ``'forced'`` / ``'auto'``: booked the
        earliest appointment, ``'kept'``: the patient declined, ``'none'``) and ``negotiation_rounds``.

        Returns:
            list: The booking dicts.
        """
        return _latest_bookings(self.first_visit_records)


    @property
    def policies(self) -> list:
        """
        The run's policies (``_metadata.policies``); the hooks of runs made before the first-visit hooks existed
        (``restrict`` / ``review``) are given their current names.
        """
        return [{**p, 'hooks': [POLICY_RENAMED_HOOKS.get(h, h) for h in p.get('hooks') or []]}
                for p in self.metadata.get('policies') or []]


    @property
    def metrics(self) -> list:
        """The run's follow-up user-defined negotiation metrics (``_metadata.metrics``)."""
        return list(self.metadata.get('metrics') or [])


    @property
    def first_visit_policies(self) -> list:
        """The run's first-visit policies (``_metadata.first_visit_policies``)."""
        return list(self.metadata.get('first_visit_policies') or [])


    @property
    def first_visit_metrics(self) -> list:
        """The run's first-visit user-defined metrics (``_metadata.first_visit_metrics``)."""
        return list(self.metadata.get('first_visit_metrics') or [])


    @classmethod
    def load(cls, path: str, agent_data: Optional[Union[str, list[str]]] = None) -> "RunData":
        """
        Read a run's results directory.

        Args:
            path (str): The run's results directory.
            agent_data (Optional[Union[str, list[str]]], optional): Agent data the run simulated, for `patients`:
                                                                    files or folders (see `agent_data_files`).
                                                                    Defaults to None (the run's own copy, see
                                                                    `_args_agent_data`).

        Raises:
            FileNotFoundError: If no ``*_result.json`` is found under `path`.
            PolicyError: If the run has neither follow-up nor first-visit scheduling results.

        Returns:
            RunData: The run.
        """
        from h_adminsim.utils.policy_utils import run_policies, followup_patient_records, first_visit_patient_records

        files = sorted(get_files(path, '_result.json'))
        if not files:
            raise FileNotFoundError(f"No '*_result.json' under {path}")
        data = json_load(files[0])
        metadata = data.get('_metadata') or {}
        if data.get(TASK) is not None:
            run_policies(metadata, where=files[0])     # refuses follow-up results in the pre-plugin format
        elif data.get(FIRST_VISIT_TASK) is None:
            raise PolicyError(colorstr("red", f"{files[0]}: no scheduling results to evaluate."))
        records, first_visit_records = _task_records(data.get(TASK)), _task_records(data.get(FIRST_VISIT_TASK))

        agent_data = agent_data or _args_agent_data(path)
        patients, first_visit_patients, capacity = {}, {}, {}
        if agent_data:
            sources = agent_data_files(agent_data)
            hospital = os.path.basename(files[0]).split('_agent_result')[0]
            for source in sources:
                data = json_load(source)
                patients.update(followup_patient_records(data))
                first_visit_patients.update(first_visit_patient_records(data, include_hidden=True))
                if len(sources) == 1 or os.path.basename(source)[:-len(AGENT_DATA_SUFFIX)] == hospital:
                    capacity = capacity_table(data, metadata.get('start_hour'), metadata.get('end_hour'))
        return cls(path=path, result_file=files[0], metadata=metadata, records=records, patients=patients,
                   capacity=capacity, first_visit_records=first_visit_records, first_visit_patients=first_visit_patients)



def capacity_table(agent_data: dict, start_hour: Optional[float] = None, end_hour: Optional[float] = None) -> dict:
    """
    A hospital's test capacity as `RunData.capacity` holds it.

    Args:
        agent_data (dict): The hospital's agent data.
        start_hour (Optional[float], optional): Opening hour. Defaults to None (the agent data's).
        end_hour (Optional[float], optional): Closing hour. Defaults to None (the agent data's).

    Returns:
        dict: ``{test_code: {date: {'work_h', 'fixed_h'}}}``.
    """
    from h_adminsim.tools.run_analysis import test_capacity_hours

    window = (agent_data.get('metadata') or {}).get('time') or {}
    work, fixed = test_capacity_hours(agent_data, start_hour if start_hour is not None else window.get('start_hour', 9.0),
                                      end_hour if end_hour is not None else window.get('end_hour', 18.0))
    table = {}
    for (code, date), hours in sorted(work.items()):
        table.setdefault(code, {})[date] = {'work_h': round(float(hours), 4), 'fixed_h': round(float(fixed[(code, date)]), 4)}
    return table



def _args_agent_data(path: str) -> Optional[Union[str, list[str]]]:
    """
    The agent data a run simulated: its own copy (``<run>/agent_data``), else what its ``args.yaml`` names
    (``agent_data`` entries' paths, or ``agent_test_data`` in runs made before), if every path of it exists.

    Args:
        path (str): The run's results directory.

    Returns:
        Optional[Union[str, list[str]]]: The path(s), or None.
    """
    if os.path.isdir(os.path.join(path, 'agent_data')):
        return os.path.join(path, 'agent_data')
    args_path = os.path.join(path, 'args.yaml')
    if not os.path.isfile(args_path):
        return None
    try:
        with open(args_path) as f:
            args = yaml.safe_load(f) or {}
    except (OSError, yaml.YAMLError):
        return None
    value = args.get('agent_data', args.get('agent_test_data'))
    entries = [value] if isinstance(value, (str, dict)) else value if isinstance(value, list) else []
    paths = [entry.get('path') if isinstance(entry, dict) else entry for entry in entries]
    return paths if paths and all(isinstance(p, str) and os.path.exists(p) for p in paths) else None



def _is_number(value) -> bool:
    return value is None or (isinstance(value, (int, float)) and not isinstance(value, bool))



def evaluation_value_kind(value) -> str:
    """
    How one value of an evaluation result is shown when runs are compared (see `Evaluation`).

    Args:
        value: The value.

    Returns:
        str: ``'number'`` (int / float / None), ``'text'`` (str / bool), ``'categories'`` ({label: number}),
             ``'distribution'`` (a list of numbers), ``'records'`` (a non-empty list of {field: number / str / bool}),
             or ``'other'`` (anything else, shown as raw JSON).
    """
    if _is_number(value):
        return 'number'
    if isinstance(value, (str, bool)):
        return 'text'
    if isinstance(value, dict):
        return 'categories' if all(isinstance(k, str) and _is_number(v) for k, v in value.items()) else 'other'
    if isinstance(value, (list, tuple)):
        if all(_is_number(v) for v in value):
            return 'distribution'
        if all(isinstance(r, dict) and all(isinstance(k, str) and (_is_number(v) or isinstance(v, (str, bool)))
                                           for k, v in r.items()) for r in value):
            return 'records'
    return 'other'



class Evaluation:
    """
    Base class of a user-defined evaluation: turns one finished run (`RunData`) into a JSON-serializable dict.

    Evaluations read what the simulation recorded: each follow-up booking's ``negotiation_metrics`` (including user
    metrics and whatever a `follow_up_review` policy put in its decision's ``record``), its ``restrictions`` per
    `follow_up_restrict` policy and its booked tests; each first-visit booking's appointment and ``negotiation_metrics``
    (the first-visit metrics and the `first_visit_review` decision); and the run metadata. An evaluation may read
    either side or both. Like a policy, an evaluation is a dataclass whose fields are its configuration.

    Result format: a flat dict whose values are shown side by side for the compared runs, by their kind
    (`evaluation_value_kind`):
        - a number (int / float, None when it cannot be computed): one bar per run;
        - {label: number}: bars per label, e.g. a rate per distance band;
        - a list of numbers: a distribution per run, e.g. every booking's wait in days;
        - a list of {field: number / str / bool}: a table, e.g. one row per group;
        - a str or bool: shown as text.
    Other values (e.g. dicts nested in dicts) are shown as raw JSON, so prefer one key per measure. Keys starting with
    '_' are not results; ``'_units'`` maps result keys to their units (e.g. ``{'_units': {'wait': 'days'}}``; the unit
    ``'share'`` marks values in [0, 1], shown as percentages), and ``'_headline'`` names the one number a results
    summary shows for the evaluation: ``{'key': <a number result>, 'label': <a few plain words>, 'better': 'higher' |
    'lower'}``.
    """
    api_version: ClassVar[int] = 1
    name: ClassVar[str] = ''

    # Set by the builder (see `Policy`)
    id = ''
    source = None
    source_sha256 = None


    def evaluate(self, run: RunData) -> dict:
        """
        Evaluate one run.

        Args:
            run (RunData): The run.

        Raises:
            NotImplementedError: If the subclass does not implement it.

        Returns:
            dict: JSON-serializable results.
        """
        raise NotImplementedError


    def params(self) -> dict:
        """
        The evaluation's configuration (its dataclass fields), as recorded in the run metadata.

        Returns:
            dict: ``{field: value}``.
        """
        if not is_dataclass(self):
            return {}
        return {f.name: getattr(self, f.name) for f in fields(self)}



def _run_snapshot_paths(run_dir: str) -> list:
    """
    The policy config snapshot of a run (``<run>/policy/NN_*.yaml``) in priority order.

    Args:
        run_dir (str): The run's results directory.

    Returns:
        list: The snapshot YAML paths (empty when the run has none).
    """
    return sorted(glob.glob(os.path.join(run_dir, 'policy', '*.yaml')))



def run_evaluations(run_dirs: list,
                    configs: Optional[Union[str, list]] = None,
                    save: bool = False,
                    agent_data: Optional[str] = None) -> dict:
    """
    Run user-defined evaluations on finished runs.

    By default each run is evaluated with the evaluations listed in its own policy config snapshot (``<run>/policy/``),
    i.e. the evaluation code the run was set up with. Passing `configs` evaluates every run with the evaluations of
    those policy config files instead (e.g. an evaluation written after the runs finished).

    Args:
        run_dirs (list): Results directories of the runs.
        configs (Optional[Union[str, list]], optional): Policy config file(s) whose `evaluations` to use for every run.
                                                        Defaults to None (each run's own snapshot).
        save (bool, optional): Whether to save the report to ``custom_report.json`` in the parent folder of the first
                               run. Defaults to False.
        agent_data (Optional[str], optional): Agent data the runs simulated, for `RunData.patients`. Defaults to None
                                              (each run's ``args.yaml``).

    Raises:
        PolicyError: If a run has no evaluation to run, or an evaluation returns a non-JSON-serializable result.

    Returns:
        dict: ``{run directory: {evaluation id: result}}``.
    """
    from h_adminsim.policy.builder import load_evaluations

    shared = load_evaluations(configs) if configs is not None else None
    report = {}
    for run_dir in run_dirs:
        run = RunData.load(run_dir, agent_data=agent_data)
        if shared is not None:
            evaluations = shared
        else:
            snapshot = _run_snapshot_paths(run_dir)
            evaluations = load_evaluations(snapshot) if snapshot else []
        if not evaluations:
            raise PolicyError(colorstr("red", f"{run_dir}: no evaluation to run; list `evaluations` in the run's policy "
                                              f"config, or pass evaluation config files."))
        results = {}
        for evaluation in evaluations:
            result = evaluation.evaluate(run)
            try:
                json.dumps(result, allow_nan=True)
            except (TypeError, ValueError) as e:
                raise PolicyError(colorstr("red", f"Evaluation `{evaluation.id}` returned a non-JSON-serializable result "
                                                  f"for {run_dir}: {e}")) from e
            results[evaluation.id] = result
            log(f"{colorstr(os.path.basename(os.path.normpath(run_dir)))} - {evaluation.id}: {result}")
        report[run_dir] = results

    if save and run_dirs:
        save_path = os.path.join(os.path.dirname(os.path.normpath(run_dirs[0])), 'custom_report.json')
        json_save_fast(save_path, report)
        log(f"Custom evaluation report saved to {colorstr(save_path)}")
    return report
