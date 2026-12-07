import os
import shutil
from sconf import Config
from typing import Optional

from h_adminsim.pipeline.h_mas import HospitalMAS
from h_adminsim.pipeline.simulation import Simulator
from h_adminsim.agent.supervisor import SupervisorAgent
from h_adminsim.policy.builder import load_policy_config, pin_policy_config, task_policy_configs
from h_adminsim.task.opfu_task import OutpatientFollowUpScheduling
from h_adminsim.task.opfv_task import OutpatientFirstIntake, OutpatientFirstScheduling
from h_adminsim.utils import colorstr, log
from h_adminsim.utils.filesys_utils import AGENT_DATA_SUFFIX, agent_data_files, yaml_save
from h_adminsim.utils.mas_utils import init_mas_system
from h_adminsim.utils.policy_utils import check_policy_requirements



def _uses_vllm(model: str) -> bool:
    """
    Whether a model is served through vLLM (anything but the GPT and Gemini APIs).

    Args:
        model (str): Model name.

    Returns:
        bool: True unless the name contains ``gpt`` or ``gemini``.
    """
    return not any(m in model.lower() for m in ['gpt', 'gemini'])



OLD_AGENT_DATA_KEYS = ('agent_test_data', 'hospital_data', 'cohort_data')



def snapshot_agent_data(config: Config, output_dir: str) -> None:
    """
    Copy the agent data the config names (``agent_data``: a file, a folder of ``*_agent.json`` files such as a
    dataset's ``data/`` or one hospital's ``agent_data/``, or a list of them) into ``<output_dir>/agent_data`` and
    point ``agent_data`` at the copy (the given value kept in ``agent_data_original``), so the run's workers, a
    resume and the evaluations read the very data the run used. Run again on its own copy (a resume), nothing changes.

    Args:
        config (Config): Simulation config; its ``agent_data`` is rewritten.
        output_dir (str): The run's output folder.

    Raises:
        KeyError: If the config has no ``agent_data``, or still uses the keys it replaced.
        FileNotFoundError: If a path it names does not exist, or names no agent data file.
        ValueError: If two of its files have the same name.
    """
    old = [key for key in OLD_AGENT_DATA_KEYS if key in config]
    if old:
        raise KeyError(colorstr("red", f"{old} are no longer read: list the agent data files or folders under `agent_data` "
                                       "(e.g. `agent_data: [<dataset>/data/hospital_0/agent_data/hospital_0_<cohort>_agent.json]`)."))
    files = agent_data_files(config.agent_data)
    if not files:
        raise FileNotFoundError(colorstr("red", f"`agent_data` names no agent data file (*{AGENT_DATA_SUFFIX}): {config.agent_data}"))
    names = [os.path.basename(f) for f in files]
    repeated = sorted({n for n in names if names.count(n) > 1})
    if repeated:
        raise ValueError(colorstr("red", f"`agent_data` names files of the same name, which one run folder cannot hold: {repeated}"))

    snapshot = os.path.join(output_dir, 'agent_data')
    os.makedirs(snapshot, exist_ok=True)
    for file in files:
        target = os.path.join(snapshot, os.path.basename(file))
        if not (os.path.exists(target) and os.path.samefile(file, target)):
            shutil.copyfile(file, target)
    for stale in set(os.listdir(snapshot)) - set(names):
        if stale.endswith(AGENT_DATA_SUFFIX):
            os.remove(os.path.join(snapshot, stale))

    given = config.agent_data
    if not (isinstance(given, (str, os.PathLike)) and os.path.abspath(given) == os.path.abspath(snapshot)):
        config.agent_data_original = given
        config.agent_data = snapshot
    log(f'Agent data of the run: {snapshot} ({len(files)} file(s))')



def prepare_run(config: Config, task_types: list[str], output_dir: str) -> None:
    """
    Prepare a run's output folder: copy its agent data into it (see `snapshot_agent_data`), check each scheduling
    task's policies against the agent data, copy them into the folder (the config then points
    at the copies), and save the config as ``args.yaml``.

    Args:
        config (Config): Simulation config (as ``config/agent_simulate.yaml``); its agent data path and policy lists
                         are rewritten.
        task_types (list[str]): Task types to run.
        output_dir (str): The run's output folder.
    """
    os.makedirs(output_dir, exist_ok=True)
    snapshot_agent_data(config, output_dir)
    configs = task_policy_configs(config.schedule_task)
    tasks = {'first_visit': 'first_visit_scheduling', 'follow_up_visit': 'follow_up_visit_scheduling'}
    running = [visit_type for visit_type, task in tasks.items() if task in task_types]    # each task uses its own policies
    for visit_type in running:
        check_policy_requirements(load_policy_config(configs[visit_type], visit_type), config.agent_data, visit_type)
    pin_policy_config(config.schedule_task, output_dir, running)
    yaml_save(os.path.join(output_dir, 'args.yaml'), config)



def call_interval_minutes(config: Config) -> Optional[tuple[float, float]]:
    """
    The minutes between patients' calls the config asks for (``call_interval_minutes``).

    Args:
        config (Config): Simulation config.

    Returns:
        Optional[tuple[float, float]]: ``(min, max)``, or None for ``auto`` (the clock moves on at each booking by up
                                       to the scheduling period divided by the number of patients).

    Raises:
        ValueError: If the value is neither ``auto`` nor ``{min, max}``.
    """
    value = config.call_interval_minutes
    if value == 'auto':
        return None
    try:
        return float(value.min), float(value.max)
    except AttributeError as e:
        raise ValueError(colorstr("red", f"`call_interval_minutes` must be `auto` or {{min, max}}, got {value!r}.")) from e



def build_simulator(config: Config,
                    task_types: list[str],
                    max_patients: Optional[int] = None,
                    num_staff: int = 1,
                    staff_log_dir: Optional[str] = None) -> Simulator:
    """
    The simulator of a simulation config: the requested tasks of each staff, with their own multi-agent system, and
    the scheduling policies they share.

    Args:
        config (Config): Simulation config (as ``config/agent_simulate.yaml``).
        task_types (list[str]): Task types to run: ``first_visit_intake``, ``first_visit_scheduling`` and/or
                                ``follow_up_visit_scheduling``.
        max_patients (Optional[int], optional): Patients simulated per hospital (see `Simulator`). Defaults to None.
        num_staff (int, optional): Staff simulating a hospital's patients at once (see `Simulator`). Defaults to 1.
        staff_log_dir (Optional[str], optional): Folder for each staff's own log file (see `Simulator`). Defaults to None.

    Returns:
        Simulator: The simulator; run it on ``config.agent_data``.
    """
    policy_configs = task_policy_configs(config.schedule_task)
    policies = {visit_type: load_policy_config(policy_configs[visit_type], visit_type)
                for visit_type, task_name in (('first_visit', 'first_visit_scheduling'), ('follow_up_visit', 'follow_up_visit_scheduling'))
                if task_name in task_types}

    return Simulator(
        task=lambda: _build_tasks(config, task_types, policies),
        simulation_start_day_before=config.booking_days_before_simulation,
        fhir_integration=config.integration_with_fhir,
        fhir_url=config.fhir_url,
        fhir_max_connection_retries=config.fhir_max_connection_retries,
        random_seed=config.seed,
        max_patients=max_patients,
        num_staff=num_staff,
        staff_log_dir=staff_log_dir,
        call_interval=call_interval_minutes(config),
    )



def _build_tasks(config: Config, task_types: list[str], policies: dict) -> dict:
    """
    One staff's tasks: the requested tasks around a new staff multi-agent system.

    Args:
        config (Config): Simulation config (as ``config/agent_simulate.yaml``).
        task_types (list[str]): Task types to run.
        policies (dict): ``{visit type: PolicyStack}`` of the scheduling tasks to run.

    Returns:
        dict: ``{task name: task}``.
    """
    task = dict()
    mas_structure = init_mas_system(
        orchestrator_model=config.task_model,
        orchestrator_vllm_endpoint=config.vllm_url,
        first_visit_intake_model=config.task_model if 'first_visit_intake' in task_types else None,
        first_visit_intake_vllm_endpoint=config.vllm_url if 'first_visit_intake' in task_types else None,
        first_visit_scheduling_model=config.task_model if 'first_visit_scheduling' in task_types else None,
        first_visit_scheduling_vllm_endpoint=config.vllm_url if 'first_visit_scheduling' in task_types else None,
        follow_up_visit_scheduling_model=config.task_model if 'follow_up_visit_scheduling' in task_types else None,
        follow_up_visit_scheduling_vllm_endpoint=config.vllm_url if 'follow_up_visit_scheduling' in task_types else None,
        intake_max_inference=config.outpatient_intake.intake_max_inference,
    )
    staff_mas = HospitalMAS(mas_structure)
    patient_vllm_endpoint = config.vllm_url if _uses_vllm(config.task_model) else None
    if 'first_visit_intake' in task_types:
        supervisor_vllm = _uses_vllm(config.supervisor_model)
        supervisor_agent = SupervisorAgent(
            target_task='first_visit_intake',
            model=config.supervisor_model,
            use_vllm=supervisor_vllm,
            vllm_endpoint=config.vllm_url if supervisor_vllm else None,
            temperature=0 if not 'gpt-5' in config.supervisor_model.lower() else 1
        )
        _task = OutpatientFirstIntake(
            patient_model=config.task_model,
            admin_staff_mas=staff_mas,
            supervisor_agent=supervisor_agent if config.outpatient_intake.use_supervisor else None,
            intake_max_inference=config.outpatient_intake.intake_max_inference,
            patient_vllm_endpoint=patient_vllm_endpoint,
        )
        task[_task.name] = _task
    if 'first_visit_scheduling' in task_types:
        _task = OutpatientFirstScheduling(
            patient_model=config.task_model,
            admin_staff_mas=staff_mas,
            schedule_cancellation_prob=config.schedule_task.opfv_schedule_cancellation_prob,
            request_early_schedule_prob=config.schedule_task.opfv_request_early_schedule_prob,
            noshow_prob=config.schedule_task.opfv_noshow_prob,
            noshow_rebook_prob=config.schedule_task.opfv_noshow_rebook_prob,
            noshow_max_per_patient=config.schedule_task.opfv_noshow_max_per_patient,
            fhir_integration=config.integration_with_fhir,
            scheduling_strategy=config.schedule_task.scheduling_strategy,
            patient_vllm_endpoint=patient_vllm_endpoint,
            policies=policies['first_visit'],
        )
        task[_task.name] = _task
    if 'follow_up_visit_scheduling' in task_types:
        _task = OutpatientFollowUpScheduling(
            patient_model=config.task_model,
            admin_staff_mas=staff_mas,
            schedule_cancellation_prob=config.schedule_task.opfu_schedule_cancellation_prob,
            request_early_schedule_prob=config.schedule_task.opfu_request_early_schedule_prob,
            noshow_prob=config.schedule_task.opfu_noshow_prob,
            noshow_rebook_prob=config.schedule_task.opfu_noshow_rebook_prob,
            noshow_max_per_patient=config.schedule_task.opfu_noshow_max_per_patient,
            fhir_integration=config.integration_with_fhir,
            scheduling_strategy=config.schedule_task.scheduling_strategy,
            patient_vllm_endpoint=patient_vllm_endpoint,
            policies=policies['follow_up_visit'],
        )
        task[_task.name] = _task

    return task
