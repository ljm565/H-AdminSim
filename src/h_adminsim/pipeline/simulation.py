import os
import time
import random
import threading
import numpy as np
from datetime import timedelta
from typing import Callable, Optional, Union
from decimal import Context, Decimal, getcontext, setcontext
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

from h_adminsim.task.op_task import OutpatientTask
from h_adminsim.task.opfv_task import OutpatientFirstIntake, OutpatientFirstScheduling
from h_adminsim.task.opfu_task import OutpatientFollowUpScheduling
from h_adminsim.task.fhir_manager import FHIRManager
from h_adminsim.tools.data_converter import DataConverter
from h_adminsim.environment.hospital import HospitalEnvironment
from h_adminsim.tools.load_estimator import demands_from_agent_data, estimate_load, log_load_report, protection_ratio
from h_adminsim.registry.variables import SCHEDULE_STATUS, NOSHOW_REBOOK_STATUS
from h_adminsim.utils import colorstr, log, staff_log_files, staff_scope
from h_adminsim.utils.filesys_utils import agent_data_files, json_load, json_save_fast
from h_adminsim.utils.common_utils import (
    get_iso_time,
    intake_status,
    str_to_datetime,
    init_result_dict,
    compare_iso_time,
    to_builtin_scalar,
    encode_non_finite,
)



class Simulator:
    VIRTUAL_FIRST_VISIT_KEY = '_virtual_first_visit'
    NOSHOW_TASKS = {'first_visit': 'first_visit_scheduling', 'follow_up_visit': 'follow_up_visit_scheduling'}


    def __init__(self,
                 task: Union[dict, Callable[[], dict]],
                 simulation_start_day_before: float = 3,
                 fhir_integration: bool = False,
                 fhir_url: Optional[str] = None,
                 fhir_max_connection_retries: int = 5,
                 random_seed: int = 9999,
                 max_patients: Optional[int] = None,
                 num_staff: int = 1,
                 save_interval: float = 10.0,
                 staff_log_dir: Optional[str] = None,
                 call_interval: Optional[tuple[float, float]] = None):
        """
        Set up the simulator.

        Args:
            task (Union[dict, Callable[[], dict]]): ``{task name: task}`` for ``first_visit_intake``,
                                                    ``first_visit_scheduling`` and/or ``follow_up_visit_scheduling``,
                                                    or a function that builds such a dictionary with new agents (a new
                                                    `HospitalMAS`) on every call, once per staff; `num_staff` above 1
                                                    needs the function.
            simulation_start_day_before (float, optional): Days before the data's start date at which the simulation
                                                           clock starts. Defaults to 3.
            fhir_integration (bool, optional): Whether to sync with a FHIR server. Defaults to False.
            fhir_url (Optional[str], optional): FHIR server URL (used only with `fhir_integration`). Defaults to None.
            fhir_max_connection_retries (int, optional): Max FHIR connection retries. Defaults to 5.
            random_seed (int, optional): Random seed. Defaults to 9999.
            max_patients (Optional[int], optional): Patients simulated per agent data file (hospital), drawn after
                                                    the seeded shuffle, so a smaller run follows a larger one's
                                                    order; with first visits, a patient's follow-up comes along with
                                                    the first visit. None simulates every patient. Defaults to None.
            num_staff (int, optional): Staff simulating a hospital's patients at once, each with their own agents. A
                                       booking holds the doctors and devices it may touch from its dialogue until it is
                                       made, so patients who compete for them wait their turn, and each call works at
                                       the hospital time it started at. 1 simulates the patients one after another.
                                       Defaults to 1.
            save_interval (float, optional): Seconds between saves of a hospital's result file while it is simulated
                                             (0: after every patient); it is saved at the end and on an error or an
                                             interruption too. Defaults to 10.0.
            staff_log_dir (Optional[str], optional): Folder for each staff's own log file,
                                                     ``<hospital>_staff_<i>.out`` (appended), with `num_staff` above
                                                     1; the main output then keeps the calls each staff takes and
                                                     finishes, the results, and the staff's warnings and errors, tagged
                                                     ``[staff i]``. None logs the staff to the main output, tagged.
                                                     Defaults to None.
            call_interval (Optional[tuple[float, float]], optional): ``(min, max)`` minutes between patients' calls:
                                                                     the clock moves on by a random gap in that range
                                                                     as each call comes in (bookings leave it as it
                                                                     is). None moves it on at each booking by up to
                                                                     the scheduling period divided by the number of
                                                                     patients. Defaults to None.

        Raises:
            ValueError: If `max_patients` or `num_staff` is below 1, or if `num_staff` is above 1 with FHIR
                        integration, without a task-building function, or with staff who share agents.
        """
        if max_patients is not None and max_patients < 1:
            raise ValueError(f'max_patients must be at least 1 (or None for every patient), got {max_patients}.')
        if num_staff < 1:
            raise ValueError(f'num_staff must be at least 1, got {num_staff}.')
        if num_staff > 1 and fhir_integration:
            raise ValueError('Concurrent staff (num_staff > 1) are not supported with FHIR integration.')
        if num_staff > 1 and not callable(task):
            raise ValueError('With num_staff > 1, `task` must be a function that builds the task dictionary, so that '
                             'each staff has their own agents.')

        # Initialize
        getcontext().prec = 10
        self.simulation_start_day_before = simulation_start_day_before
        self.fhir_integration = fhir_integration
        self.fhir_url = fhir_url if self.fhir_integration else None
        self.fhir_max_connection_retries = fhir_max_connection_retries
        self.staff = [self._init_task(task() if callable(task) else task) for _ in range(num_staff)]
        self.task = self.staff[0]
        self.num_staff = num_staff
        self.save_interval = save_interval
        self.staff_log_dir = staff_log_dir
        self.call_interval = call_interval
        self.random_seed = random_seed
        self.max_patients = max_patients
        self._results_lock = threading.Lock()
        self._last_save = 0.0

        # Each staff talks to their own patients, so no two of them may share a staff MAS
        mas = [{id(t.admin_staff_mas) for t in staff.values()} for staff in self.staff]
        if len(set().union(*mas)) != sum(len(m) for m in mas):
            raise ValueError('`task` must build new agents (a new HospitalMAS) on every call: each staff talks to their own patients.')
        if any(staff.keys() != self.task.keys() for staff in self.staff):
            raise ValueError('`task` must build the same tasks on every call.')

        # No-shows per visit type, drawn by the environment and rebooked through that visit type's scheduling task
        self.noshow = {visit_type: self.task[name].noshow for visit_type, name in Simulator.NOSHOW_TASKS.items()
                       if name in self.task and self.task[name].noshow['prob']}


    def _env_setup(self, random_seed: int, resume: bool) -> None:
        """
        Initialize environment-level random seeds; on a fresh FHIR-integrated run, delete the server's Appointment and
        Patient resources.

        Args:
            random_seed (int): Random seed.
            resume (bool): Whether resumed simulation or not.
        """
        random.seed(random_seed)
        np.random.seed(random_seed)

        if self.fhir_integration and not resume:
            fhir_manager = FHIRManager(self.fhir_url)
            appointment_entries = fhir_manager.read_all('Appointment')
            patient_entries = fhir_manager.read_all('Patient')
            fhir_manager.delete_all(appointment_entries, verbose=False)
            fhir_manager.delete_all(patient_entries, verbose=False)



    def _init_task(self, task: dict) -> dict[str, OutpatientTask]:
        """
        Validate the task dictionary (asserts each task's type and FHIR setting).

        Args:
            task (dict): Task dictionary.

        Returns:
            dict[str, OutpatientTask]: `task`, unchanged.
        """
        assert len(task), \
            colorstr("red", "At least one of `first_visit_intake`, `first_visit_scheduliing`, or `follow_up_visit_scheduling` must be provided.")

        if 'first_visit_intake' in task:
            assert isinstance(task['first_visit_intake'], OutpatientFirstIntake), \
                colorstr("red", "Wrong type of `first_visit_intake` task.")
        if 'first_visit_scheduling' in task:
            assert isinstance(task['first_visit_scheduling'], OutpatientFirstScheduling), \
                colorstr("red", "Wrong type of `first_visit_scheduling` task.")
            assert self.fhir_integration == task['first_visit_scheduling'].fhir_integration, \
                colorstr("red", "FHIR integration setting mismatch between Simulator and `first_visit_scheduling` task.")
        if 'follow_up_visit_scheduling' in task:
            assert isinstance(task['follow_up_visit_scheduling'], OutpatientFollowUpScheduling), \
                colorstr("red", "Wrong type of `follow_up_visit_scheduling` task.")
            assert self.fhir_integration == task['follow_up_visit_scheduling'].fhir_integration, \
                colorstr("red", "FHIR integration setting mismatch between Simulator and `follow_up_visit_scheduling` task.")
            
        if 'first_visit_intake' in task and 'follow_up_visit_scheduling' in task:
            assert 'first_visit_scheduling' in task, colorstr('red', '`first_visit_scheduling` simulation must be required.')
        
        return task
    
    
    def _shuffle_data(self, data: dict) -> None:
        """
        Shuffle the agent test data in place, keep the first `max_patients` patients, and (when applicable) split
        follow-ups into a pending pool that the run loop activates only after each patient's first-visit appointment
        has passed.

        Args:
            data (dict): An agent test data to simulate a hospital environmnet.
        """
        has_followup = 'follow_up_visit_scheduling' in self.task
        has_first = any(t in self.task for t in ['first_visit_intake', 'first_visit_scheduling'])
        limit = slice(self.max_patients)     # slice(None): every patient

        # Only follow-up visit case
        if has_followup and not has_first:
            followups = [x for x in data['agent_data'] if x[0]['visit_type'] == 'follow_up_visit']
            random.shuffle(followups)
            followups = followups[limit]
            data['agent_data'] = followups
            data['_pending_followups'] = {}
            data['_ready_followups'] = list(followups)
        
        # Only first-visit case
        elif has_first and not has_followup:
            data['agent_data'] = list(filter(lambda x: x[0]['visit_type'] == 'first_visit', data['agent_data']))
            random.shuffle(data['agent_data'])
            data['agent_data'] = data['agent_data'][limit]
            data['_pending_followups'] = {}
            data['_ready_followups'] = []
        
        # First-visit and follow-up viist cases
        else:
            first_list = [x for x in data['agent_data'] if x[0]['visit_type'] == 'first_visit']
            followup_list = [x for x in data['agent_data'] if x[0]['visit_type'] == 'follow_up_visit']
            random.shuffle(first_list)
            first_list = first_list[limit]
            kept = {gt['patient'] for gt, _ in first_list}
            followup_list = [x for x in followup_list if x[0]['patient'] in kept]
            data['agent_data'] = first_list
            data['_pending_followups'] = {gt['patient']: (gt, td) for gt, td in followup_list}
            data['_ready_followups'] = []


    @staticmethod
    def _promote_eligible_followups(pending: dict,
                                    ready: list,
                                    environment: HospitalEnvironment,
                                    processed_first_patients: set) -> None:
        """
        Promote pending follow-ups into the ready pool once the patient's first visit has finished, and drop those
        whose first visit will never produce a usable appointment (pools mutated in place).

        Args:
            pending (dict): Map of `patient_name -> (gt, test_data)` for follow-ups waiting on their corresponding first-visit.
            ready (list): Pool of `(gt, test_data)` follow-ups eligible for immediate scheduling. Newly-eligible entries are appended.
            environment (HospitalEnvironment): Provides `patient_schedules`, `current_time`, and `_utc_offset` used to evaluate eligibility.
            processed_first_patients (set): Patient names whose first-visit entry has already been popped from the first-visit queue. 
                                            Used to detect first-visit scheduling failures (popped, but no resulting `patient_schedules` entry).
        """
        if not pending:
            return

        scheduled_by_patient = {}
        for s in environment.patient_schedules:
            if s.get('visit_type') != 'first_visit':
                continue
            scheduled_by_patient.setdefault(s.get('patient'), []).append(s)

        for name in list(pending.keys()):
            entries = scheduled_by_patient.get(name, [])

            # Promote: first-visit appointment has finished
            if any(s.get('status') == SCHEDULE_STATUS['completed'] for s in entries):
                ready.append(pending.pop(name))
                continue

            # In flight: scheduled or in_progress, awaiting time advance, or missed with the rebooking call yet to come
            if any(s.get('status') not in (SCHEDULE_STATUS['cancelled'], SCHEDULE_STATUS['no_show'])
                   or (s.get('status') == SCHEDULE_STATUS['no_show']
                       and s['no_show']['rebook'] == NOSHOW_REBOOK_STATUS['pending'])
                   for s in entries):
                continue

            # Drop: all entries cancelled or missed without a new booking, or first-visit was processed but produced
            # no schedule (a deferred booking; a failed one has a virtual first visit, see `_simulate_patient`, unless
            # no slot before its call was free)
            if entries or name in processed_first_patients:
                pending.pop(name)


    @staticmethod
    def _advance_for_pending(pending: dict, environment: HospitalEnvironment) -> bool:
        """
        Advance `environment.current_time` past the earliest still-pending first-visit's end time so its follow-up can be promoted on the next iteration. 
        Capped at the simulation end (`_END_HOUR` on `_END_DATE`); only moves time forward.

        Args:
            pending (dict): Map of `patient_name -> (gt, test_data)` for follow-ups waiting on their first-visit.
            environment (HospitalEnvironment): Provides `patient_schedules`, `current_time`, `_utc_offset`, and `_END_HOUR`/`_END_DATE`. 
                                               Mutated in-place via `update_current_time(new_time=...)`.

        Returns:
            bool: True if `current_time` advanced (caller should retry promotion); False if no candidate falls within
                  the simulation window or `current_time` is already at the cap.
        """
        if not pending:
            return False

        sim_end_iso = get_iso_time(environment._END_HOUR, environment._END_DATE, environment._utc_offset)
        pending_names = set(pending.keys())
        candidate_ends = []
        for s in environment.patient_schedules:
            if s['visit_type'] == 'first_visit' and s['patient'] in pending_names and s['status'] in [SCHEDULE_STATUS['scheduled'], SCHEDULE_STATUS['in_progress']]:
                end_iso = get_iso_time(s['schedule'][-1], date=s['date'], utc_offset=environment._utc_offset)
                if not compare_iso_time(end_iso, sim_end_iso):
                    candidate_ends.append(end_iso)
        
        if not candidate_ends:
            return False

        target_dt = str_to_datetime(min(candidate_ends)) + timedelta(seconds=1)
        new_iso = target_dt.isoformat(timespec='seconds')
        if compare_iso_time(new_iso, sim_end_iso):
            new_iso = sim_end_iso
        if not compare_iso_time(new_iso, environment.current_time):
            return False

        environment.update_current_time(new_time=new_iso)
        return True


    @staticmethod
    def _seed_virtual_first_visit(gt: dict,
                                  agent_simulation_data: dict,
                                  environment: HospitalEnvironment,
                                  before: Optional[str] = None) -> bool:
        """
        Seed a synthetic, completed first visit in the attending doctor's earliest free aligned slot: for follow-up-only
        mode (advancing `current_time` past it if needed), or, with `before`, for a patient whose first visit the staff
        failed to book (a slot ending by then, the clock left as it is). No-op if the patient already has a first-visit
        entry.

        Args:
            gt (dict): Ground-truth follow-up data (`patient`, `attending_physician`, ...).
            agent_simulation_data (dict): Static simulation data; mutated to mark the chosen slot in `doctor[<name>]['schedule']`.
            environment (HospitalEnvironment): Mutated in-place — appends to `patient_schedules`,
                                               increments `booking_num`, advances `current_time`.
            before (Optional[str], optional): ISO time the slot must end by; None for any slot up to the end of the
                                              simulation. Defaults to None.

        Returns:
            bool: True if a first-visit is available (existing entry or new seed placed).
                  False if the doctor's calendar has no free slot in the window — caller should skip this patient.
        """
        # Follow-up patients with a prior first visit
        name = gt['patient']
        if any(s.get('patient') == name and s.get('visit_type') == 'first_visit'
               for s in environment.patient_schedules):
            return True

        # Follow-up patients without a prior first visit (only follow-up visit case)
        doctor = gt['attending_physician']
        doctor_info = agent_simulation_data['doctor'][doctor]
        department = doctor_info['department']
        time_unit = float(Decimal('1') / Decimal(str(doctor_info['capacity_per_hour'])))

        start_hour = environment._START_HOUR
        end_hour = environment._END_HOUR

        past_date, past_slot = None, None
        cur_dt = str_to_datetime(environment._DOCTOR_SCHEDULE_START_DATE)
        end_dt = str_to_datetime(environment._END_DATE)
        while cur_dt <= end_dt:
            date = cur_dt.strftime('%Y-%m-%d')
            if before is not None and date > before[:10]:
                break
            existing = doctor_info['schedule'].get(date, [])
            h = start_hour
            while True:
                next_h = float(Decimal(str(h)) + Decimal(str(time_unit)))
                if next_h > end_hour + 1e-9:
                    break
                if before is not None and compare_iso_time(get_iso_time(next_h, date=date, utc_offset=environment._utc_offset), before):
                    break
                slot = [h, next_h]
                if not any(slot[0] < e[1] - 1e-9 and e[0] < slot[1] - 1e-9 for e in existing):
                    past_date, past_slot = date, slot
                    break
                h = next_h
            if past_slot is not None:
                break
            cur_dt += timedelta(days=1)

        if past_slot is None:
            log(
                f"No free slot for virtual first-visit "
                f"(patient={name}, doctor={doctor}) {f'ending by {before}' if before else 'within simulation window'}; "
                f"skipping follow-up scheduling for this patient.",
                level='warning',
            )
            return False

        virtual = {
            'visit_type': 'first_visit',
            'patient': name,
            'attending_physician': doctor,
            'department': department,
            'date': past_date,
            'schedule': past_slot,
            'patient_intention': None,
            'preference': None,
            'preferred_doctor': None,
            'valid_from': None,
            'test': None,
            'last_updated_time': environment.current_time,
            'waiting_order': -1,
            'status': SCHEDULE_STATUS['completed'],
            'is_virtual': True,
        }
        with environment.state_lock:
            environment.patient_schedules.append(virtual)
            environment.booking_num[doctor] += 1
        doctor_info['schedule'].setdefault(past_date, []).append(past_slot)
        doctor_info['schedule'][past_date].sort()

        # Build and upload FHIR Patient + Appointment for the virtual seed when integrated.
        if environment.fhir_manager is not None:
            metadata = agent_simulation_data.get('metadata')
            department_data = agent_simulation_data.get('department')
            fhir_patient = DataConverter.data_to_patient({
                'metadata': metadata,
                'department': department_data,
                'patient': {
                    name: [{
                        'department': department,
                        'gender': gt['gender'],
                        'telecom': gt['telecom'],
                        'birthDate': gt['birthDate'],
                        'identifier': gt['identifier'],
                        'address': gt['address'],
                    }]
                }
            })[0]
            fhir_appointment = DataConverter.data_to_appointment({
                'metadata': metadata,
                'department': department_data,
                'patient': {
                    name: [{
                        'visit_type': 'first_visit',
                        'department': department,
                        'attending_physician': doctor,
                        'date': past_date,
                        'schedule': past_slot,
                    }]
                }
            })[0]
            environment.update_fhir({'Patient': fhir_patient, 'Appointment': fhir_appointment})

        # Advance current_time past the virtual first-visit so it is "completed" (one placed before a call already is)
        end_iso = get_iso_time(past_slot[-1], date=past_date, utc_offset=environment._utc_offset)
        if before is None and compare_iso_time(end_iso, environment.current_time):
            new_iso = (str_to_datetime(end_iso) + timedelta(seconds=1)).isoformat(timespec='seconds')
            environment.update_current_time(new_time=new_iso)
        else:
            environment.update_patient_status()

        return True


    @staticmethod
    def _resume_results(agent_simulation_data: dict, results_path: str) -> tuple[dict, dict, dict, list]:
        """
        Resume a previously saved simulation by aligning agent results.

        Args:
            agent_simulation_data (dict): Static agent test data for a simulation.
            results_path (str): Path to the JSON file containing the saved simulation results.

        Returns:
            tuple[dict, dict, dict, list]:
                - dict: Schedule updated static agent test data.
                - dict: Previously saved agent results.
                - dict: A dictionary containing patients that have already been processed for each task.
                - list: Virtual first-visit bookings seeded by the previous run, for the caller to
                        replay into the environment. Empty when the run seeded none, or when it
                        predates the sidecar.
        """
        # Load previous results
        agent_results = json_load(results_path)

        # Get patients that have already been processed for each task
        done_patients = dict()
        for task_name, result in agent_results.items():
            if task_name == 'first_visit_intake':
                done_patients[task_name] = {done['patient']['name'] for done in result['gt']}
            elif task_name == 'first_visit_scheduling':
                done_patients[task_name] = set()
                for done in result['gt']:
                    try:
                        done_patients[task_name].add(done['patient'])
                    except (KeyError, TypeError):
                        continue
            elif task_name == 'follow_up_visit_scheduling':
                done_patients[task_name] = set()
                for done in result['gt']:
                    try:
                        done_patients[task_name].add(done['patient_fv']['patient'])
                    except (KeyError, TypeError):
                        continue
        
        # Updated doctor schedules based on the resumed results
        if 'first_visit_scheduling' in agent_results:
            fixed_schedule = agent_simulation_data['doctor']
            statuses = [x for y in agent_results['first_visit_scheduling']['status'] for x in (y if isinstance(y, list) or isinstance(y, tuple) else [y])]
            preds = [x for y in agent_results['first_visit_scheduling']['pred'] for x in (y if isinstance(y, list) or isinstance(y, tuple) else [y])]
            for status, pred in zip(statuses, preds):
                if status and 'status' in pred and pred['status'] != SCHEDULE_STATUS['cancelled']:
                    fixed_schedule[pred['attending_physician']]['schedule'][pred['date']].append(pred['schedule'])
                    fixed_schedule[pred['attending_physician']]['schedule'][pred['date']].sort()
            
        if 'follow_up_visit_scheduling' in agent_results:
            fixed_schedule = agent_simulation_data['doctor']
            test_information = agent_simulation_data['test']
            device_to_schedule = {device: info['schedule'] for _, tests in test_information.items() for test in tests for device, info in test['devices'].items()}
            statuses = [x for y in agent_results['follow_up_visit_scheduling']['status'] for x in (y if isinstance(y, list) or isinstance(y, tuple) else [y])]
            preds = [x for y in agent_results['follow_up_visit_scheduling']['pred'] for x in (y if isinstance(y, list) or isinstance(y, tuple) else [y])]
            for status, pred in zip(statuses, preds):
                if status and 'status' in pred and pred['status'] != SCHEDULE_STATUS['cancelled']:
                    # Resume test-device schedule for follow-up patients (tests freed after a no-show stay free)
                    for entry in pred.get('test') or []:
                        if entry.get('status') == SCHEDULE_STATUS['cancelled']:
                            continue
                        device, date, slot = entry['device'], entry['date'], entry['schedule']
                        dev_schedule = device_to_schedule[device]
                        dev_schedule[date].append(slot)
                        dev_schedule[date].sort()
                    
                    # Resume doctor schedule for follow-up patients
                    if pred['schedule']:
                        fixed_schedule[pred['attending_physician']]['schedule'][pred['date']].append(pred['schedule'])
                        fixed_schedule[pred['attending_physician']]['schedule'][pred['date']].sort()
        
        # Re-block the doctor slots held by the previous run's virtual first-visits
        virtual_first_visits = agent_results.get(Simulator.VIRTUAL_FIRST_VISIT_KEY) or []
        fixed_schedule = agent_simulation_data['doctor']
        for virtual in virtual_first_visits:
            doctor_schedule = fixed_schedule[virtual['attending_physician']]['schedule']
            doctor_schedule.setdefault(virtual['date'], []).append(virtual['schedule'])
            doctor_schedule[virtual['date']].sort()

        for task, patients in done_patients.items():
            log(f"{task:<20}: {colorstr(len(patients))} patient(s) resumed")
        log(f"{'virtual first-visit':<20}: {colorstr(len(virtual_first_visits))} booking(s) resumed")

        return agent_simulation_data, agent_results, done_patients, virtual_first_visits


    @staticmethod
    def _save_agent_results(save_path: str, agent_results: dict, metadata: Optional[dict] = None) -> None:
        """
        Save the agent results in the columnar format, plus a grouped (one dict per record) view next to it.

        The columnar file is the source of truth (resume and evaluation read it); in the grouped view, columns of
        uneven length are padded with `None`.

        Args:
            save_path (str): Path to the columnar result JSON; the grouped view is saved as `<name>_grouped<ext>`.
            agent_results (dict): `{task: {key: [...]}}` columnar results.
            metadata (Optional[dict], optional): Run metadata stored under `_metadata` in both files. Defaults to None.
        """
        Simulator._write_agent_results(save_path, encode_non_finite(agent_results), metadata)


    @staticmethod
    def _write_agent_results(save_path: str, agent_results: dict, metadata: Optional[dict] = None) -> None:
        """
        Write results already made safe to save (see `encode_non_finite`) as `_save_agent_results` does.

        Args:
            save_path (str): Path to the columnar result JSON.
            agent_results (dict): Encoded `{task: {key: [...]}}` columnar results.
            metadata (Optional[dict], optional): Run metadata stored under `_metadata` in both files. Defaults to None.
        """
        columnar = {**agent_results, '_metadata': metadata} if metadata is not None else agent_results
        json_save_fast(save_path, columnar, atomic=True)     # Rewritten during the run (see `_checkpoint`)

        grouped = {}
        for task, columns in agent_results.items():
            if task.startswith('_'):    # Environment state, not a task's columnar result
                continue
            n = max((len(v) for v in columns.values()), default=0)
            grouped[task] = [
                {k: (v[i] if i < len(v) else None) for k, v in columns.items()}
                for i in range(n)
            ]
        if metadata is not None:
            grouped['_metadata'] = metadata
        root, ext = os.path.splitext(save_path)
        json_save_fast(f"{root}_grouped{ext}", grouped, atomic=True)


    def _collect_metadata(self, environment: HospitalEnvironment) -> dict:
        """
        Run metadata for the result files: the device operating window, the follow-up policies (``policies``) and
        metrics, the first-visit policies (``first_visit_policies``) and metrics (``first_visit_metrics``), and the
        evaluations of both tasks' configs (each None without the task). Values are cast to built-in types.

        Args:
            environment (HospitalEnvironment): The run's environment (operating window).

        Returns:
            dict: ``{'start_hour', 'end_hour', 'time_unit', 'policies', 'metrics', 'first_visit_policies',
                  'first_visit_metrics', 'evaluations'}``.
        """
        metadata = {
            'start_hour': environment._START_HOUR,
            'end_hour': environment._END_HOUR,
            'time_unit': environment._TIME_UNIT,
            'policies': None,
            'metrics': None,
            'first_visit_policies': None,
            'first_visit_metrics': None,
            'evaluations': None,
        }
        follow_up = getattr(self.task.get('follow_up_visit_scheduling'), 'policies', None)
        first_visit = getattr(self.task.get('first_visit_scheduling'), 'policies', None)
        if follow_up is not None:
            metadata['policies'] = follow_up.describe()
            metadata['metrics'] = follow_up.describe_metrics()
        if first_visit is not None:
            metadata['first_visit_policies'] = first_visit.describe()
            metadata['first_visit_metrics'] = first_visit.describe_metrics()
        evaluations = [e for stack in (follow_up, first_visit) if stack is not None for e in stack.describe_evaluations()]
        if follow_up is not None or first_visit is not None:
            metadata['evaluations'] = [e for i, e in enumerate(evaluations) if e not in evaluations[:i]]   # one listed for both tasks once
        return to_builtin_scalar(metadata)


    @staticmethod
    def _record_virtual_first_visits(agent_results: dict, environment: HospitalEnvironment) -> None:
        """
        Record the virtual first-visits this run seeded under `VIRTUAL_FIRST_VISIT_KEY`, so a resume restores the
        same calendar (they hold doctor slots no task predicted).

        Args:
            agent_results (dict): Columnar results about to be saved; mutated in place.
            environment (HospitalEnvironment): Environment whose `patient_schedules` are scanned.
        """
        virtual_first_visits = [s for s in environment.patient_schedules if s.get('is_virtual')]
        if virtual_first_visits:
            agent_results[Simulator.VIRTUAL_FIRST_VISIT_KEY] = virtual_first_visits


    def _merge_result(self, agent_results: dict, task_name: str, result: dict) -> None:
        """
        Append one task call's result columns to the results (under the results lock, as staff finish at once).

        Args:
            agent_results (dict): Columnar results; mutated in place.
            task_name (str): The task's name.
            result (dict): The call's result columns.
        """
        with self._results_lock:
            agent_results.setdefault(task_name, init_result_dict())
            for k in result:
                agent_results[task_name][k] += result[k]


    def _checkpoint(self, save_path: str, agent_results: dict, environment: HospitalEnvironment) -> None:
        """
        Save the results so far while a hospital is simulated, at most once every `save_interval` seconds, so that an
        interrupted run can resume from them (calls in progress are not in them yet).

        Args:
            save_path (str): Path to the columnar result JSON.
            agent_results (dict): Columnar results so far.
            environment (HospitalEnvironment): Hospital environment.
        """
        if time.monotonic() - self._last_save < self.save_interval:
            return

        # Copy under both locks: staff merge results and change the bookings the results hold
        with self._results_lock, environment.state_lock:
            snapshot = {task: columns if task.startswith('_') else {k: list(v) for k, v in columns.items()}
                        for task, columns in agent_results.items()}
            Simulator._record_virtual_first_visits(snapshot, environment)
            snapshot = encode_non_finite(snapshot)
        Simulator._write_agent_results(save_path, snapshot, metadata=self._collect_metadata(environment))
        self._last_save = time.monotonic()


    def _rebook_no_show(self,
                        staff: dict,
                        idx: int,
                        patient_data: dict,
                        agent_simulation_data: dict,
                        agent_results: dict,
                        environment: HospitalEnvironment,
                        verbose: bool = False) -> None:
        """
        Simulate the rebooking call of the patient who missed the booking at `idx` (through its visit type's scheduling
        task), append its result to that task's results, and close the request. Like a cancellation, the call is an
        event, not a visit.

        Args:
            staff (dict): The tasks of the staff taking the call.
            idx (int): Index of the no-show booking in `environment.patient_schedules`.
            patient_data (dict): `{visit type: {patient_name: (gt, test_data)}}` of the run's patients.
            agent_simulation_data (dict): Static simulation data; its doctor / test schedules are updated in place.
            agent_results (dict): Columnar results; mutated in place.
            environment (HospitalEnvironment): Hospital environment.
            verbose (bool, optional): Whether to print detailed logs. Defaults to False.
        """
        missed = environment.patient_schedules[idx]
        task = staff[Simulator.NOSHOW_TASKS[missed['visit_type']]]
        data_pair = patient_data[missed['visit_type']][missed['patient']]
        result = task(data_pair, agent_simulation_data, agent_results, environment, verbose, noshow_idx=idx)
        environment.close_rebook(idx)
        self._merge_result(agent_results, task.name, result)


    def _simulate_patient(self,
                          staff: dict,
                          gt: dict,
                          test_data: dict,
                          agent_simulation_data: dict,
                          agent_results: dict,
                          done_patients: dict,
                          environment: HospitalEnvironment,
                          verbose: bool = False) -> bool:
        """
        Run a patient's tasks for their visit with one staff (first visit: intake, then scheduling; follow-up:
        scheduling), skipping those a resumed run already did, and append each result as it comes.

        Args:
            staff (dict): The tasks of the staff taking the patient.
            gt (dict): The patient's ground truth.
            test_data (dict): The patient's simulation data.
            agent_simulation_data (dict): Static simulation data; its doctor / test schedules are updated in place.
            agent_results (dict): Columnar results; mutated in place.
            done_patients (dict): ``{task name: patient names}`` a resumed run already did.
            environment (HospitalEnvironment): Hospital environment.
            verbose (bool, optional): Whether to print detailed logs. Defaults to False.

        Returns:
            bool: Whether any task ran for the patient.
        """
        # Make a task queue
        task_queue = list()
        if test_data['visit_type'] == 'first_visit':
            if 'first_visit_intake' in staff:
                task_queue.append(staff['first_visit_intake'])
            if 'first_visit_scheduling' in staff:
                task_queue.append(staff['first_visit_scheduling'])
        elif test_data['visit_type'] == 'follow_up_visit':
            if 'follow_up_visit_scheduling' in staff:
                task_queue.append(staff['follow_up_visit_scheduling'])

        simulated, ran = False, set()
        for task in task_queue:
            if task.name in done_patients and gt['patient'] in done_patients[task.name]:
                continue

            # Seed a virtual past first-visit when running follow-up only (holding the doctor whose calendar it takes)
            if task.name == 'follow_up_visit_scheduling':
                with environment.reserve([('doctor', gt['attending_physician'])]):
                    seeded = Simulator._seed_virtual_first_visit(gt, agent_simulation_data, environment)
                if not seeded:
                    continue

            # Simulation results (scheduling carries on the intake's conversation only when the intake ran
            # here, not before a resume)
            handover = {'intake_executed': 'first_visit_intake' in ran} if task.name == 'first_visit_scheduling' else {}
            result = task((gt, test_data), agent_simulation_data, agent_results, environment, verbose, **handover)
            simulated = True
            ran.add(task.name)
            self._merge_result(agent_results, task.name, result)

            # A first visit the staff failed to book: the patient is taken to be sent to the right department and seen
            # anyway (outside the simulation), so a virtual first visit before this call lets their follow-up go on
            if task.name == 'first_visit_scheduling' and not result['status'][-1]:
                follow_up = agent_simulation_data.get('_pending_followups', {}).get(gt['patient'])
                if follow_up is not None:
                    with environment.reserve([('doctor', follow_up[0]['attending_physician'])]):
                        Simulator._seed_virtual_first_visit(follow_up[0], agent_simulation_data, environment,
                                                            before=environment.current_time)
        return simulated


    @staticmethod
    def _next_call(environment: HospitalEnvironment, first_queue: list, ready: list, busy: set) -> Optional[dict]:
        """
        The next call for a free staff: a pending no-show rebooking call first (a patient who missed their booking
        calls before the next patient comes in), else a patient drawn from the first-visit queue and the ready
        follow-ups in proportion to their sizes. Patients already in a call are left for later.

        Args:
            environment (HospitalEnvironment): Hospital environment.
            first_queue (list): First-visit `(gt, test_data)` pairs not yet simulated; a chosen one is popped.
            ready (list): Follow-up `(gt, test_data)` pairs eligible now; a chosen one is popped.
            busy (set): Names of the patients in a call.

        Returns:
            Optional[dict]: ``{'kind': 'rebook', 'idx', 'patient', 'visit_type'}`` or ``{'kind': 'patient', 'gt',
                            'test_data', 'patient', 'visit_type'}``; None when no call can be made now.
        """
        def available(name: str) -> bool:
            return name not in busy and not environment.claimed_by_other(name)

        for idx in environment.pending_rebooks():
            missed = environment.patient_schedules[idx]
            if available(missed['patient']):
                return {'kind': 'rebook', 'idx': idx, 'patient': missed['patient'], 'visit_type': missed['visit_type']}

        free_ready = [k for k, (gt, _) in enumerate(ready) if available(gt['patient'])]
        if not first_queue and not free_ready:
            return None

        n_first, n_ready = len(first_queue), len(free_ready)
        pick_followup = bool(free_ready) and (n_first == 0 or random.random() < n_ready / (n_first + n_ready))
        gt, test_data = ready.pop(free_ready[random.randrange(n_ready)]) if pick_followup else first_queue.pop(0)
        return {'kind': 'patient', 'gt': gt, 'test_data': test_data, 'patient': gt['patient'], 'visit_type': test_data['visit_type']}


    @staticmethod
    def _init_staff_thread(context: Context) -> None:
        """
        Give a staff thread the decimal context of the thread that runs the simulator (time slots rely on its precision).

        Args:
            context (Context): The context to copy.
        """
        setcontext(context.copy())


    @staticmethod
    def _call_label(call: dict) -> str:
        """
        What a call is, for the logs.

        Args:
            call (dict): A call (see `_next_call`).

        Returns:
            str: ``<patient> (<visit type>)``, or ``<patient> (<visit type> no-show rebooking)``.
        """
        rebook = ' no-show rebooking' if call['kind'] == 'rebook' else ''
        return f"{call['patient']} ({call['visit_type']}{rebook})"


    @staticmethod
    def _in_call(environment: HospitalEnvironment,
                 staff: int,
                 call: dict,
                 owner: object,
                 clock: str,
                 fn: Callable,
                 *args) -> bool:
        """
        Run a call in a staff thread, logged as the staff (see `staff_scope`, `HospitalEnvironment.call_scope`).

        Args:
            environment (HospitalEnvironment): Hospital environment.
            staff (int): The staff taking the call.
            call (dict): The call (see `_next_call`).
            owner (object): The call's token, which holds the claim on its patient.
            clock (str): ISO time the call starts at.
            fn (Callable): The call, run with `args`.
            *args (Any): Arguments of `fn`.

        Returns:
            bool: What `fn` returns.
        """
        with staff_scope(staff), environment.call_scope(owner, clock):
            log(f'[CALL] {Simulator._call_label(call)} at {clock}', color=True)
            return fn(*args)


    def _report_load(self, agent_simulation_data: dict, hospital_name: str) -> None:
        """
        Log the load of a hospital's doctors and devices by the patients this run simulates, with its clock settings
        and its follow-up policies' capacity protection (see `log_load_report`).

        Args:
            agent_simulation_data (dict): Shuffled simulation data (see `_shuffle_data`).
            hospital_name (str): Hospital name, for the messages.
        """
        visits = agent_simulation_data['agent_data']
        first = [x for x in visits if x[0]['visit_type'] == 'first_visit']
        follow = [x for x in visits if x[0]['visit_type'] == 'follow_up_visit'] + \
            list(agent_simulation_data['_pending_followups'].values()) + list(agent_simulation_data['_ready_followups'])
        loads = estimate_load(
            agent_simulation_data,
            demands_from_agent_data(first, follow),
            start_day_before=self.simulation_start_day_before,
            call_interval=self.call_interval,
            protection_ratio=protection_ratio(getattr(self.task.get('follow_up_visit_scheduling'), 'policies', None)),
        )
        log_load_report(loads, hospital_name, len(first) or len(follow), self.call_interval)


    def _simulate_hospital(self,
                           agent_simulation_data: dict,
                           agent_results: dict,
                           done_patients: dict,
                           environment: HospitalEnvironment,
                           save_path: str,
                           verbose: bool = False,
                           on_progress: Optional[Callable[[dict], None]] = None) -> None:
        """
        Simulate one hospital's patients and no-show rebooking calls until none is left. Each free staff takes the
        next call (see `_next_call`); with one staff, calls run one after another in this thread, with more, in staff
        threads, each claiming its patient and starting at the hospital time it is made. A follow-up joins the ready
        pool once its first visit has finished, and when only pending follow-ups are left, the clock jumps ahead.

        Args:
            agent_simulation_data (dict): Shuffled static simulation data (see `_shuffle_data`).
            agent_results (dict): Columnar results; mutated in place.
            done_patients (dict): ``{task name: patient names}`` a resumed run already did.
            environment (HospitalEnvironment): Hospital environment.
            save_path (str): Path to the columnar result JSON (saved as the calls finish, see `_checkpoint`).
            verbose (bool, optional): Whether to print detailed logs. Defaults to False.
            on_progress (Optional[Callable[[dict], None]], optional): Called after each patient with ``{'done',
                'total', 'visits', 'visit_type', 'simulated'}`` (see `run`). Defaults to None.
        """
        first_queue = [x for x in agent_simulation_data['agent_data'] if x[0]['visit_type'] == 'first_visit']
        pending = dict(agent_simulation_data.get('_pending_followups', {}))
        ready = list(agent_simulation_data.get('_ready_followups', []))
        patient_data = {   # For the no-show rebooking calls
            'first_visit': {gt['patient']: (gt, test_data) for gt, test_data in first_queue},
            'follow_up_visit': {gt['patient']: (gt, test_data) for gt, test_data in [*pending.values(), *ready]},
        }
        processed_first_patients = set(done_patients.get('first_visit_scheduling', set()))
        total = len(first_queue) + len(pending) + len(ready)
        visits = {'first_visit': {'done': 0, 'total': len(first_queue)},
                  'follow_up_visit': {'done': 0, 'total': len(pending) + len(ready)}}
        index = 0

        def run_call(staff: dict, call: dict) -> bool:
            if call['kind'] == 'rebook':
                self._rebook_no_show(staff, call['idx'], patient_data, agent_simulation_data, agent_results, environment, verbose)
                return True
            return self._simulate_patient(staff, call['gt'], call['test_data'], agent_simulation_data, agent_results,
                                          done_patients, environment, verbose)

        def finish(call: dict, simulated: bool) -> None:
            nonlocal index
            if call['kind'] == 'patient':
                if call['visit_type'] == 'first_visit':
                    processed_first_patients.add(call['patient'])
                index += 1
                visits[call['visit_type']]['done'] += 1
                if on_progress is not None:
                    on_progress({'done': index, 'total': total, 'visits': {k: dict(v) for k, v in visits.items()},
                                 'visit_type': call['visit_type'], 'simulated': simulated})
            self._checkpoint(save_path, agent_results, environment)

        free, in_flight = list(range(self.num_staff)), {}     # Staff free to take a call; {future: (staff, call)}
        pool = ThreadPoolExecutor(max_workers=self.num_staff, thread_name_prefix='staff',
                                  initializer=Simulator._init_staff_thread, initargs=(getcontext().copy(),)) \
            if self.num_staff > 1 else None
        self._last_save = time.monotonic()
        try:
            while True:
                Simulator._promote_eligible_followups(pending, ready, environment, processed_first_patients)

                # A free staff takes the next call: here and now with one staff, in their thread with more
                call = Simulator._next_call(environment, first_queue, ready, {c['patient'] for _, c in in_flight.values()}) \
                    if free else None
                if call is not None:
                    environment.advance_for_call()     # A call comes in (with `call_interval`; bookings move the clock otherwise)
                    staff = free.pop(0)
                    if pool is None:
                        finish(call, run_call(self.staff[staff], call))
                        free.append(staff)
                    else:
                        owner = object()
                        environment.claim(call['patient'], owner)
                        future = pool.submit(Simulator._in_call, environment, staff, call, owner, environment.current_time,
                                             run_call, self.staff[staff], call)
                        in_flight[future] = (staff, call)
                        log(f'[staff {staff}] {Simulator._call_label(call)} started')
                    continue

                # Every staff is busy or no call can be made until one finishes
                if in_flight:
                    done, _ = wait(in_flight, return_when=FIRST_COMPLETED)
                    for future in done:
                        staff, call = in_flight.pop(future)
                        free.append(staff)
                        finish(call, future.result())
                        count = f' ({index}/{total})' if call['kind'] == 'patient' else ''
                        log(f'[staff {staff}] {Simulator._call_label(call)} finished{count}')
                    continue

                if pending and Simulator._advance_for_pending(pending, environment):
                    continue
                break
        finally:
            if pool is not None:
                if in_flight:
                    log(f'Waiting for the {len(in_flight)} call(s) in progress to finish..', level='warning')
                pool.shutdown(wait=True)


    def run(self,
            simulation_data_path: Union[str, list[str]],
            output_dir: str,
            resume: bool = False,
            verbose: bool = False,
            on_patient: Optional[Callable[[dict], None]] = None) -> None:
        """
        Run the agent-based hospital administrative simulation, with `num_staff` staff taking patients' calls at once.
        A hospital's results are saved while it is simulated (see `save_interval`) and at its end. On an error or an
        interruption (Ctrl+C, a stop), the calls in progress finish, the results so far are saved (so `resume` can
        continue) and the exception is re-raised.

        Args:
            simulation_data_path (Union[str, list[str]]): Agent data files or folders (see `agent_data_files`), one hospital per file.
            output_dir (str): Directory to store simulation results.
            resume (bool, optional): Whether to resume a previous simulation if result files exist. Defaults to False.
            verbose (bool, optional): Whether to print detailed logs during task execution. Defaults to False.
            on_patient (Optional[Callable[[dict], None]], optional): Called after each patient with the progress:
                ``{'hospital', 'hospital_index', 'hospitals', 'done', 'total', 'visits', 'visit_type', 'simulated'}``
                (`done` and `total` count this hospital's visits, a patient's follow-up included; `visits` splits
                them by visit type, ``{visit type: {'done', 'total'}}``; `total` is the plan, a follow-up whose first
                visit never happens is not simulated; `simulated` is False when no task ran for the patient, e.g. one
                a resumed run already did). With several staff, `done` counts the patients whose call has finished.
                Defaults to None.
        """
        # Initialize environment
        self._env_setup(self.random_seed, resume)
        
        # Load agent simulation data
        agent_simulation_data_files = agent_data_files(simulation_data_path)

        agent_results, environment, save_path = dict(), None, None

        try:
            os.makedirs(output_dir, exist_ok=True)

            # Data per hospital
            for hospital_index, path in enumerate(agent_simulation_data_files):
                agent_simulation_data = json_load(path)
                agent_results, done_patients = dict(), dict()
                self._shuffle_data(agent_simulation_data)
                environment = HospitalEnvironment(
                    agent_simulation_data,
                    self.fhir_url,
                    self.fhir_max_connection_retries,
                    self.simulation_start_day_before,
                    noshow=self.noshow,
                    call_interval=self.call_interval,
                )
                if self.num_staff > 1:
                    environment.enable_concurrency()
                basename = os.path.splitext(os.path.basename(path))[0]
                save_path = os.path.join(output_dir, f'{basename}_result.json')
                log(f'{basename} simulation started..', color=True)

                # Resume the results and the virtual hospital environment
                if resume and os.path.exists(save_path):
                    agent_simulation_data, agent_results, done_patients, virtual_first_visits = \
                        Simulator._resume_results(agent_simulation_data, save_path)
                    environment.resume(agent_results, virtual_first_visits=virtual_first_visits)

                # How loaded the doctors and devices are by the patients simulated here
                self._report_load(agent_simulation_data, basename)

                # Data per patient (each staff logging to their own file, when they have a folder)
                hospital = {'hospital': basename, 'hospital_index': hospital_index, 'hospitals': len(agent_simulation_data_files)}
                staff_logs = [os.path.join(self.staff_log_dir, f'{basename}_staff_{i}.out') for i in range(self.num_staff)] \
                    if self.num_staff > 1 and self.staff_log_dir is not None else []
                if staff_logs:
                    log(f'Each staff logs to {os.path.join(self.staff_log_dir, f"{basename}_staff_<i>.out")}')
                with staff_log_files(staff_logs):
                    self._simulate_hospital(
                        agent_simulation_data, agent_results, done_patients, environment, save_path, verbose,
                        on_progress=(lambda progress: on_patient({**hospital, **progress})) if on_patient is not None else None,
                    )

                # Logging the results
                Simulator._record_virtual_first_visits(agent_results, environment)
                for task_name, result in agent_results.items():
                    if task_name.startswith('_'):    # Environment state, not a task's result
                        continue
                    if task_name == 'first_visit_intake':
                        statuses = [all(intake_status(s).values()) for s in result['status']]
                        status_codes = ['/'.join(intake_status(s).values()) for s in result['status_code']]
                    else:
                        statuses = result['status']
                        status_codes = result['status_code']
                    correctness = [x for y in statuses for x in (y if isinstance(y, list) or isinstance(y, tuple) else [y])]
                    status_code = [x for y in status_codes for x in (y if isinstance(y, list) or isinstance(y, tuple) else [y])]
                    accuracy = sum(correctness) / len(correctness)
                    log(f'{basename} - {task_name} task results..', color=True)
                    log(f'   - accuracy: {accuracy:.3f}, length: {len(correctness)}, status_code: {status_code}')

                self._save_agent_results(save_path, agent_results, metadata=self._collect_metadata(environment))

            log(f"Agent completed the tasks successfully", color=True)

        except BaseException as e:    # interruptions too (KeyboardInterrupt and the like), which `except Exception` misses
            if len(agent_results):
                metadata = None
                if environment is not None:
                    Simulator._record_virtual_first_visits(agent_results, environment)
                    metadata = self._collect_metadata(environment)
                self._save_agent_results(save_path, agent_results, metadata=metadata)
            if isinstance(e, Exception):
                log(f"Error occured while execute the tasks: {e}", level='error')
            else:
                log(f"Interrupted ({type(e).__name__}); the results so far are saved", level='warning')
            raise
