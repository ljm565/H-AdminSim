import random
from decimal import getcontext
from importlib import resources
from dotenv import load_dotenv, find_dotenv
from typing import Union, Optional, TYPE_CHECKING

from patientsim import PatientAgent

from h_adminsim.task.op_task import OutpatientTask
from h_adminsim.tools.sanity_checker import SanityChecker
from h_adminsim.simulation.opfu_scheduling_simulation import OPFUSchedulingSimulation
from h_adminsim.policy.stack import PolicyStack
from h_adminsim.policy.builder import load_policy_config
from h_adminsim.registry.variables import SCHEDULE_STATUS
from h_adminsim.registry.phrases import OPFU_PREFERENCE_PHRASE_PATIENT
from h_adminsim.utils import colorstr, log
from h_adminsim.utils.common_utils import (
    iso_to_date,
    run_with_retry,
    init_result_dict,
    describe_unavailable,
    convert_time_to_segment,   
)
from h_adminsim.utils.fhir_utils import (
    get_individual_id,
    get_appointment_id, 
    get_healthcareservice_id, 
)
from h_adminsim.utils.mas_utils import init_task_models
from h_adminsim.utils.policy_utils import followup_patient_records, available_patient_fields

if TYPE_CHECKING:
    from h_adminsim.pipeline.h_mas import HospitalMAS
    from h_adminsim.environment.hospital import HospitalEnvironment



class OutpatientFollowUpScheduling(OutpatientTask):
    def __init__(self, 
                 patient_model: str,
                 admin_staff_mas: "HospitalMAS",
                 schedule_cancellation_prob: float = 0.05,
                 request_early_schedule_prob: float = 0.1,
                 noshow_prob: float = 0.0,
                 noshow_rebook_prob: float = 0.5,
                 noshow_max_per_patient: int = 1,
                 preference_rejection_prob: float = 0.3,
                 preference_rejection_prob_decay: float = 0.5,
                 fhir_integration: bool = False,
                 scheduling_max_inference: int = 5,
                 scheduling_strategy: str = 'tool_calling',
                 max_retries: int = 8,
                 patient_vllm_endpoint: Optional[str] = None,
                 policy_config: Optional[Union[str, list]] = None,
                 policies: Optional[PolicyStack] = None):
        """
        Set up the follow-up scheduling task.

        Args:
            patient_model (str): The patient agent's model.
            admin_staff_mas (HospitalMAS): The staff MAS (must have a ``follow_up_visit_scheduling`` agent).
            schedule_cancellation_prob (float, optional): Per-patient probability of a test cancellation event. Defaults to 0.05.
            request_early_schedule_prob (float, optional): Per-patient probability of a rescheduling request. Defaults to 0.1.
            noshow_prob (float, optional): Probability that a patient misses a whole follow-up booking, drawn when the
                                           clock reaches its first appointment. Defaults to 0.0.
            noshow_rebook_prob (float, optional): Probability that a patient who missed a follow-up booking calls to
                                                  rebook; one who does not leaves the rest of it unused. Defaults to 0.5.
            noshow_max_per_patient (int, optional): Follow-up bookings a patient may miss. Defaults to 1.
            preference_rejection_prob (float, optional): Initial probability the patient rejects a proposal. Defaults to 0.3.
            preference_rejection_prob_decay (float, optional): Factor applied to that probability after each rejection. Defaults to 0.5.
            fhir_integration (bool, optional): Whether to sync with a FHIR server. Defaults to False.
            scheduling_max_inference (int, optional): Maximum number of scheduling dialogue turns. Defaults to 5.
            scheduling_strategy (str, optional): ``'reasoning'`` or ``'tool_calling'``. Defaults to 'tool_calling'.
            max_retries (int, optional): Retries of a failed LLM simulation. Defaults to 8.
            patient_vllm_endpoint (Optional[str], optional): vLLM endpoint of the patient model. Defaults to None.
            policy_config (Optional[Union[str, list]], optional): Follow-up policy config file(s) in priority order
                                                                  (``schedule_task.opfu_policy_config``); every policy
                                                                  must serve a follow-up hook. Defaults to None.
            policies (Optional[PolicyStack], optional): Ready-made policies, instead of `policy_config`. With neither,
                                                        the default (patient-side) policies are used. Defaults to None.

        Raises:
            ValueError: If both `policy_config` and `policies` are given.
        """
        super().__init__()

        # Initialize variables
        getcontext().prec = 10
        dotenv_path = find_dotenv(usecwd=True)
        load_dotenv(dotenv_path, override=True)
        self.name = 'follow_up_visit_scheduling'
        self.patient_model, self.patient_vllm_endpoint, self.patient_use_vllm \
            = init_task_models(patient_model, patient_vllm_endpoint)
        self.admin_staff_mas = admin_staff_mas
        
        # Scheduling parameters
        self.schedule_cancellation_prob = schedule_cancellation_prob
        self.request_early_schedule_prob = request_early_schedule_prob
        self.noshow = self.noshow_config(noshow_prob, noshow_rebook_prob, noshow_max_per_patient)
        self.preference_rejection_prob = preference_rejection_prob
        self.preference_rejection_prob_decay = preference_rejection_prob_decay

        # Scheduling policies: from a policy config path or a ready-made `PolicyStack` (neither -> default patient-side)
        if policies is not None and policy_config is not None:
            raise ValueError(colorstr("red", "Pass either `policy_config` or `policies`, not both."))
        self.policy_config = policy_config
        self.policies = policies if policies is not None else load_policy_config(policy_config, 'follow_up_visit')
        self._patient_records_cache, self._patient_records_source_cache = {}, None

        # Others
        self.fhir_integration = fhir_integration
        self.max_retries = max_retries
        self.max_inferences = scheduling_max_inference
        self.scheduling_strategy = scheduling_strategy
        assert self.scheduling_strategy in ['reasoning', 'tool_calling'], \
            colorstr("red", 'Scheduling strategy must be either `reasoning` or `tool_calling`')
        self.schedule_patient_system_prompt_path = str(resources.files("h_adminsim.assets.prompts").joinpath('follow_up_visit_scheduling/opfu_schedule_patient_system.txt'))
        self.cancel_patient_system_prompt_path = str(resources.files("h_adminsim.assets.prompts").joinpath('follow_up_visit_scheduling/opfu_cancel_patient_system.txt'))
        self.reschedule_patient_system_prompt_path = str(resources.files("h_adminsim.assets.prompts").joinpath('follow_up_visit_scheduling/opfu_reschedule_patient_system.txt'))
        self.noshow_rebook_patient_system_prompt_path = str(resources.files("h_adminsim.assets.prompts").joinpath('follow_up_visit_scheduling/opfu_noshow_rebook_patient_system.txt'))
        self.patient_reasoning_kwargs = {'reasoning_effort': 'low'} if 'gpt-5' in self.patient_model.lower() else {}
        self.staff_reasoning_kwargs = {'reasoning_effort': 'low'} if 'gpt-5' in self.admin_staff_mas.get_agent(self.name).model.lower() else {}

    
    def _init_simulation(self,
                         system_prompt_path: str,
                         environment: "HospitalEnvironment",
                         additional_patient_conditions: dict = {}) -> OPFUSchedulingSimulation:
        """
        Initialize an outpatient follow-up scheduling simulation.

        Args:
            system_prompt_path (str): Path to the system prompt used to initialize the patient agent.
            environment (HospitalEnvironment): Hospital environment configuration for the simulation.
            additional_patient_conditions (dict, optional): Additional patient-specific conditions for simulation control.
                                                            Defaults to {}.

        Returns:
            OPFUSchedulingSimulation: Configured follow-up scheduling simulation instance.
        """
        patient_agent = PatientAgent(
            self.patient_model,
            'outpatient',
            use_vllm=self.patient_use_vllm,
            vllm_endpoint=self.patient_vllm_endpoint,
            system_prompt_path=system_prompt_path,
            log_verbose=False,
            additional_patient_conditions=additional_patient_conditions,
            temperature=0 if not 'gpt-5' in self.patient_model.lower() else 1
        )
        sim_environment = OPFUSchedulingSimulation(
            patient_agent=patient_agent, 
            admin_staff_mas=self.admin_staff_mas, 
            metadata=self._metadata,
            department_data=self._department_data,
            environment=environment,
            scheduling_strategy=self.scheduling_strategy,
            preference_rejection_prob=self.preference_rejection_prob,
            preference_rejection_prob_decay=self.preference_rejection_prob_decay,
            fhir_integration=self.fhir_integration,
            sanity_checker=self.sanity_checker,
            policies=self.policies,
            patient_records=self._patient_records_cache,
        )
        return sim_environment


    def _load_patient_records(self, agent_test_data: dict) -> None:
        """
        Build the follow-up patients' records exposed to policies as `ctx.patient`, once per hospital's agent data, and
        check that the data provides every patient field the policies require.

        Args:
            agent_test_data (dict): One hospital's agent data.
        """
        # If cached
        if self._patient_records_source_cache is agent_test_data:
            return
        
        records = followup_patient_records(agent_test_data)
        if records:
            self.policies.check_patient_fields(available_patient_fields(records.values()),
                                               where=f"Agent data of {agent_test_data.get('metadata', {}).get('hospital_name', 'the hospital')}")
        self._patient_records_cache, self._patient_records_source_cache = records, agent_test_data


    def _get_first_visit_patient_information(self, 
                                             gt: dict, 
                                             environment: "HospitalEnvironment") -> tuple[int, Optional[dict]]:
        """
        Find the patient's completed first-visit booking in the environment.

        Args:
            gt (dict): Ground truth data of a patient.
            environment (HospitalEnvironment): Hospital environment.

        Returns:
            tuple[int, Optional[dict]]: The booking's index in `patient_schedules` and the booking, or ``(-1, None)``.
        """
        name = gt['patient']
        for idx, fv_schedule in enumerate(environment.patient_schedules):
            if fv_schedule['visit_type'] == 'first_visit' and fv_schedule['patient'] == name and fv_schedule['status'] == SCHEDULE_STATUS['completed']:
                return idx, fv_schedule
        return -1, None
    

    def _book_schedule(self,
                       status: bool,
                       prediction: dict,
                       doctor_information: dict,
                       test_information: dict,
                       environment: "HospitalEnvironment") -> None:
        """
        Book a follow-up prediction: append each test's device slot + the follow-up consultation slot, then sync the env.
        A deferred booking (no test fit the booking period) books nothing.

        Args:
            status (bool): Whether the scheduling task was successful. If True, FHIR resources may be updated.
            prediction (dict): The follow-up booking to apply.
            doctor_information (dict): Doctor schedules to update in place.
            test_information (dict): Test device schedules to update in place.
            environment (HospitalEnvironment): Hospital environment.
        """
        status = status and prediction.get('status') != SCHEDULE_STATUS['deferred']
        if status:
            device_to_schedule = {device: info['schedule'] for _, tests in test_information.items() for test in tests for device, info in test['devices'].items()}
            
            # Test schedule
            for entry in prediction.get('test') or []:
                device, date, slot = entry['device'], entry['date'], entry['schedule']
                device_to_schedule[device][date].append(slot)
                device_to_schedule[device][date].sort()
            
            # Follow-up visit consultation
            if prediction['schedule']:
                doctor_information[prediction['attending_physician']]['schedule'][prediction['date']].append(prediction['schedule'])
                doctor_information[prediction['attending_physician']]['schedule'][prediction['date']].sort()
        
        self.update_env(
            status=status, 
            prediction=prediction, 
            environment=environment
        )


    @staticmethod
    def _cancellable(schedule: dict) -> bool:
        """
        Whether a patient may call to cancel a booking: a follow-up booking that carries prescribed tests ('not_yet'
        covers bookings whose follow-up slot was out of range).

        Args:
            schedule (dict): A booking in `patient_schedules`.

        Returns:
            bool: True if the booking can be cancelled.
        """
        return schedule['visit_type'] == 'follow_up_visit' \
            and schedule['status'] in (SCHEDULE_STATUS['scheduled'], SCHEDULE_STATUS['not_yet']) \
            and bool(schedule.get('test'))


    @staticmethod
    def _reschedulable(schedule: dict, waiting_list: list) -> bool:
        """
        Whether a patient may call to move a booking earlier: a cancellable one (see `_cancellable`) whose every test is
        still scheduled (none performed) and that is not already waiting.

        Args:
            schedule (dict): A booking in `patient_schedules`.
            waiting_list (list): `HospitalEnvironment.waiting_list`.

        Returns:
            bool: True if the booking can be moved.
        """
        return OutpatientFollowUpScheduling._cancellable(schedule) \
            and all(t.get('status') == SCHEDULE_STATUS['scheduled'] for t in schedule['test']) \
            and all(schedule != s[1] for s in waiting_list)


    def cancellation_request(self,
                             doctor_information: dict,
                             test_information: dict,
                             environment: "HospitalEnvironment",
                             idx: Optional[int] = None,
                             verbose: bool = False) -> tuple[dict, dict, Optional[dict]]:
        """
        Cancel all of a patient's scheduled tests.

        Args:
            doctor_information (dict): A dictionary containing information about the doctor(s) involved,
                                       including availability and other relevant details.
            test_information (dict): A dictionary containing test device schedules.
            environment (HospitalEnvironment): Hospital environment.
            idx (Optional[int], optional): Specific patient schedule index (None -> a random follow-up booking with
                                           tests). Defaults to None.
            verbose (bool, optional): Whether logging the each result or not. Defaults to False.

        Returns:
            tuple[dict, dict, Optional[dict]]: Updated doctor information, test information, and the result dictionary
                                               (None if nothing to cancel).
        """
        picked = idx is None
        if picked:
            candidate_idx = environment.unclaimed([i for i, schedule in enumerate(environment.patient_schedules)
                                                   if OutpatientFollowUpScheduling._cancellable(schedule)])
            idx = random.choice(candidate_idx) if len(candidate_idx) else -1

        if idx >= 0:
            # Ground-truth cancelled booking
            cancelled_schedule = environment.patient_schedules[idx]
            patient = cancelled_schedule['patient']
            doctor = cancelled_schedule['attending_physician']
            with environment.engage(patient, environment.booking_resources(cancelled_schedule)) as held:
                # Another call took the patient on, or changed the booking, since it was picked
                if not held or (picked and not OutpatientFollowUpScheduling._cancellable(cancelled_schedule)):
                    return doctor_information, test_information, None

                # Initialize simulation environment for cancellation
                sim_environment = self._init_simulation(
                    system_prompt_path=self.cancel_patient_system_prompt_path,
                    environment=environment,
                    additional_patient_conditions={
                        'patient_name': patient,
                        'doctor_name': doctor,
                    }
                )

                # Test cancellation simulation
                doctor_information, test_information, result_dict = run_with_retry(
                    sim_environment.test_canceling_simulate,
                    gt_idx=idx,
                    doctor_information=doctor_information,
                    test_device_information=test_information,
                    patient_schedules=environment.patient_schedules,
                    verbose=verbose,
                    max_inferences=self.max_inferences,
                    patient_kwargs=self.patient_reasoning_kwargs,
                    staff_kwargs=self.staff_reasoning_kwargs,
                    max_retries=self.max_retries,
                )

                # Successfully cancelled
                if result_dict['status'][0] is not False:   # No GT and correct case
                    # Update waiting list due to the freed slots
                    doctor_information, test_information, rs_result_dict = self.automatic_waiting_list_update(
                        sim_environment=sim_environment,
                        environment=environment,
                        doctor_information=doctor_information,
                        test_information=test_information,
                    )

                    # Update result dictionary
                    for key in result_dict.keys():
                        if len(rs_result_dict[key]):
                            result_dict[key].append(tuple(rs_result_dict[key]))

                return doctor_information, test_information, result_dict

        return doctor_information, test_information, None
                

    def rescheduling_request(self,
                             doctor_information: dict,
                             test_information: dict,
                             environment: "HospitalEnvironment",
                             idx: Optional[int] = None,
                             verbose: bool = False) -> tuple[dict, dict, Optional[dict]]:
        """
        Move all of a patient's scheduled tests (and the follow-up consultation) to an earlier time.

        Args:
            doctor_information (dict): A dictionary containing information about the doctor(s) involved,
                                       including availability and other relevant details.
            test_information (dict): A dictionary containing test device schedules.
            environment (HospitalEnvironment): Hospital environment.
            idx (Optional[int], optional): Specific patient schedule index (None -> a random eligible follow-up booking).
                                           Defaults to None.
            verbose (bool, optional): Whether logging the each result or not. Defaults to False.

        Returns:
            tuple[dict, dict, Optional[dict]]: Updated doctor information, test information, and the result dictionary
                                               (None if no request was made).
        """
        result_dict = init_result_dict()
        picked = idx is None
        if picked:
            candidate_idx = environment.unclaimed([i for i, schedule in enumerate(environment.patient_schedules)
                                                   if OutpatientFollowUpScheduling._reschedulable(schedule, environment.waiting_list)])
            idx = random.choice(candidate_idx) if len(candidate_idx) else -1

        if idx >= 0:
            # Ground-truth rescheduling requested booking
            requested_schedule = environment.patient_schedules[idx]
            patient = requested_schedule['patient']
            doctor = requested_schedule['attending_physician']
            with environment.engage(patient, environment.booking_resources(requested_schedule)) as held:
                # Another call took the patient on, or changed the booking, since it was picked
                if not held or (picked and not OutpatientFollowUpScheduling._reschedulable(requested_schedule, environment.waiting_list)):
                    return doctor_information, test_information, None

                # Initialize simulation environment for rescheduling request
                sim_environment = self._init_simulation(
                    system_prompt_path=self.reschedule_patient_system_prompt_path,
                    environment=environment,
                    additional_patient_conditions={
                        'patient_name': patient,
                        'doctor_name': doctor,
                    }
                )

                # Rescheduling request simulation
                doctor_information, test_information, result_dict = run_with_retry(
                    sim_environment.test_rescheduling_simulate,
                    gt_idx=idx,
                    doctor_information=doctor_information,
                    test_device_information=test_information,
                    patient_schedules=environment.patient_schedules,
                    verbose=verbose,
                    max_inferences=self.max_inferences,
                    patient_kwargs=self.patient_reasoning_kwargs,
                    staff_kwargs=self.staff_reasoning_kwargs,
                    max_retries=self.max_retries,
                )

                # Successfully rescheduled -> book the new (earlier) schedule
                if result_dict['status'][0] is not False:   # No GT and correct case
                    if 'patient' in result_dict['pred'][0]:
                        self._book_schedule(True, result_dict['pred'][0], doctor_information, test_information, environment)

                return doctor_information, test_information, result_dict

        return doctor_information, test_information, None


    def noshow_rebooking_request(self,
                                 idx: int,
                                 data_pair: tuple[dict, dict],
                                 agent_test_data: dict,
                                 doctor_information: dict,
                                 test_information: dict,
                                 environment: "HospitalEnvironment",
                                 verbose: bool = False) -> dict:
        """
        Simulate the call of a patient who missed their follow-up booking (all of it: they did not come to its first
        appointment) and wants the tests booked again. The appointments still ahead are freed first; the staff then
        books every prescribed test and the consultation anew as for a regular follow-up, policies and negotiation
        included, under the preference the missed booking met and the patient's unavailable dates still to come.

        Args:
            idx (int): Index of the no-show booking in `patient_schedules`.
            data_pair (tuple[dict, dict]): The patient's ground truth and patient data.
            agent_test_data (dict): Test data of one hospital; its ``doctor`` / ``test`` schedules are updated in place.
            doctor_information (dict): Doctor information to book in.
            test_information (dict): Test device information to book in.
            environment (HospitalEnvironment): Hospital environment.
            verbose (bool, optional): Whether logging the each result or not. Defaults to False.

        Returns:
            dict: Result columns of the rebooking dialogue; its ``gt`` carries the first missed appointment under
                  ``rebook``, and a new booking records it under ``rebook_of``.
        """
        gt, test_data = data_pair
        missed = environment.patient_schedules[idx]
        fv_idx, fv_patient_info = self._get_first_visit_patient_information(gt, environment)
        assert fv_patient_info is not None, \
            colorstr("red", f"First-visit entry for {gt['patient']} not found in patient_schedules")
        code_to_test_name = {test['code']: test['name'] for _, tests in test_information.items() for test in tests}
        results = init_result_dict()
        self.reset_token_data()

        # The first missed appointment, and the patient's unavailable dates still to come
        items = [t for t in missed.get('test') or [] if t.get('schedule')] + ([missed] if missed.get('schedule') else [])
        first = min(items, key=lambda item: (item['date'], item['schedule'][0]))
        rebook = {
            'attending_physician': missed['attending_physician'],
            'date': first['date'],
            'schedule': first['schedule'],
            'no_show_at': missed['no_show']['detected_at'],
        }
        unavailable = missed['unavailable']
        if unavailable:
            today = iso_to_date(environment.current_time)
            unavailable = {**unavailable, 'day': [d for d in unavailable.get('day') or [] if d >= today]}

        gt_data = [{
            'index': fv_idx,
            'patient_fv': fv_patient_info,
            'department': fv_patient_info['department'],
            'attending_physician': fv_patient_info['attending_physician'],
            'test': gt['required_tests'],
            'preference': missed['preference'],
            'urgency': test_data['constraint']['symptom'].get('urgency'),
            'occupation': gt['occupation'],
            'distance': gt['distance'],
            'unavailable': unavailable,
            'rebook': rebook,
        }]
        staff_known_data = {
            'patient_fv': None,
            'department': None,
            'attending_physician': None,
            'test': None,
            'patient_intention': None,
        }
        # Concurrent staff: the doctor and the devices of the missed and the new tests are held until the booking
        resources = environment.booking_resources(missed) + \
            environment.follow_up_resources(missed['attending_physician'], [test['code'] for test in gt['required_tests']])
        with environment.reserve(resources):
            sim_environment = self._init_simulation(
                system_prompt_path=self.noshow_rebook_patient_system_prompt_path,
                environment=environment,
                additional_patient_conditions={
                    'doctor': gt_data[0]['attending_physician'],
                    'tests': [f"{i+1}. {code_to_test_name[test['code']]}" for i, test in enumerate(gt_data[0]['test'])],
                    'preference': missed['preference'],
                    'preference_desc': OPFU_PREFERENCE_PHRASE_PATIENT[missed['preference']],
                    'name': gt['patient'],
                    'gender': gt['gender'],
                    'birth_date': gt['birthDate'],
                    'telecom': gt['telecom'][0]['value'],
                    'personal_id': gt['identifier'][0]['value'],
                    'address': gt['address'][0]['text'],
                    'occupation': gt['occupation'],
                    'distance': gt['distance'],
                    'unavailable': describe_unavailable(unavailable),
                },
            )

            # The call tells the hospital the patient will not come: free what is still ahead of the missed booking
            doctor_information = sim_environment.rules.release_missed_schedule(doctor_information, test_information, missed)

            doctor_information, test_information, result_dict, token_usage = run_with_retry(
                sim_environment.test_scheduling_simulate,
                gt_data=gt_data,
                staff_known_data=staff_known_data,
                doctor_information=doctor_information,
                test_device_information=test_information,
                verbose=verbose,
                patient_kwargs=self.patient_reasoning_kwargs,
                staff_kwargs=self.staff_reasoning_kwargs,
                max_retries=self.max_retries,
            )
            self.save_token_data(
                token_usage['patient_token'],
                token_usage['admin_staff_token'],
            )

            prediction, status, status_code = \
                result_dict['pred'][0], result_dict['status'][0], result_dict['status_code'][0]
            if status:
                prediction['rebook_of'] = rebook
            log(f'{colorstr("[NO-SHOW REBOOK]")}: {missed["patient"]} -> {status_code}')
            if verbose:
                log(f'Pred  : {prediction}')
                log(f'Status: {status_code}')
                log(f'Final Status: {status_code}\n\n\n')

            self._book_schedule(
                status=status,
                prediction=prediction,
                doctor_information=doctor_information,
                test_information=test_information,
                environment=environment
            )
            agent_test_data['doctor'] = doctor_information
            agent_test_data['test'] = test_information

        for key in result_dict.keys():
            results[key] += result_dict[key]
        results['token'].append(self.token_stats)
        return results


    def automatic_waiting_list_update(self,
                                      sim_environment: OPFUSchedulingSimulation,
                                      environment: "HospitalEnvironment",
                                      doctor_information: dict,
                                      test_information: dict) -> tuple[dict, dict, dict]:
        """
        Automatically update the waiting list by attempting to move waiting test sets earlier.

        Args:
            sim_environment (OPFUSchedulingSimulation): The simulation environment used for scheduling.
            environment (HospitalEnvironment): Hospital environment.
            doctor_information (dict): A dictionary containing information about the doctor(s).
            test_information (dict): A dictionary containing test device schedules.

        Returns:
            tuple[dict, dict, dict]: Updated doctor information, test information, and a result dictionary.
        """
        all_result_dict = init_result_dict()
        for result in sim_environment.automatic_waiting_list_update(
            doctor_information=doctor_information,
            test_device_information=test_information,
            **self.staff_reasoning_kwargs,
        ):
            doctor_information, test_information, result_dict = result['doctor_information'], result['test_device_information'], result['result_dict']

            if result_dict['status'][0]:
                new_schedule, original = result_dict['pred'][0], result['original']
                self._book_schedule(True, new_schedule, doctor_information, test_information, environment)
                log(f'{colorstr("[RESCHEDULED]")}: {original} is rescheduled to {new_schedule}')

            all_result_dict['gt'].extend(result_dict['gt'])
            all_result_dict['pred'].extend(result_dict['pred'])
            all_result_dict['status'].extend(result_dict['status'])
            all_result_dict['status_code'].extend(result_dict['status_code'])
            all_result_dict['dialog'].extend(result_dict['dialog'])

        return doctor_information, test_information, all_result_dict


    def _record_prescribed_tests_on_fv_appointment(self,
                                                   environment: "HospitalEnvironment",
                                                   fv_patient_info: dict,
                                                   required_test_list: list,
                                                   code_to_test_name: dict) -> None:
        """
        Append HealthcareService references for the prescribed tests to the completed first-visit Appointment's
        `supportingInformation` on the FHIR server (FHIR R5).

        Args:
            environment (HospitalEnvironment): Hospital environment.
            fv_patient_info (dict): First-visit patient schedule.
            required_test_list (list): Required test list after first-visit consultation.
            code_to_test_name (dict): Code to test name dictionary.
        """
        hospital_name = self._metadata['hospital_name']
        department = fv_patient_info['department']
        attending_physician = fv_patient_info['attending_physician']
        practitioner_id = get_individual_id(
            hospital_name,
            self._department_data[department]['code'].lower(),
            attending_physician,
        )

        schedule = fv_patient_info['schedule']
        if isinstance(schedule, dict) and 'time' in schedule:
            schedule = schedule['time']
        schedule_segments = convert_time_to_segment(
            self._START_HOUR, self._END_HOUR, self._TIME_UNIT, schedule,
        )
        appointment_id = get_appointment_id(
            practitioner_id,
            fv_patient_info['date'],
            schedule_segments[0],
            schedule_segments[-1],
        )

        appointment = environment.fhir_manager.read('Appointment', appointment_id, verbose=False).json()
        existing = appointment.get('supportingInformation', [])
        existing_refs = {entry.get('reference') for entry in existing if entry.get('reference')}
        for test in required_test_list:
            ref = f"HealthcareService/{get_healthcareservice_id(hospital_name, test['code'])}"
            if ref in existing_refs:
                continue
            existing.append({
                'reference': ref,
                'display': code_to_test_name.get(test['code'], test['code']),
            })
            existing_refs.add(ref)
        appointment['supportingInformation'] = existing
        environment.fhir_manager.update('Appointment', appointment_id, appointment, verbose=False)


    def update_env(self,
                   status: bool,
                   prediction: Union[dict, str],
                   environment: "HospitalEnvironment",
                   patient_information: Optional[dict] = None) -> None:
        """
        Update the simulation environment with scheduling results and optionally synchronize FHIR resources.

        Args:
            status (bool): Whether the scheduling task was successful. If True, FHIR resources may be updated.
            prediction (Union[dict, str]): The predicted scheduling result (e.g., patient schedule information).
            environment (HospitalEnvironment): The environment instance to be updated (must implement `update_env`).
            patient_information (Optional[dict], optional): Patient-related predicted (or GT) information to generate FHIR Patient resources. Defaults to None.
        """
        # POST/PUT to FHIR
        fhir_patient, fhir_appointment = None, None
        fhir_test_appointments = []
        if status and self.fhir_integration:
            if patient_information is not None:
                fhir_patient = self.get_patient_fhir_resource(
                    self._metadata,
                    self._department_data,
                    patient_information,
                    prediction['department']
                )

            # To avoid None case of follow-up appointment
            if prediction['schedule']:
                fhir_appointment = self.get_appointment_fhir_resource(
                    self._metadata,
                    self._department_data,
                    prediction,
                )

            # Tests can be booked even when the follow-up consultation slot is out of range
            if prediction.get('test'):
                fhir_test_appointments = self.get_test_appointment_fhir_resource(
                    self._metadata,
                    self._department_data,
                    prediction,
                )

        appointments = ([fhir_appointment] if fhir_appointment else []) + fhir_test_appointments
        environment.update_env(
            status=status,
            patient_schedule=prediction,
            fhir_resources={'Patient': fhir_patient, 'Appointment': appointments}
        )
            

    def __call__(self, 
                 data_pair: tuple[dict, dict], 
                 agent_test_data: dict, 
                 agent_results: dict, 
                 environment: "HospitalEnvironment", 
                 verbose: bool = False,
                 noshow_idx: Optional[int] = None,
                 **kwargs) -> dict:
        """
        Simulate one follow-up scheduling dialogue (plus random cancellation / rescheduling events) and collect results,
        or, with `noshow_idx`, the patient's call to rebook a follow-up booking they missed. The patient must already
        have a completed first visit in the environment.

        Args:
            data_pair (tuple[dict, dict]): A pair of ground truth and patient data for agent simulation.
            agent_test_data (dict): Test data of one hospital (``metadata``, ``department``, ``doctor``, ``test``); its
                                    ``doctor`` / ``test`` schedules are updated in place.
            agent_results (dict): Results so far (unused here).
            environment (HospitalEnvironment): Hospital environment instance to manage patient schedules.
            verbose (bool, optional): Whether logging the each result or not. Defaults to False.
            noshow_idx (Optional[int], optional): Index of the patient's no-show booking in `patient_schedules`; the
                                                  call then simulates only the rebooking (no other events). Defaults to None.
            **kwargs (Any): Unused.

        Returns:
            dict: Result columns (``gt``, ``pred``, ``status``, ``status_code``, ``dialog``, ``token``, ...).
        """
        gt, test_data = data_pair
        self._metadata = agent_test_data.get('metadata')
        self._department_data = agent_test_data.get('department')
        self._START_HOUR = self._metadata.get('time').get('start_hour')
        self._END_HOUR = self._metadata.get('time').get('end_hour')
        self._TIME_UNIT = self._metadata.get('time').get('interval_hour')
        self.sanity_checker = SanityChecker(self._START_HOUR, self._END_HOUR, self._TIME_UNIT)
        self._load_patient_records(agent_test_data)
        doctor_information = environment.get_general_doctor_info_from_fhir() if self.fhir_integration else agent_test_data.get('doctor')
        test_information = environment.get_general_test_info_from_fhir() if self.fhir_integration else agent_test_data.get('test')
        if noshow_idx is not None:
            return self.noshow_rebooking_request(
                noshow_idx, data_pair, agent_test_data, doctor_information, test_information, environment, verbose
            )
        gt_idx, fv_patient_info = self._get_first_visit_patient_information(gt, environment)
        code_to_test_name = {test['code']: test['name'] for _, tests in test_information.items() for test in tests}
        results = init_result_dict()
        self.reset_token_data()

        # First-visit identity from the actually-scheduled first-visit entry
        assert fv_patient_info is not None, \
            colorstr("red", f"First-visit entry for {gt['patient']} not found in patient_schedules")
        assert fv_patient_info['attending_physician'] in self._department_data[fv_patient_info['department']]['doctor'], \
            colorstr("red", "Attending physician must belong to the primary department in follow up case")
        attending_physician = fv_patient_info['attending_physician']
        department = fv_patient_info['department']
        required_test_list = gt['required_tests']

        # Urgency of the diagnosed disease (known to the hospital)
        symptom = test_data['constraint']['symptom']
        urgency = symptom.get('urgency')

        # Assuming the test was determined by the doctor
        fv_patient_info['test'] = required_test_list
        if self.fhir_integration:
            self._record_prescribed_tests_on_fv_appointment(
                environment=environment,
                fv_patient_info=fv_patient_info,
                required_test_list=required_test_list,
                code_to_test_name=code_to_test_name,
            )

        # Make scheduling GT list
        gt_data = [
            {   
                'index': gt_idx,
                'patient_fv': fv_patient_info,
                'department': department,
                'attending_physician': attending_physician,
                'test': required_test_list,
                'preference': preference,
                'urgency': urgency,
                'occupation': gt['occupation'],
                'distance': gt['distance'],
                'unavailable': gt['unavailable'],
            } for preference in gt.get('preference')
        ]

        #################################################### Regular Scheudling Simulation ####################################################
        # Initialize the simulation environment using the first preference data
        staff_known_data = {
            'patient_fv': None,
            'department': None,
            'attending_physician': None,
            'test': None,
            'patient_intention': None,
        }
        preference = gt_data[0].get('preference')
        preference_desc = OPFU_PREFERENCE_PHRASE_PATIENT[preference]
        required_test_desc = [f"{i+1}. {code_to_test_name[test['code']]}" for i, test in enumerate(gt_data[0]['test'])]
        # Concurrent staff: the attending doctor and the tests' devices are held from the dialogue to the booking
        # (see `HospitalEnvironment.reserve`)
        with environment.reserve(environment.follow_up_resources(attending_physician, [test['code'] for test in required_test_list])):
            sim_environment = self._init_simulation(
                system_prompt_path=self.schedule_patient_system_prompt_path,
                environment=environment,
                additional_patient_conditions={
                    'doctor': gt_data[0]['attending_physician'],
                    'tests': required_test_desc,
                    'preference': preference,
                    'preference_desc': preference_desc,
                    'name': gt['patient'],
                    'gender': gt['gender'],
                    'birth_date': gt['birthDate'],
                    'telecom': gt['telecom'][0]['value'],
                    'personal_id': gt['identifier'][0]['value'],
                    'address': gt['address'][0]['text'],
                    'occupation': gt['occupation'],
                    'distance': gt['distance'],
                    'unavailable': describe_unavailable(gt['unavailable']),
                },
            )
    
            # Simulate the main scheduling task
            doctor_information, test_information, result_dict, token_usage = run_with_retry(
                sim_environment.test_scheduling_simulate,
                gt_data=gt_data,
                staff_known_data=staff_known_data,
                doctor_information=doctor_information,
                test_device_information=test_information,
                verbose=verbose,
                patient_kwargs=self.patient_reasoning_kwargs,
                staff_kwargs=self.staff_reasoning_kwargs,
                max_retries=self.max_retries,
            )
            self.save_token_data(
                token_usage['patient_token'], 
                token_usage['admin_staff_token'], 
            )

            prediction, status, status_code = \
                result_dict['pred'][0], result_dict['status'][0], result_dict['status_code'][0]
        
            if verbose:
                log(f'Pred  : {prediction}')
                log(f'Status: {status_code}')
                log(f'Final Status: {status_code}\n\n\n')

            # Update the simulation environment and the doctor information in the agent test data
            self._book_schedule(
                status=status,
                prediction=prediction,
                doctor_information=doctor_information,
                test_information=test_information,
                environment=environment
            )
            agent_test_data['doctor'] = doctor_information
            agent_test_data['test'] = test_information

        # Append results
        for key in result_dict.keys():
            results[key] += result_dict[key]
        results['token'].append(self.token_stats)
        #######################################################################################################################################

        # Other events
        ## Simulate the test cancellation requests
        if random.random() < self.schedule_cancellation_prob:
            doctor_information, test_information, result_dict = self.cancellation_request(
                doctor_information=doctor_information,
                test_information=test_information,
                environment=environment,
                verbose=verbose,
            )
            if result_dict is not None:
                agent_test_data['doctor'] = doctor_information
                agent_test_data['test'] = test_information
                results['gt'].extend(result_dict['gt'])
                results['pred'].extend(result_dict['pred'])
                results['status'].extend(result_dict['status'])
                results['status_code'].extend(result_dict['status_code'])
                results['dialog'].extend(result_dict['dialog'])
                results['token'].extend([{}]*len(result_dict['gt']))

                if verbose:
                    log(f'Pred  : {result_dict["pred"]}')
                    log(f'Status: {result_dict["status_code"]}')
                    log(f'Final Status: {result_dict["status_code"]}\n\n\n')

        ## Simulate the rescheduling (move tests earlier) requests
        if random.random() < self.request_early_schedule_prob:
            doctor_information, test_information, result_dict = self.rescheduling_request(
                doctor_information=doctor_information,
                test_information=test_information,
                environment=environment,
                verbose=verbose,
            )
            if result_dict is not None:
                agent_test_data['doctor'] = doctor_information
                agent_test_data['test'] = test_information
                results['gt'].extend(result_dict['gt'])
                results['pred'].extend(result_dict['pred'])
                results['status'].extend(result_dict['status'])
                results['status_code'].extend(result_dict['status_code'])
                results['dialog'].extend(result_dict['dialog'])
                results['token'].extend([{}]*len(result_dict['gt']))

                if verbose:
                    log(f'Pred  : {result_dict["pred"]}')
                    log(f'Status: {result_dict["status_code"]}')
                    log(f'Final Status: {result_dict["status_code"]}\n\n\n')

        return results
