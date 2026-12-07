import re
import os
import json
import random
from decimal import getcontext
from importlib import resources
from patientsim import PatientAgent
from dotenv import load_dotenv, find_dotenv
from typing import Union, Optional, TYPE_CHECKING

from h_adminsim.task.op_task import OutpatientTask
from h_adminsim.agent.supervisor import SupervisorAgent
from h_adminsim.simulation.opfv_intake_simulation import OPFVIntakeSimulation
from h_adminsim.simulation.opfv_scheduling_simulation import OPFVSchedulingSimulation
from h_adminsim.policy.stack import PolicyStack
from h_adminsim.policy.builder import load_policy_config
from h_adminsim.tools.sanity_checker import SanityChecker
from h_adminsim.registry.phrases import OPFV_PREFERENCE_PHRASE_PATIENT
from h_adminsim.registry.errors import STATUS_CODES, AgentSelectionError
from h_adminsim.registry.variables import SCHEDULE_STATUS, DEPARTMENT_NORMALIZATION
from h_adminsim.utils import colorstr, log
from h_adminsim.utils.common_utils import (
    iso_to_date,
    intake_status,
    run_with_retry,
    hour_to_hhmmss,
    compare_iso_time,
    init_result_dict,
    preprocess_dialog,
    resolve_valid_from,
)
from h_adminsim.utils.mas_utils import init_task_models
from h_adminsim.utils.policy_utils import first_visit_patient_records, available_patient_fields

if TYPE_CHECKING:
    from h_adminsim.pipeline.h_mas import HospitalMAS
    from h_adminsim.environment.hospital import HospitalEnvironment



class OutpatientFirstIntake(OutpatientTask):
    def __init__(self, 
                 patient_model: str,
                 admin_staff_mas: "HospitalMAS",
                 supervisor_agent: Optional[SupervisorAgent] = None,
                 intake_max_inference: int = 5,
                 max_retries: int = 8,
                 admin_staff_last_task_user_prompt_path: Optional[str] = None,
                 patient_vllm_endpoint: Optional[str] = None):
        """
        Set up the first-visit intake task.

        Args:
            patient_model (str): The patient agent's model.
            admin_staff_mas (HospitalMAS): The staff MAS (must have a ``first_visit_intake`` agent).
            supervisor_agent (Optional[SupervisorAgent], optional): Extracts the patient information after the dialogue;
                                                                   None -> the staff agent does it. Defaults to None.
            intake_max_inference (int, optional): Maximum number of intake dialogue turns. Defaults to 5.
            max_retries (int, optional): Retries of a failed LLM simulation. Defaults to 8.
            admin_staff_last_task_user_prompt_path (Optional[str], optional): Custom prompt for the staff's extraction
                                                                              task (without supervisor). Defaults to None.
            patient_vllm_endpoint (Optional[str], optional): vLLM endpoint of the patient model. Defaults to None.
        """
        super().__init__()
        
        # Initialize variables
        self.name = 'first_visit_intake'
        self.patient_model, self.patient_vllm_endpoint, self.patient_use_vllm \
            = init_task_models(patient_model, patient_vllm_endpoint)
        self.admin_staff_mas = admin_staff_mas
        self.use_supervisor = True if isinstance(supervisor_agent, SupervisorAgent) else False
        self.supervisor_client = supervisor_agent if self.use_supervisor else None
        task_mechanism = 'Staff + Supervisor' if self.use_supervisor else 'Staff'
        self.max_inferences = intake_max_inference
        self.max_retries = max_retries
        self._init_last_task_prompt(admin_staff_last_task_user_prompt_path)
        self.supervisor_reasoning_kwargs = {'reasoning_effort': 'low'} if self.use_supervisor and 'gpt-5' in self.supervisor_client.model.lower() else {}
        self.patient_reasoning_kwargs = {'reasoning_effort': 'low'} if 'gpt-5' in self.patient_model.lower() else {}
        self.staff_reasoning_kwargs = {'reasoning_effort': 'low'} if 'gpt-5' in self.admin_staff_mas.get_agent(self.name).model.lower() else {}
        log(f'Patient intake tasks are conducted by {colorstr(task_mechanism)}')
    

    def _init_last_task_prompt(self, admin_staff_last_task_user_prompt_path: Optional[str] = None) -> None:
        """
        Load the staff's extraction-task user prompt into `last_task_user_prompt` (only without a supervisor).

        Args:
            admin_staff_last_task_user_prompt_path (Optional[str], optional): Path to a custom user prompt file. 
                                                                              If not provided, the default user prompt will be used. Defaults to None.

        Raises:
            FileNotFoundError: If the specified user prompt file does not exist.
        """
        if not self.use_supervisor:
            if not admin_staff_last_task_user_prompt_path:
                prompt_file_name = 'first_visit_intake/opfv_intake_staff_task_user.txt'
                file_path = resources.files("h_adminsim.assets.prompts").joinpath(prompt_file_name)
                self.last_task_user_prompt = file_path.read_text()
            else:
                if not os.path.exists(admin_staff_last_task_user_prompt_path):
                    raise FileNotFoundError(colorstr("red", f"User prompt file not found: {admin_staff_last_task_user_prompt_path}"))
                with open(admin_staff_last_task_user_prompt_path, 'r') as f:
                    self.last_task_user_prompt = f.read()
        else:
            if admin_staff_last_task_user_prompt_path:
                log('The admin_staff_last_task_user_prompt_path setting is ignored when using supervisor model.', 'warning')
    
    
    @staticmethod
    def _postprocessing_department(text: str) -> str:
        """
        Post-processing method of text output, especially for the department decision.

        Args:
            text (str): Text input.

        Returns:
            str: Post-processed text output.
        """
        try:
            pattern = re.compile(r'Answer:\s*\d+\.\s*(.+)')
            text = pattern.search(text).group(1)
            text = DEPARTMENT_NORMALIZATION.get(text.lower(), text)
        except:
            text = 'wrong'
        return text

    
    @staticmethod
    def _postprocessing_information(text: str) -> Union[str, dict]:
        """
        Post-processing method of text output, especially for the patient information extraction.

        Args:
            text (str): Text input.

        Returns:
            Union[str, dict]: A dictionary if the text is valid JSON, otherwise the original string.
        """
        try:
            if isinstance(text, str):
                match = re.search(r'```json\s*(\{.*?\})\s*```', text, re.DOTALL)
                if match:
                    json_str = match.group(1)
                    text_dict = json.loads(json_str)
                else:
                    try:
                        text_dict = json.loads(text)
                    except:
                        return text
            else:
                text_dict = text
            
            assert len(text_dict) == 6 and all(k in text_dict for k in ['name', 'gender', 'phone_number', 'personal_id', 'address', 'department'])   # Basic sanity check
            return text_dict
        except:
            return str(text)
        
    
    def _department_decision(self, prediction_department: str, prediction_supervison: Union[str, dict], gt_department: str) -> tuple[str, list[str]]:
        """
        Determine the final department from the dialogue and supervisor results (the supervisor's wins when present).

        Args:
            prediction_department (str): The department predicted by the interaction agent.
            prediction_supervison (Union[str, dict]): The supervisor agent's result. 
                If this is a dictionary, it should contain a 'department' field.
            gt_department (str): The ground truth department for the patient.

        Returns:
            tuple[str, list[str]]: The final department and a one-element trial note (``'match'``, ``'mismatch - ...'``
                                   or ``'supervisor error'``).
        """
        try:
            sup_department = prediction_supervison.pop('department')
            if prediction_department == sup_department:
                trial = ['match']
            else:
                if prediction_department in gt_department and sup_department not in gt_department:
                    trial = ['mismatch - worse']
                elif prediction_department not in gt_department and sup_department in gt_department:
                    trial = ['mismatch - better']
                else:
                    trial = ['mismatch - both wrong']
            return sup_department, trial
        except:
            return prediction_department, ['supervisor error']
        

    def __call__(self, 
                 data_pair: tuple[dict, dict], 
                 agent_test_data: dict, 
                 agent_results: dict, 
                 environment: "HospitalEnvironment", 
                 verbose: bool = False,
                 **kwargs) -> dict:
        """
        Estimates the most appropriate medical department for each patient using an LLM agent.

        Args:
            data_pair (tuple[dict, dict]): A pair of ground truth and patient data for agent simulation.
            agent_test_data (dict): A dictionary containing test data for a single hospital.
                Expected to include:
                    - 'department': Dictionary of available departments.
            agent_results (dict): Placeholder for compatibility; not used in this method.
            environment (HospitalEnvironment): Hospital environment instance to manage patient schedules.
            verbose (bool, optional): Whether logging the each result or not. Defaults to False.
            **kwargs (Any): Unused.

        Returns:
            dict: A dictionary with:
                - 'gt': List of ground-truth departments.
                - 'pred': List of predicted departments from the LLM agent.
                - 'status': List of booleans indicating whether each prediction correct.
                - 'status_code': List of status codes explaining each status.
        """
        gt, test_data = data_pair
        departments = list(agent_test_data['department'].keys())
        self.admin_staff_mas.get_agent('first_visit_intake').set_departments(departments)   # Lazily inject the department list
        results = init_result_dict()
        self.reset_token_data()
        sanity_checker = SanityChecker()
        
        # Append a ground truth
        name, gender, birth_date, telecom, personal_id, address = \
            gt['patient'], gt['gender'], gt['birthDate'], gt['telecom'][0]['value'], gt['identifier'][0]['value'], gt['address'][0]['text']
        gt_data = {
            'patient': {
                'name': name,
                'gender': gender,
                'phone_number': telecom,
                'personal_id': personal_id,
                'address': address,
            }, 
            'department': gt['department']
        }
        results['gt'].append(gt_data)

        # LLM call: Conversation and department decision
        department_candidates = test_data['constraint']['symptom']['department']
        if test_data['constraint']['symptom_level'] == 'simple':
            medical_history = "None. This is the patient's first visit."
            diagnosis = "Unknown for now, as this is the patient's first visit to the hospital."
        elif test_data['constraint']['symptom_level'] == 'with_history':
            medical_history = f"Diagnosed with {test_data['constraint']['symptom']['disease']} at a primary or secondary hospital."
            diagnosis = test_data['constraint']['symptom']['disease']
        else:
            log("Patient's symptom level must be either 'simple' or 'with_history'.", "error")
        
        # Simulation patient intake
        patient_agent = PatientAgent(
            self.patient_model,
            'outpatient',
            lang_proficiency_level='B',
            recall_level='no_history' if test_data['constraint']['symptom_level'] == 'simple' else 'high',
            use_vllm=self.patient_use_vllm,
            vllm_endpoint=self.patient_vllm_endpoint,
            department=department_candidates,
            name=name,
            birth_date=birth_date,
            gender=gender,
            telecom=telecom,
            personal_id=personal_id,
            address=address,
            medical_history=medical_history,
            diagnosis=diagnosis,
            chiefcomplaint=test_data['constraint']['symptom']['symptom'],
            temperature=0 if not 'gpt-5' in self.patient_model.lower() else 1
        )
        sim_environment = OPFVIntakeSimulation(
            patient_agent, 
            self.admin_staff_mas, 
            max_inferences=self.max_inferences
        )
        try:
            output = run_with_retry(
                sim_environment.simulate,
                verbose=False,
                patient_kwargs=self.patient_reasoning_kwargs,
                staff_kwargs=self.staff_reasoning_kwargs,
                max_retries=self.max_retries,
            )
        except AgentSelectionError as e:
            log(str(e), level='warning')
            self.save_token_data(
                patient_agent.client.token_usages,
                self.admin_staff_mas.aggregate_token_usages(),
            )
            results['pred'].append(None)
            results['status'].append({'patient': True, 'staff': False})    # the staff misrouted; the patient is not judged
            results['status_code'].append({'patient': STATUS_CODES['correct'], 'staff': STATUS_CODES['agent']})
            results['trial'].append(['agent selection error'])
            results['dialog'].append(preprocess_dialog(e.dialog_history) if e.dialog_history else '')
            results['token'].append(self.token_stats)
            return results
        dialogs, patient_token, admin_staff_token = output['dialog_history'], output.get('patient_token_usage'), output.get('admin_staff_token_usage')
        prediction_department = OutpatientFirstIntake._postprocessing_department(dialogs[-1]['content'])

        # LLM call: Agent which should extract demographic information of the patient and evaluation the department decision result
        dialogs = preprocess_dialog(dialogs)
        
        if self.use_supervisor:
            user_prompt = self.supervisor_client.user_prompt_template.format(
                CONVERSATION=dialogs,
                DEPARTMENTS=''.join([f'{i+1}. {department}\n' for i, department in enumerate(departments)])
            )
            prediction_supervision = run_with_retry(
                self.supervisor_client,
                user_prompt,
                using_multi_turn=False,
                verbose=False,
                max_retries=self.max_retries,
                **self.supervisor_reasoning_kwargs,
            )
        else:
            prediction_supervision = run_with_retry(
                self.admin_staff_mas.get_agent('first_visit_intake'),
                self.last_task_user_prompt,
                verbose=False,
                max_retries=self.max_retries,
                **self.staff_reasoning_kwargs,
            )

        prediction_supervision = OutpatientFirstIntake._postprocessing_information(prediction_supervision)
        
        # Append token data
        self.save_token_data(
            patient_token, 
            admin_staff_token, 
            supervisor_token=self.supervisor_client.client.token_usages if self.use_supervisor else {}
        )

        # Sanity check
        department, trial = self._department_decision(prediction_department, prediction_supervision, gt['department'])
        prediction = {'patient': prediction_supervision, 'department': [department]}
        status, status_code = sanity_checker.intake_check(
            prediction=prediction,
            gt=gt_data,
            conversations=dialogs
        )

        if verbose:
            log(f'GT    : {gt_data}')
            log(f'Pred  : {prediction}')
            log(f'Status: {status_code}\n\n\n')
        
        # Append results
        results['pred'].append(prediction)
        results['status'].append(status)
        results['status_code'].append(status_code)
        results['trial'].append(trial)
        results['dialog'].append(dialogs)
        results['token'].append(self.token_stats)

        return results



class OutpatientFirstScheduling(OutpatientTask):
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
        Set up the first-visit scheduling task.

        Args:
            patient_model (str): The patient agent's model.
            admin_staff_mas (HospitalMAS): The staff MAS (must have a ``first_visit_scheduling`` agent).
            schedule_cancellation_prob (float, optional): Per-patient probability of a cancellation event. Defaults to 0.05.
            request_early_schedule_prob (float, optional): Per-patient probability of a rescheduling request. Defaults to 0.1.
            noshow_prob (float, optional): Probability that a patient misses a first visit, drawn when the clock reaches
                                           it. Defaults to 0.0.
            noshow_rebook_prob (float, optional): Probability that a patient who missed a first visit calls to rebook.
                                                  Defaults to 0.5.
            noshow_max_per_patient (int, optional): First visits a patient may miss. Defaults to 1.
            preference_rejection_prob (float, optional): Initial probability the patient rejects a proposal. Defaults to 0.3.
            preference_rejection_prob_decay (float, optional): Factor applied to that probability after each rejection. Defaults to 0.5.
            fhir_integration (bool, optional): Whether to sync with a FHIR server. Defaults to False.
            scheduling_max_inference (int, optional): Maximum number of scheduling dialogue turns. Defaults to 5.
            scheduling_strategy (str, optional): ``'reasoning'`` or ``'tool_calling'``. Defaults to 'tool_calling'.
            max_retries (int, optional): Retries of a failed LLM simulation. Defaults to 8.
            patient_vllm_endpoint (Optional[str], optional): vLLM endpoint of the patient model. Defaults to None.
            policy_config (Optional[Union[str, list]], optional): First-visit policy config file(s) in priority order
                                                                  (``schedule_task.opfv_policy_config``); every policy
                                                                  must serve `first_visit_review`. Defaults to None.
            policies (Optional[PolicyStack], optional): Ready-made policies, instead of `policy_config`. With neither,
                                                        no policy (every patient keeps their preference). Defaults to None.

        Raises:
            ValueError: If both `policy_config` and `policies` are given.
        """
        super().__init__()

        # Initialize variables
        getcontext().prec = 10
        dotenv_path = find_dotenv(usecwd=True)
        load_dotenv(dotenv_path, override=True)
        self.name = 'first_visit_scheduling'
        self.patient_model, self.patient_vllm_endpoint, self.patient_use_vllm \
            = init_task_models(patient_model, patient_vllm_endpoint)
        self.admin_staff_mas = admin_staff_mas

        # Scheduling parameters
        self.schedule_cancellation_prob = schedule_cancellation_prob
        self.request_early_schedule_prob = request_early_schedule_prob
        self.noshow = self.noshow_config(noshow_prob, noshow_rebook_prob, noshow_max_per_patient)
        self.preference_rejection_prob = preference_rejection_prob
        self.preference_rejection_prob_decay = preference_rejection_prob_decay

        # Others
        self.fhir_integration = fhir_integration
        self.max_retries = max_retries
        self.max_inferences = scheduling_max_inference
        self.scheduling_strategy = scheduling_strategy
        assert self.scheduling_strategy in ['reasoning', 'tool_calling'], \
            colorstr("red", 'Scheduling strategy must be either `reasoning` or `tool_calling`')
        self.schedule_patient_system_prompt_path = str(resources.files("h_adminsim.assets.prompts").joinpath('first_visit_scheduling/opfv_schedule_patient_system.txt'))
        self.cancel_patient_system_prompt_path = str(resources.files("h_adminsim.assets.prompts").joinpath('first_visit_scheduling/opfv_cancel_patient_system.txt'))
        self.reschedule_patient_system_prompt_path = str(resources.files("h_adminsim.assets.prompts").joinpath('first_visit_scheduling/opfv_reschedule_patient_system.txt'))
        self.noshow_rebook_patient_system_prompt_path = str(resources.files("h_adminsim.assets.prompts").joinpath('first_visit_scheduling/opfv_noshow_rebook_patient_system.txt'))
        self.patient_reasoning_kwargs = {'reasoning_effort': 'low'} if 'gpt-5' in self.patient_model.lower() else {}
        self.staff_reasoning_kwargs = {'reasoning_effort': 'low'} if 'gpt-5' in self.admin_staff_mas.get_agent(self.name).model.lower() else {}

        # Scheduling policies: from a policy config path or a ready-made `PolicyStack` (neither -> the defaults)
        if policies is not None and policy_config is not None:
            raise ValueError(colorstr("red", "Pass either `policy_config` or `policies`, not both."))
        self.policy_config = policy_config
        self.policies = policies if policies is not None else load_policy_config(policy_config, 'first_visit')
        self._patient_records_cache, self._patient_records_source_cache = {}, None


    def _load_patient_records(self, agent_test_data: dict) -> None:
        """
        Build the first-visit patients' records exposed to policies as `ctx.patient`, once per hospital's agent data,
        and check that the data provides every patient field the `first_visit_review` policies require.

        Args:
            agent_test_data (dict): One hospital's agent data.
        """
        if self._patient_records_source_cache is agent_test_data:
            return
        records = first_visit_patient_records(agent_test_data)
        if records:
            self.policies.check_patient_fields(available_patient_fields(records.values()),
                                               where=f"Agent data of {agent_test_data.get('metadata', {}).get('hospital_name', 'the hospital')}",
                                               visit_type='first_visit')
        self._patient_records_cache, self._patient_records_source_cache = records, agent_test_data

    
    def _init_simulation(self,
                         system_prompt_path: str,
                         environment: "HospitalEnvironment",
                         additional_patient_conditions: dict = {},
                         patient_name: Optional[str] = None) -> OPFVSchedulingSimulation:
        """
        Initialize an outpatient first-visit intake and scheduling simulation.

        Args:
            system_prompt_path (str): Path to the system prompt used to initialize the patient agent.
            environment (HospitalEnvironment): Hospital environment configuration for the simulation.
            additional_patient_conditions (dict, optional): Additional patient-specific conditions for simulation control.
                                                            Defaults to {}.
            patient_name (Optional[str], optional): The patient (their ground-truth name), whose record the policies
                                                    see as `ctx.patient`. Defaults to None.

        Returns:
            OPFVSchedulingSimulation: Configured scheduling simulation instance.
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
        sim_environment = OPFVSchedulingSimulation(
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
            patient_record=self._patient_record(patient_name, environment),
        )
        return sim_environment


    def _patient_record(self, patient_name: Optional[str], environment: "HospitalEnvironment") -> Optional[dict]:
        """
        A first-visit patient's record for the policies (see `_load_patient_records`), with the date they ask to start
        from worked out for this call (see `resolve_valid_from`).

        Args:
            patient_name (Optional[str]): Patient name.
            environment (HospitalEnvironment): Hospital environment (its time is the call's).

        Returns:
            Optional[dict]: The record, or None for an unknown patient.
        """
        record = self._patient_records_cache.get(patient_name)
        if record is not None and record.get('valid_from_offset_days') is not None:
            record = {**record, 'valid_from': resolve_valid_from(record, environment.current_time)}
        return record


    def _get_intake_information(self, gt: dict, agent_results: dict, doctor_information: dict) -> tuple[dict, str, bool]:
        """
        The patient's information and department for scheduling: from the patient's intake result, or from the ground
        truth when no intake ran for the patient.

        Args:
            gt (dict): Ground truth data of a patient.
            agent_results (dict): Results so far (the intake results under 'first_visit_intake', if any).
            doctor_information (dict): Doctor data; each value includes a 'department'.

        Returns:
            tuple[dict, str, bool]: Patient information, department, and whether scheduling can use them (False when
                                    the patient's intake failed).
        """
        intake = agent_results.get('first_visit_intake') or {}
        rows = [i for i, row in enumerate(intake.get('gt') or []) if row['patient']['name'] == gt['patient']]
        if rows:
            i = rows[-1]
            pred = intake['pred'][i]
            if isinstance(pred, dict):
                return pred['patient'], pred['department'][0], all(intake_status(intake['status'][i]).values())
            # The intake ended without a prediction (e.g. a misrouted turn), as a failed intake does
            log('The intake failed for this patient; its scheduling is recorded as a preceding-task failure.', 'warning')
            sanity = False
        else:
            log('The predicted information mismatched. The ground truth value will be used.', 'warning')
            sanity = True

        # Loading from the ground truth
        patient_info = {
            'name': gt['patient'],
            'gender': gt['gender'],
            'phone_number': gt['telecom'][0]['value'],
            'personal_id': gt['identifier'][0]['value'],
            'address': gt['address'][0]['text'],
        }
        department = doctor_information[gt['attending_physician']]['department']
        assert department in gt['department']
        return patient_info, department, sanity
    

    def _book_schedule(self,
                       status: bool,
                       prediction: dict,
                       doctor_information: dict,
                       environment: "HospitalEnvironment",
                       patient_information: Optional[dict] = None) -> None:
        """
        Book a first-visit prediction: append first-visit consultation slot, then sync the env. A deferred booking
        (nothing in the booking period fit) books nothing.

        Args:
            status (bool): Whether the scheduling task was successful. If True, FHIR resources may be updated.
            prediction (dict): The first-vist booking to apply.
            doctor_information (dict): Doctor schedules to update in place.
            environment (HospitalEnvironment): Hospital environment.
            patient_information (Optional[dict], optional): Patient-related predicted (or GT) information to generate FHIR Patient resources. Defaults to None.
        """
        status = status and prediction.get('status') != SCHEDULE_STATUS['deferred']
        if status:
            doctor_information[prediction['attending_physician']]['schedule'][prediction['date']].append(prediction['schedule'])
            doctor_information[prediction['attending_physician']]['schedule'][prediction['date']].sort()
        
        self.update_env(
            status=status,
            prediction=prediction,
            environment=environment,
            patient_information=patient_information,
        )


    @staticmethod
    def _event_candidate(schedule: dict) -> bool:
        """
        Whether a patient may call to cancel or move a booking: a first visit still ahead.

        Args:
            schedule (dict): A booking in `patient_schedules`.

        Returns:
            bool: True for a scheduled first visit.
        """
        return schedule['visit_type'] == 'first_visit' and schedule['status'] == SCHEDULE_STATUS['scheduled']


    def cancellation_request(self, 
                        doctor_information: dict, 
                        environment: "HospitalEnvironment", 
                        idx: Optional[int] = None, 
                        verbose: bool = False) -> tuple[dict, Optional[dict]]:
        """
        Cancel a doctor's scheduled appointment.

        Args:
            doctor_information (dict): A dictionary containing information about the doctor(s) involved,
                                       including availability and other relevant details.
            environment (HospitalEnvironment): Hospital environment.
            idx (Optional[int], optional): Specific patient schedule index (None -> a random scheduled first visit).
                                           Defaults to None.
            verbose (bool, optional): Whether logging the each result or not. Defaults to False.

        Returns:
            tuple[dict, Optional[dict]]: Updated doctor information and the result dictionary (None if nothing to cancel).
        """
        picked = idx is None
        if picked:
            candidate_idx = environment.unclaimed([i for i, schedule in enumerate(environment.patient_schedules)
                                                   if OutpatientFirstScheduling._event_candidate(schedule)])
            idx = random.choice(candidate_idx) if len(candidate_idx) else -1

        if idx >= 0:
            # Ground-truth cancelled schedule
            cancelled_schedule = environment.patient_schedules[idx]
            patient = cancelled_schedule['patient']
            doctor, date, time = cancelled_schedule['attending_physician'], cancelled_schedule['date'], cancelled_schedule['schedule']
            with environment.engage(patient, environment.booking_resources(cancelled_schedule)) as held:
                # Another call took the patient on, or changed the booking, since it was picked
                if not held or (picked and not OutpatientFirstScheduling._event_candidate(cancelled_schedule)):
                    return doctor_information, None
            
                # Initialize simulation environment for cancellation
                sim_environment = self._init_simulation(
                    system_prompt_path=self.cancel_patient_system_prompt_path,
                    environment=environment,
                    additional_patient_conditions={
                        'patient_name': patient,
                        'doctor_name': doctor,
                        'date': date,
                        'start_time': hour_to_hhmmss(time[0])
                    }
                )

                # Schedule cancellation simulation
                doctor_information, result_dict = run_with_retry(
                    sim_environment.canceling_simulate,
                    gt_idx=idx,
                    doctor_information=doctor_information,
                    patient_schedules=environment.patient_schedules,
                    verbose=verbose,
                    max_inferences=self.max_inferences,
                    patient_kwargs=self.patient_reasoning_kwargs,
                    staff_kwargs=self.staff_reasoning_kwargs,
                    max_retries=self.max_retries,
                )

                # Successfully cancelled
                if result_dict['status'][0] is not False:   # No GT and correct case
                    # Update waiting list due to cancellation
                    doctor_information, rs_result_dict = self.automatic_waiting_list_update(
                        sim_environment=sim_environment,
                        environment=environment,
                        doctor_information=doctor_information,
                    )

                    # Update result dictionary
                    for key in result_dict.keys():
                        if len(rs_result_dict[key]):
                            result_dict[key].append(tuple(rs_result_dict[key]))
            
                return doctor_information, result_dict

        return doctor_information, None
                

    def rescheduling_request(self,
                             doctor_information: dict,
                             environment: "HospitalEnvironment", 
                             idx: Optional[int] = None, 
                             verbose: bool = False) -> tuple[dict, Optional[dict]]:
        """
        Simulate a patient asking to move their appointment earlier (added to the waiting list or rebooked).

        Args:
            doctor_information (dict): A dictionary containing information about the doctor(s) involved,
                                       including availability and other relevant details.
            environment (HospitalEnvironment): Hospital environment.
            idx (Optional[int], optional): Specific patient schedule index (None -> a random scheduled first visit).
                                           Defaults to None.
            verbose (bool, optional): Whether logging the each result or not. Defaults to False.
        
        Returns:
            tuple[dict, Optional[dict]]: Updated doctor information and the result dictionary (None if no request was
                                         made).
        """
        result_dict = init_result_dict()
        picked = idx is None
        if picked:
            candidate_idx = environment.unclaimed([i for i, schedule in enumerate(environment.patient_schedules)
                                                   if OutpatientFirstScheduling._event_candidate(schedule)])
            idx = random.choice(candidate_idx) if len(candidate_idx) else -1
        
        if idx >= 0:
            requested_schedule = environment.patient_schedules[idx]
            with environment.engage(requested_schedule['patient'], environment.booking_resources(requested_schedule)) as held:
                # Another call took the patient on, or changed the booking, since it was picked
                if not held or (picked and not OutpatientFirstScheduling._event_candidate(requested_schedule)):
                    return doctor_information, None
                if all(requested_schedule != s[1] for s in environment.waiting_list):
                    # Ground-truth rescheduling requested schedule
                    patient = requested_schedule['patient']
                    doctor, date, time = requested_schedule['attending_physician'], requested_schedule['date'], requested_schedule['schedule']

                    # Initialize simulation environment for rescheduling request
                    sim_environment = self._init_simulation(
                        system_prompt_path=self.reschedule_patient_system_prompt_path,
                        environment=environment,
                        additional_patient_conditions={
                            'patient_name': patient,
                            'doctor_name': doctor,
                            'date': date,
                            'start_time': hour_to_hhmmss(time[0])
                        }
                    )

                    # Rescheduling request simulation
                    doctor_information, result_dict = run_with_retry(
                        sim_environment.rescheduling_simulate,
                        gt_idx=idx,
                        doctor_information=doctor_information,
                        patient_schedules=environment.patient_schedules,
                        verbose=verbose,
                        max_inferences=self.max_inferences,
                        patient_kwargs=self.patient_reasoning_kwargs,
                        staff_kwargs=self.staff_reasoning_kwargs,
                        max_retries=self.max_retries,
                    )

                    if result_dict['status'][0] is not False:   # No GT and correct case
                        if 'patient' in result_dict['pred'][0]:
                            self._book_schedule(True, result_dict['pred'][0], doctor_information, environment)

                    return doctor_information, result_dict

            return doctor_information, None

        return doctor_information, None


    def noshow_rebooking_request(self,
                                 idx: int,
                                 agent_test_data: dict,
                                 doctor_information: dict,
                                 environment: "HospitalEnvironment",
                                 verbose: bool = False) -> dict:
        """
        Simulate the call of a patient who missed their first visit and wants a new one. The missed booking is already
        over, so the staff books a new appointment under the preference the missed one met; a 'date' preference whose
        date has come becomes 'asap', which grades the same.

        Args:
            idx (int): Index of the no-show booking in `patient_schedules`.
            agent_test_data (dict): Test data of one hospital; its ``doctor`` schedules are updated in place.
            doctor_information (dict): Doctor information to book in.
            environment (HospitalEnvironment): Hospital environment.
            verbose (bool, optional): Whether logging the each result or not. Defaults to False.

        Returns:
            dict: Result columns of the rebooking dialogue; its ``gt`` carries the missed booking under ``rebook``, and
                  a new booking records it under ``rebook_of``.
        """
        missed = environment.patient_schedules[idx]
        preference, preferred_doctor, valid_from = missed['preference'], missed['preferred_doctor'], missed['valid_from']
        if preference == 'date' and not compare_iso_time(valid_from, iso_to_date(environment.current_time)):
            preference, preferred_doctor, valid_from = 'asap', "Doesn't matter", None
        rebook = {
            'attending_physician': missed['attending_physician'],
            'date': missed['date'],
            'schedule': missed['schedule'],
            'no_show_at': missed['no_show']['detected_at'],
        }
        record = self._patient_records_cache.get(missed['patient']) or {}
        gt_data = [{
            'patient': missed['patient'],
            'department': missed['department'],
            'preference': preference,
            'preferred_doctor': preferred_doctor,
            'valid_from': valid_from,
            'occupation': record.get('occupation'),
            'distance': record.get('distance'),
            'rebook': rebook,
        }]
        results = init_result_dict()
        self.reset_token_data()

        # The patient calls afresh (no intake); the staff already knows who they are and their department
        preference_desc = OPFV_PREFERENCE_PHRASE_PATIENT[preference] if preference != 'date' \
                    else OPFV_PREFERENCE_PHRASE_PATIENT[preference].format(date=valid_from)
        # Concurrent staff: the department's doctors are held from the dialogue to the booking
        with environment.reserve(environment.department_resources(missed['department'])):
            sim_environment = self._init_simulation(
                system_prompt_path=self.noshow_rebook_patient_system_prompt_path,
                environment=environment,
                additional_patient_conditions={
                    'preference': preference,
                    'preference_desc': preference_desc,
                    'preferred_doctor': preferred_doctor,
                    'date': missed['date'],
                    'start_time': hour_to_hhmmss(missed['schedule'][0]),
                    'occupation': gt_data[0]['occupation'],
                    'distance': gt_data[0]['distance'],
                },
                patient_name=missed['patient'],
            )
            doctor_information, result_dict, token_usage = run_with_retry(
                sim_environment.scheduling_simulate,
                gt_data=gt_data,
                staff_known_data={'patient': missed['patient'], 'department': missed['department'], 'patient_intention': None},
                doctor_information=doctor_information,
                verbose=verbose,
                max_inferences=self.max_inferences,
                intake_executed=False,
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

            # The patient already exists on the FHIR server, so only the new appointment is created
            self._book_schedule(
                status=status,
                prediction=prediction,
                doctor_information=doctor_information,
                environment=environment,
            )
            agent_test_data['doctor'] = doctor_information

        for key in result_dict.keys():
            results[key] += result_dict[key]
        results['token'].append(self.token_stats)
        return results


    def automatic_waiting_list_update(self, 
                                      sim_environment: OPFVSchedulingSimulation,
                                      environment: "HospitalEnvironment",
                                      doctor_information: Optional[dict] = None) -> tuple[Optional[dict], dict]:
        """
        Automatically update the waiting list by attempting to reschedule patients.

        Args:
            sim_environment (OPFVSchedulingSimulation): The simulation environment used for scheduling.
            environment (HospitalEnvironment): Hospital environment.
            doctor_information (Optional[dict], optional): A dictionary containing information about the doctor(s) involved, 
                                                           including availability and other relevant details. Defaults to None.

        Returns:
            tuple[Optional[dict], dict]: Updated doctor information and the merged result dictionary.
        """
        all_result_dict = init_result_dict()
        for result in sim_environment.automatic_waiting_list_update(
            doctor_information=doctor_information,
            **self.staff_reasoning_kwargs,
        ):
            doctor_information, result_dict = result['doctor_information'], result['result_dict']

            if result_dict['status'][0]:
                new_schedule, original = result_dict['pred'][0], result['original']
                self._book_schedule(True, new_schedule, doctor_information, environment)
                log(f'{colorstr("[RESCHEDULED]")}: {original} is rescheduled to {new_schedule}')

            all_result_dict['gt'].extend(result_dict['gt'])
            all_result_dict['pred'].extend(result_dict['pred'])
            all_result_dict['status'].extend(result_dict['status'])
            all_result_dict['status_code'].extend(result_dict['status_code'])
            all_result_dict['dialog'].extend(result_dict['dialog'])

        return doctor_information, all_result_dict
                   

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
        if status and self.fhir_integration:
            if patient_information is not None:
                fhir_patient = self.get_patient_fhir_resource(
                    self._metadata,
                    self._department_data,
                    patient_information,
                    prediction['department']
                )
            fhir_appointment = self.get_appointment_fhir_resource(
                self._metadata,
                self._department_data,
                prediction,
            )
            
        environment.update_env(
            status=status, 
            patient_schedule=prediction,
            fhir_resources={'Patient': fhir_patient, 'Appointment': fhir_appointment}
        )
            

    def __call__(self, 
                 data_pair: tuple[dict, dict], 
                 agent_test_data: dict, 
                 agent_results: dict, 
                 environment: "HospitalEnvironment", 
                 verbose: bool = False,
                 intake_executed: Optional[bool] = None,
                 noshow_idx: Optional[int] = None,
                 **kwargs) -> dict:
        """
        Simulate one first-visit scheduling dialogue (plus random cancellation / rescheduling events) and collect results,
        or, with `noshow_idx`, the patient's call to rebook a first visit they missed.

        Args:
            data_pair (tuple[dict, dict]): A pair of ground truth and patient data for agent simulation.
            agent_test_data (dict): Test data of one hospital (``metadata``, ``department``, ``doctor``); its ``doctor``
                                    schedules are updated in place.
            agent_results (dict): Results so far; the intake predictions, if any, give the patient's department.
            environment (HospitalEnvironment): Hospital environment instance to manage patient schedules.
            verbose (bool, optional): Whether logging the each result or not. Defaults to False.
            intake_executed (Optional[bool], optional): Whether the patient's intake ran just before in this process, so
                                                        its staff conversation carries over (False for an intake done
                                                        before a resume: scheduling starts afresh from its result);
                                                        None when there are intake results at all. Defaults to None.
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
        doctor_information = environment.get_general_doctor_info_from_fhir() if self.fhir_integration else agent_test_data.get('doctor')
        self._load_patient_records(agent_test_data)
        if noshow_idx is not None:
            return self.noshow_rebooking_request(noshow_idx, agent_test_data, doctor_information, environment, verbose)
        patient_info, department, sanity = self._get_intake_information(gt, agent_results, doctor_information)
        if intake_executed is None:
            intake_executed = 'first_visit_intake' in agent_results
        results = init_result_dict()
        self.reset_token_data()

        # Make scheduling GT list
        gt_data = [
            {
                'patient': patient_info['name'] if sanity else gt.get('patient'),
                'department': department if sanity else gt.get('department'),
                'preference': preference,
                'preferred_doctor': gt.get('attending_physician') if preference == 'doctor' else "Doesn't matter",
                'valid_from': resolve_valid_from(gt, environment.current_time) if preference == 'date' else None,
                'occupation': gt.get('occupation'),
                'distance': gt.get('distance'),
            } for preference in gt.get('preference')
        ]

        # If the precedent department data is wrong, continue
        if not sanity:
            results['gt'].append(gt_data[0])
            results['pred'].append(None)
            results['status'].append(False)
            results['status_code'].append(STATUS_CODES['preceding'])
            results['dialog'].append('')
            results['token'].append(self.token_stats)
            return results
        
        #################################################### Regular Scheudling Simulation ####################################################
        # Initialize the simulation environment using the first preference data
        staff_known_data = {
            'patient': patient_info['name'],
            'department': department,
            'patient_intention': None,
        }
        preference = gt_data[0].get('preference')
        preference_desc = OPFV_PREFERENCE_PHRASE_PATIENT[preference] if preference != 'date' \
                    else OPFV_PREFERENCE_PHRASE_PATIENT[preference].format(date=gt_data[0].get('valid_from'))
        # Concurrent staff: the department's doctors are held from the dialogue to the booking (see `HospitalEnvironment.reserve`)
        with environment.reserve(environment.department_resources(department)):
            sim_environment = self._init_simulation(
                system_prompt_path=self.schedule_patient_system_prompt_path,
                environment=environment,
                additional_patient_conditions={
                    'preference': preference,
                    'preference_desc': preference_desc,
                    'preferred_doctor': gt_data[0]['preferred_doctor'],
                    'occupation': gt_data[0]['occupation'],
                    'distance': gt_data[0]['distance'],
                },
                patient_name=gt.get('patient'),
            )
    
            # Simulate the main scheduling task
            doctor_information, result_dict, token_usage = run_with_retry(
                sim_environment.scheduling_simulate,
                gt_data=gt_data,
                staff_known_data=staff_known_data,
                doctor_information=doctor_information,
                verbose=verbose,
                max_inferences=self.max_inferences,
                intake_executed=intake_executed,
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
                environment=environment,
                patient_information=patient_info,
            )
            agent_test_data['doctor'] = doctor_information

        # Append results
        for key in result_dict.keys():
            results[key] += result_dict[key]
        results['token'].append(self.token_stats)
        #######################################################################################################################################
        
        # Other events
        ## Simulate the schedule cancellation requests
        if random.random() < self.schedule_cancellation_prob:
            doctor_information, result_dict = self.cancellation_request(
                doctor_information=doctor_information,
                environment=environment,
                verbose=verbose,
            )
            if result_dict is not None:
                agent_test_data['doctor'] = doctor_information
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
        
        ## Simulate the resecheduling requests
        if random.random() < self.request_early_schedule_prob:
            doctor_information, result_dict = self.rescheduling_request(
                doctor_information=doctor_information,
                environment=environment, 
                verbose=verbose
            )
            if result_dict is not None:
                agent_test_data['doctor'] = doctor_information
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
