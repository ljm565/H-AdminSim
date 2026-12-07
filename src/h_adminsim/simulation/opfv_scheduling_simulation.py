import re
import json
import random
from copy import deepcopy
from datetime import datetime
from patientsim import PatientAgent
from decimal import Decimal, getcontext
from langchain.agents import AgentExecutor
from typing import Union, Callable, Iterator, Optional, TYPE_CHECKING

from h_adminsim.registry.errors import (
    STATUS_CODES,
    SchedulingError,
    ToolCallingError,
    AgentSelectionError,
)
from h_adminsim.registry.variables import SCHEDULE_STATUS
from h_adminsim.registry.phrases import OPFV_PREFERENCE_PHRASE_STAFF, OPFV_PREFERENCE_PHRASE_PATIENT
from h_adminsim.tools.callback import TokenUsageCallback
from h_adminsim.tools.sanity_checker import SanityChecker
from h_adminsim.tools.scheduling_rule import SchedulingRule, scheduling_tool_calling
from h_adminsim.policy.stack import PolicyStack
from h_adminsim.policy.context import FirstVisitReviewContext
from h_adminsim.policy.builder import default_policies
from h_adminsim.simulation.op_scheduling_simulation import OPSchedulingSimulation, TurnLimitReached
from h_adminsim.utils import log, colorstr, Information
from h_adminsim.utils.common_utils import (
    iso_to_date,
    iso_to_hour,
    get_iso_time,
    hours_between,
    hour_to_hhmmss,
    run_with_retry,
    str_to_datetime,
    compare_iso_time,
    preprocess_dialog,
    preprocess_utterance,
    render_availability_tables,
)

if TYPE_CHECKING:
    from h_adminsim.pipeline.h_mas import HospitalMAS
    from h_adminsim.agent.scheduling_admin_staff import SchedulingAdminStaffAgent
    from h_adminsim.environment.hospital import HospitalEnvironment



class OPFVSchedulingSimulation(OPSchedulingSimulation):
    HISTORY_KEYS = ('scheduling', 'cancel', 'reschedule')
    REJECTION_PROMPT = 'first_visit_scheduling/opfv_schedule_patient_rejected_system.txt'
    NOT_FOUND_MESSAGE = "Sorry, we couldn't find a matching appointment. Could you please check your appointment details again?"

    # Preferences a `first_visit_review` can move toward the department's earliest appointment (`asap`)
    REVIEWED_PREFERENCES = ('doctor', 'date')

    # Lead-in for the closing confirmation of a negotiation
    NEGOTIATION_CLOSING_LEAD = {
        'accepted': "Great — I'll book the earlier appointment for you, then.",
        'forced': "Since being seen sooner matters for your care, I'll go ahead and book the earlier appointment.",
        'kept': "Of course — I'll book it the way you asked, then.",
    }

    def __init__(self,
                 patient_agent: PatientAgent,
                 admin_staff_mas: "HospitalMAS",
                 metadata: dict,
                 department_data: dict,
                 environment: "HospitalEnvironment",
                 scheduling_strategy: str = 'tool_calling',
                 preference_rejection_prob: float = 0.3,
                 preference_rejection_prob_decay: float = 0.5,
                 fhir_integration: bool = False,
                 schedule_rejection_prompt_path: Optional[str] = None,
                 sanity_checker: Optional[SanityChecker] = None,
                 policies: Optional[PolicyStack] = None,
                 patient_record: Optional[dict] = None):
        """
        Set up the first-visit scheduling simulation.

        Args:
            patient_agent (PatientAgent): The simulated patient.
            admin_staff_mas (HospitalMAS): The administration staff multi-agent system.
            metadata (dict): Hospital metadata (``time`` and ``days``).
            department_data (dict): Department information of the hospital.
            environment (HospitalEnvironment): The hospital environment.
            scheduling_strategy (str, optional): `'tool_calling'` or `'reasoning'`. Defaults to 'tool_calling'.
            preference_rejection_prob (float, optional): Initial probability the patient rejects a proposal. Defaults to 0.3.
            preference_rejection_prob_decay (float, optional): Factor applied to that probability after each rejection. Defaults to 0.5.
            fhir_integration (bool, optional): Whether to use the FHIR server. Defaults to False.
            schedule_rejection_prompt_path (Optional[str], optional): Custom rejection system prompt file. Defaults to None.
            sanity_checker (Optional[SanityChecker], optional): Checker grading predicted schedules; None skips grading. Defaults to None.
            policies (Optional[PolicyStack], optional): The run's scheduling policies (their `first_visit_review` hooks
                                                        apply here); None uses `default_policies()`. Defaults to None.
            patient_record (Optional[dict], optional): The patient's agent-data record, exposed to policies as `ctx.patient`. Defaults to None.
        """
        super().__init__(patient_agent, admin_staff_mas)

        # Initialize simulation parameters
        getcontext().prec = 10
        self._chief_agent_name = 'first_visit_scheduling'
        self.environment = environment
        self._START_HOUR = metadata['time']['start_hour']
        self._END_HOUR = metadata['time']['end_hour']
        self._TIME_UNIT = metadata['time']['interval_hour']
        self._DAY = metadata['days']
        self.scheduling_strategy = scheduling_strategy
        self.preference_rejection_prob = preference_rejection_prob
        self.preference_rejection_prob_decay = preference_rejection_prob_decay
        self.fhir_integration = fhir_integration
        self._init_prompt(schedule_rejection_prompt_path)
        self.sanity_checker = sanity_checker
        self.rules = SchedulingRule(metadata, department_data, self.environment, self.fhir_integration)
        self.policies = policies if policies is not None else default_policies()
        self.patient_record = patient_record if patient_record is not None else {}
        self._negotiation_agent = None   # persuasion agent of the current review, built on its first pitch
        self._last_decision = None       # latest `first_visit_review` decision; its prompt drives the persuasion agent


    def _rejection_prompt_fields(self,
                                 patient_condition: dict,
                                 rejected_preference: str) -> dict:
        """
        Phrase a first-visit scheduling preference for the schedule-rejection prompt.

        A 'date' preference is filled from the booking's `valid_from`; the rejected one is left vague on purpose.

        Args:
            patient_condition (dict): Patient ground-truth condition including current preference.
            rejected_preference (str): The preference the staff agent proposed in the previous turn.

        Returns:
            dict: Keyword arguments for `rejection_system_prompt_template.format`.
        """
        preference = patient_condition.get('preference')
        preference_desc = OPFV_PREFERENCE_PHRASE_PATIENT[preference] if preference != 'date' \
            else OPFV_PREFERENCE_PHRASE_PATIENT[preference].format(date=patient_condition.get('valid_from'))
        rejected_preference_desc = OPFV_PREFERENCE_PHRASE_STAFF[rejected_preference] if rejected_preference != 'date' \
            else OPFV_PREFERENCE_PHRASE_STAFF[rejected_preference].format(date='a specific date')
        return {
            'preference': preference,
            'preference_desc': preference_desc,
            'preferred_doctor': patient_condition['preferred_doctor'],
            'rejected_preference': rejected_preference_desc,
            'occupation': patient_condition['occupation'],
            'distance': patient_condition['distance'],
        }


    @property
    def scheduling_agent(self) -> "SchedulingAdminStaffAgent":
        """
        The ``'first_visit_scheduling'`` worker, fetched from the MAS on each access.
        """
        return self.admin_staff_mas.get_agent('first_visit_scheduling')

    
    def _render_staff_reply(self,
                            prediction: dict,
                            reply_type: str,
                            natural_express: bool = True) -> str:
        """
        Turn a structured staff scheduling result into a natural-language utterance.

        Args:
            prediction (dict): The result of `scheduling`, either a clarification (``type == 'text'``) or a schedule proposal (``type == 'tool'``).
            reply_type (str): Reply types of the scheduling agent.
            natural_express (bool, optional): Whether to phrase a schedule proposal naturally instead of dumping the raw schedule dict. Defaults to True.

        Returns:
            str: The staff utterance (empty for failures); falls through to None for an unknown type or reply type.
        """
        # Clarification message
        if prediction['type'] == 'text':
            return prediction['result']

        # Nothing in the booking period fits: the hospital is to contact the patient
        elif prediction['type'] == 'deferred':
            return self.DEFERRAL_REPLY

        # Tool calling result
        elif prediction['type'] == 'tool':
            if reply_type == 'scheduling':
                pred_schedule = prediction['result']
            
                # Response formatting
                try:
                    if natural_express:
                        _schedule = pred_schedule['schedule']
                        _doctor = list(_schedule.keys())[0]
                        _date, _st, _tr = _schedule[_doctor]['date'], _schedule[_doctor]['start'], _schedule[_doctor]['end']
                        _format = random.choice(self.scheduling_agent.natural_schedule_suggestion) \
                            if isinstance(self.scheduling_agent.natural_schedule_suggestion, list) \
                                else self.scheduling_agent.natural_schedule_suggestion
                        return _format.format(doctor=_doctor, date=_date, start=_st, end=_tr)
                    return self.scheduling_agent.schedule_suggestion.format(schedule=pred_schedule)
                except:
                    try:
                        return self.scheduling_agent.schedule_suggestion.format(schedule=pred_schedule)
                    except:
                        return str(pred_schedule)

            elif reply_type == 'cancel':
                result = prediction['result']

                # A wrong identification cancels nothing; the loop surfaces it as a failure.
                if result['cancelled_schedule'] is None:
                    return ""

                # Successful cancellation
                cancelled_schedule = {k: v for k, v in result['cancelled_schedule'].items()
                                      if k in ['patient', 'attending_physician', 'department', 'date', 'schedule']}
                return f"I've cancelled this schedule: {cancelled_schedule}"

            elif reply_type == 'reschedule':
                tmp_flag = prediction.get('tmp_flag')
                result = prediction['result']

                # Failure cases (identification / scheduling) have nothing to confirm;
                # the loop surfaces them as raises, so render nothing here.
                if tmp_flag not in ('waiting_list', 'reschedule'):
                    return ""

                original = {k: v for k, v in result['original_schedule'].items()
                            if k in ['patient', 'attending_physician', 'department', 'date', 'schedule']}

                # No slot available -> added to the waiting list
                if tmp_flag == 'waiting_list':
                    return f"There are no available times. I've added this schedule to the waiting list: {original}"

                # Successfully moved to an earlier slot
                new = {k: v for k, v in result['new_schedule'].items()
                       if k in ['patient', 'attending_physician', 'department', 'date', 'schedule']}
                return f"I've moved your original schedule: {original} to the new one: {new}"


    @staticmethod
    def postprocessing(strategy: str,
                       data: Union[str, dict],
                       filtered_doctor_information: Optional[dict] = None) -> Optional[Union[str, dict]]:
        """
        Normalize a staff schedule output into ``{'schedule': {doctor: {date, start, end}}}``.

        Args:
            strategy (str): `reasoning` (parse JSON text) or `tool_calling` (convert a tool slot).
            data (Union[str, dict]): The output to post-process, possibly JSON text.
            filtered_doctor_information (Optional[dict], optional): Department-filtered doctor information, needed
                                                                    for `tool_calling`. Defaults to None.

        Returns:
            Optional[Union[str, dict]]: The schedule dict, ``{'deferred': True}`` when the reasoning answer defers,
                                        the input as a string if `reasoning` parsing fails, or None when a tool
                                        found no slot (or for an unknown strategy).
        """
        if strategy == 'reasoning':
            try:
                if isinstance(data, str):
                    match = re.search(r'```json\s*(\{.*?\})\s*```', data, re.DOTALL)
                    if match:
                        json_str = match.group(1)
                        text_dict = json.loads(json_str)
                    else:
                        try:
                            text_dict = json.loads(data)
                        except:
                            return data
                else:
                    text_dict = data

                if text_dict.get('deferred') is True:     # Nothing in the booking period fits the request
                    return {'deferred': True}
                assert len(text_dict) == 1 and all(k in text_dict for k in ['schedule'])   # Basic sanity check
                key = list(text_dict['schedule'].keys())[0]
                text_dict['schedule'][key]['start'] = float(text_dict['schedule'][key]['start'])
                text_dict['schedule'][key]['end'] = float(text_dict['schedule'][key]['end'])
                text_dict['schedule'][key]['date'] = str(text_dict['schedule'][key]['date'])
                return text_dict
            
            except:
                return str(data)
        
        elif strategy == 'tool_calling':
            if not data.get('doctor') or not data.get('schedule'):      # No slot fits the request in the booking period
                return None
            doctor = data['doctor'][0]
            duration = filtered_doctor_information['doctor'][doctor]['outpatient_duration']
            date, st_hour = iso_to_date(data['schedule'][0]), iso_to_hour(data['schedule'][0])
            tr_hour = float(Decimal(str(duration)) + Decimal(str(st_hour)))
            return {'schedule': {doctor: {'date': date, 'start': st_hour, 'end': tr_hour}}}


    def _format_doctors_markdown(self, filtered_doctor_information: dict) -> str:
        """
        Render doctor availability as per-doctor markdown tables of free windows for the reasoning prompt.

        Args:
            filtered_doctor_information (dict): `{'doctor': {name: {'schedule': {date: [...]}, 'outpatient_duration', 'workload', ...}}}`.

        Returns:
            str: Markdown tables of free windows, or a placeholder when there are no doctors.
        """
        items = []
        for name, info in (filtered_doctor_information.get('doctor') or {}).items():
            meta = []
            if info.get('outpatient_duration') is not None:
                meta.append(f"consult {info['outpatient_duration']}h")
            if info.get('workload') is not None:
                meta.append(f"workload {info['workload']}")
            title = f"Doctor `{name}`" + (f" — {', '.join(meta)}" if meta else "")
            items.append((title, info.get('schedule') or {}))
        return render_availability_tables(items, self._START_HOUR, self._END_HOUR)


    def _get_rescheduled_result(self,
                                known_condition: dict,
                                doctor_information: Optional[dict] = None,
                                **kwargs) -> dict:
        """
        Reschedule with the only scheduling tools.

        Args:
            known_condition (dict): Patient conditions known to the staff.
            doctor_information (Optional[dict], optional): Doctor information (required without FHIR). Defaults to None.
            **kwargs: Additional keyword arguments forwarded to `scheduling`.

        Returns:
            dict: Rescheduled schedule.
        """
        # Sanity check
        if not self.fhir_integration:
            assert doctor_information is not None, colorstr("red", f"Doctor information must be provided if you don't use FHIR.")

        filtered_doctor_information = self.environment.get_doctor_schedule(
            doctor_information=doctor_information,
            department=known_condition['department'],
            fhir_integration=self.fhir_integration and doctor_information is None,
        )
        _schedule_client = self.scheduling_agent.build_agent(
            rule=self.rules, 
            doctor_info=filtered_doctor_information,
            only_schedule_tool=True
        )
        new_schedule = self.scheduling(
            client=_schedule_client,
            known_condition=known_condition,
            doctor_information=doctor_information,
            reschedule_flag=True,
            **kwargs
        )['result']
        return new_schedule
    
    
    def _check_reschedule_validity(self,
                                   idx: int,
                                   new_schedule: dict,
                                   original_schedule: dict,
                                   doctor_information: dict) -> Optional[dict]:
        """
        Check the rescheduling availability.

        Args:
            idx (int): Index of the requested schedule (original schedule index).
            new_schedule (dict): New earliest schedule available.
            original_schedule (dict): The original schedule.
            doctor_information (dict): Doctor information whose schedules the cancellation updates.

        Returns:
            Optional[dict]: The new booking if it is earlier than the original; otherwise None.
        """
        pred_doctor_name = list(new_schedule['schedule'].keys())[0]
        old_iso_time = get_iso_time(original_schedule['schedule'][0], original_schedule['date'])
        new_iso_time = get_iso_time(new_schedule['schedule'][pred_doctor_name]['start'], new_schedule['schedule'][pred_doctor_name]['date'])
        if compare_iso_time(old_iso_time, new_iso_time):
            self.rules.cancel_schedule(idx, doctor_information, original_schedule)
            final_schedule = {
                'visit_type': 'first_visit',
                'patient': original_schedule['patient'],
                'attending_physician': pred_doctor_name,
                'department': original_schedule['department'],
                'date': new_schedule['schedule'][pred_doctor_name]['date'],
                'schedule': [
                    new_schedule['schedule'][pred_doctor_name]['start'], 
                    new_schedule['schedule'][pred_doctor_name]['end']
                ],
                'patient_intention': original_schedule['patient_intention'],
                'preference': original_schedule.get('preference'),
                'preferred_doctor': original_schedule.get('preferred_doctor'),
                'valid_from': original_schedule.get('valid_from'),
                'test': None,
                'last_updated_time': self.environment.current_time
            }
            return final_schedule
        return None
    

    def _make_reschedule_pipeline(self, doctor_information: Optional[dict] = None, **kwargs) -> Callable[[int, dict], dict]:
        """
        Build the post-retrieval rescheduling pipeline (reschedule -> sanity check -> validity -> waiting list).

        Args:
            doctor_information (Optional[dict], optional): Doctor information. Defaults to None.
            **kwargs: Additional keyword arguments forwarded to the inner scheduling agent.

        Returns:
            Callable[[int, dict], dict]: ``(idx, original_schedule) -> {'action', 'new_schedule', 'status_code'}``,
                                         action one of 'reschedule' / 'waiting_list' / 'schedule_fail'.
        """
        def pipeline(idx: int, original_schedule: dict) -> dict:
            try:
                new_schedule = self._get_rescheduled_result(
                    known_condition=original_schedule,
                    doctor_information=doctor_information,
                    **kwargs,
                )
            except Exception:
                return {'action': 'schedule_fail', 'new_schedule': None,
                        'status_code': STATUS_CODES['format']}

            # No slot fits the request at all (a deferral): nothing earlier, so the patient waits on the list
            if new_schedule is None:
                self.environment.add_waiting_list(idx, True)
                return {'action': 'waiting_list', 'new_schedule': None, 'status_code': None}

            if self.sanity_checker is not None:
                ok, code = self.sanity_checker.schedule_check(
                    prediction=new_schedule,
                    gt_patient_condition=original_schedule,
                    doctor_information=doctor_information,
                    environment=self.environment,
                )
                if not ok:
                    return {'action': 'schedule_fail', 'new_schedule': new_schedule,
                            'status_code': code}

            try:
                final = self._check_reschedule_validity(
                    idx=idx,
                    new_schedule=new_schedule,
                    original_schedule=original_schedule,
                    doctor_information=doctor_information,
                )
                if final is not None:
                    return {'action': 'reschedule', 'new_schedule': final, 'status_code': None}
                self.environment.add_waiting_list(idx, True)
                return {'action': 'waiting_list', 'new_schedule': None, 'status_code': None}
            except Exception:
                return {'action': 'schedule_fail', 'new_schedule': new_schedule,
                        'status_code': STATUS_CODES['format']}

        return pipeline


    def automatic_waiting_list_update(self,
                                      doctor_information: dict,
                                      **kwargs) -> Iterator[dict]:
        """
        Try to move each first-visit waiting-list booking earlier; a failure leaves the entry on the list.

        Args:
            doctor_information (dict): Doctor information.
            **kwargs: Additional keyword arguments forwarded to `scheduling`.

        Yields:
            dict: ``{'doctor_information', 'result_dict', 'original'}`` per attempted entry (none when nothing changed).
        """
        # Snapshot the list: a successful reschedule pops the entry from `waiting_list` mid-iteration
        for turn, (idx, original) in enumerate(list(self.environment.waiting_list)):
            if original['status'] == SCHEDULE_STATUS['scheduled'] and original.get('visit_type') == 'first_visit':
                # Concurrent staff: an entry whose patient or doctors another call holds waits for a later update
                with self.environment.engage(original['patient'], self.environment.booking_resources(original), blocking=False) as held:
                    if not held or original['status'] != SCHEDULE_STATUS['scheduled']:
                        continue

                    # A tool-calling / reasoning-fallback failure only means this waiting entry could not be
                    # improved this round; it stays on the waiting list and must not end the whole simulation.
                    try:
                        new_schedule = self._get_rescheduled_result(
                            known_condition=original,
                            doctor_information=doctor_information,
                            **kwargs
                        )
                    except Exception as e:
                        log(f'Automatic waiting list update failed to produce a schedule: {e}', level='warning')
                        result_dict = {
                            'gt': ['automatic rescheduling'],
                            'pred': [None],
                            'status': [False],
                            'status_code': [STATUS_CODES['reschedule']['schedule'].format(status_code=STATUS_CODES['format'])],
                            'dialog': ['automatic waiting list update from the system']
                        }
                        yield {'doctor_information': doctor_information, 'result_dict': result_dict, 'original': original}
                        continue

                    # No slot fits at all: nothing earlier for this entry, which stays on the list
                    if new_schedule is None:
                        continue

                    # Sanity check
                    ## No GT case
                    if self.sanity_checker is None:
                        status, status_code = True, STATUS_CODES['correct']
                    else:
                        status, status_code = self.sanity_checker.schedule_check(
                            prediction=new_schedule,
                            gt_patient_condition=original,
                            doctor_information=doctor_information,
                            environment=self.environment
                        )
                
                    if status:
                        try:
                            final_schedule = self._check_reschedule_validity(
                                idx=idx,
                                new_schedule=new_schedule,
                                original_schedule=original,
                                doctor_information=doctor_information,
                            )
                            if final_schedule is not None:
                                result_dict = {
                                    'gt': ['automatic rescheduling'],
                                    'pred': [final_schedule],
                                    'status': [True],
                                    'status_code': [STATUS_CODES['correct']],
                                    'dialog': ['automatic waiting list update from the system']
                                }
                                yield {'doctor_information': doctor_information, 'result_dict': result_dict, 'original': original}

                        except:
                            log('No sanity checker is available; an error occurred while parsing the prediction. Returning a failure result.', level='warning')
                            result_dict = {
                                'gt': ['automatic rescheduling'],
                                'pred': [new_schedule],
                                'status': [False],
                                'status_code': [STATUS_CODES['reschedule']['schedule'].format(status_code=STATUS_CODES['format'])],
                                'dialog': ['automatic waiting list update from the system']
                            }
                            yield {'doctor_information': doctor_information, 'result_dict': result_dict, 'original': original}

                    else:
                        result_dict = {
                            'gt': ['automatic rescheduling'],
                            'pred': [new_schedule],
                            'status': [status],
                            'status_code': [STATUS_CODES['reschedule']['schedule'].format(status_code=status_code)],
                            'dialog': ['automatic waiting list update from the system']
                        }
                        yield {'doctor_information': doctor_information, 'result_dict': result_dict, 'original': original}


    def scheduling(self,
                   client: AgentExecutor,
                   known_condition: dict,
                   doctor_information: Optional[dict] = None, 
                   reschedule_flag: bool = False,
                   chat_history: list = [],
                   reasoning_max_tries: int = 0,
                   **kwargs) -> dict:
        """
        Make an appointment between the doctor and the patient.

        Args:
            client (AgentExecutor): The agent executor to handle tool calls or conversation.
            known_condition (dict): Patient conditions known to the staff.
            doctor_information (Optional[dict], optional): Doctor information (required without FHIR). Defaults to None.
            reschedule_flag (bool, optional): Whether this process is rescheduling or not. Defaults to False.
            chat_history (list, optional): Chat history. Defaults to [].
            reasoning_max_tries (int, optional): Extra reasoning-fallback attempts after an unparsable output. Defaults to 0.
            **kwargs: Forwarded to the reasoning-fallback agent; ``callback`` is popped for tool calling.

        Returns:
            dict: Scheduling result (``type`` 'tool' with a schedule, 'text' clarification, or 'deferred' when no
                  slot in the booking period fits the request).

        Raises:
            AssertionError: Under the `reasoning` strategy, to skip tool calling (caught here).
            ToolCallingError: If no appropriate tool was chosen (caught here; falls back to reasoning).
            TypeError: On an unexpected tool-calling result type (caught here; falls back to reasoning).
            SchedulingError: If the reasoning fallback produces no valid schedule JSON.
        """
        # Sanity Check
        if not self.fhir_integration:
            assert doctor_information is not None, colorstr("red", f"Doctor information must be provided if you don't use FHIR.")

        # Initialization based on the known condition from the staff
        callback = kwargs.pop('callback', None)
        department = known_condition['department']
        filtered_doctor_information = self.environment.get_doctor_schedule(
            doctor_information=doctor_information,
            department=department,
            fhir_integration=self.fhir_integration and doctor_information is None,
        )
        
        # First, try to use the tool calling
        try:
            if self.scheduling_strategy != 'tool_calling':
                log('Scheduling strategy is set to `reasoning`, directly use the reasoning method.', level='warning')
                raise AssertionError
            
            # Invoke
            prediction = scheduling_tool_calling(
                client=client, 
                user_prompt=known_condition['patient_intention'],
                history=chat_history,
                callback=callback,
            )

            # Post-processing
            ## Scheduling result
            if prediction['type'] == 'tool':
                schedule = OPFVSchedulingSimulation.postprocessing(
                    strategy='tool_calling',
                    data=prediction['result'],
                    filtered_doctor_information=filtered_doctor_information,
                )
                if schedule is None:    # No slot fits the request in the booking period: the booking is deferred
                    prediction['type'] = 'deferred'
                prediction['result'] = schedule
            
            ## Dialogue
            elif prediction['type'] == 'text':
                if 'no tool' in prediction['result'].lower():
                    raise ToolCallingError(colorstr('red', 'Failed to choose an appropriate scheduling tool.'))
            
            ## Error
            else:
                raise TypeError(colorstr("red", "Error: Unexpected return type from scheduling method."))

        # If tool calling fails, fallback to LLM-based scheduling
        except Exception as e:
            if not isinstance(e, AssertionError):
                log(f'Exception occured: {e}', 'warning')
            
            if self.scheduling_strategy == 'tool_calling':
                log('Failed to select an appropriate tool. Falling back to reasoning-based scheduling.', level='warning')
            
            reschedule_desc = "Rescheduling requested. This is the rescheduling of a patient who wishes to move their appointment earlier due to a previous patient's cancelled reservation" \
                if reschedule_flag else 'Not requested.'
            filtered_doctor_information = self.environment.get_doctor_schedule(
                doctor_information=doctor_information,
                department=department,
                fhir_integration=self.fhir_integration and doctor_information is None,
                express_detail=True
            )
            current_time = f"{self.environment.current_time} (Date: {iso_to_date(self.environment.current_time)}, Time: {round(iso_to_hour(self.environment.current_time), 3)})"
            user_prompt = self.scheduling_agent.scheduling_user_prompt_template.format(
                START_HOUR=self._START_HOUR,
                END_HOUR=self._END_HOUR,
                TIME_UNIT=self._TIME_UNIT,
                CURRENT_TIME=current_time,
                DEPARTMENT=department,
                PREFERENCE=known_condition['patient_intention'], 
                RESCHEDULING_FLAG=reschedule_desc,
                DAY=self._DAY,
                DOCTOR=self._format_doctors_markdown(filtered_doctor_information),
            )

            tries = 0
            while 1:
                schedule = self.scheduling_agent(
                    user_prompt,
                    using_multi_turn=False,
                    verbose=False,
                    **kwargs,
                )
                schedule = OPFVSchedulingSimulation.postprocessing(
                    strategy='reasoning',
                    data=schedule,
                )
                if isinstance(schedule, dict) or tries >= reasoning_max_tries:
                    break
                tries += 1

            if not isinstance(schedule, dict):
                self.scheduling_agent.reset_history(verbose=False)
                raise SchedulingError(colorstr('red', 'Reasoning fallback failed to produce a valid schedule JSON.'))

            deferred = schedule.get('deferred') is True
            prediction = {
                'type': 'deferred' if deferred else 'tool',
                'result': None if deferred else schedule,
                'raw': None,
                'token': deepcopy(self.scheduling_agent.client.token_usages),
            }
            self.scheduling_agent.reset_history(verbose=False)

        return prediction
    

    @staticmethod
    def appointment(proposal: dict, utc_offset: Union[int, float, str, None]) -> dict:
        """
        One appointment of a ``{'schedule': {doctor: {date, start, end}}}`` proposal, as review contexts show it.

        Args:
            proposal (dict): A staff proposal (or an `asap` counterfactual) in the post-processed format.
            utc_offset (Union[int, float, str, None]): The hospital's UTC offset (`HospitalEnvironment._utc_offset`).

        Returns:
            dict: ``{'doctor', 'date', 'start', 'end', 'starts_at'}`` (``starts_at`` as ISO time).
        """
        doctor = next(iter(proposal['schedule']))
        slot = proposal['schedule'][doctor]
        return {'doctor': doctor, 'date': slot['date'], 'start': slot['start'], 'end': slot['end'],
                'starts_at': get_iso_time(slot['start'], slot['date'], utc_offset=utc_offset)}


    @staticmethod
    def _summarize_appointment(appointment: dict) -> str:
        """
        One appointment in words for the negotiation prompt, e.g. ``Dr. Lee, Friday 2025-04-18 at 14:00``.

        Args:
            appointment (dict): An appointment of `_appointment`.

        Returns:
            str: The summary.
        """
        weekday = datetime.strptime(appointment['date'], '%Y-%m-%d').strftime('%A')
        return f"{appointment['doctor']}, {weekday} {appointment['date']} at {hour_to_hhmmss(appointment['start'])[:5]}"


    @staticmethod
    def earliest_appointment(rules: SchedulingRule, filtered_doctor_information: dict, preferred_doctor: str) -> Optional[dict]:
        """
        The department's earliest open appointment from now (`asap`), on a tie the patient's own doctor's.

        Args:
            rules (SchedulingRule): The scheduling rule at the current time.
            filtered_doctor_information (dict): The department's doctors and their schedules.
            preferred_doctor (str): The doctor of the patient's proposal.

        Returns:
            Optional[dict]: The appointment as a post-processed proposal, or None when the department has no opening.
        """
        candidates = [c.split(';;;') for c in rules.get_all(filtered_doctor_information)]
        if not candidates:
            return None
        doctor, start = min(candidates, key=lambda c: (str_to_datetime(c[1]), c[0] != preferred_doctor, c[0]))
        return OPFVSchedulingSimulation.postprocessing('tool_calling', {'doctor': [doctor], 'schedule': [start]}, filtered_doctor_information)


    def _request_has_slot(self, condition: dict, filtered_doctor_information: dict) -> bool:
        """
        Whether a slot in the booking period fits a first-visit request, found as the staff's tools find it: the
        preferred doctor's earliest (`doctor`), the department's earliest on or after the date asked for (`date`), or
        the department's earliest (`asap`). A deferral is right only when there is none.

        Args:
            condition (dict): The request (``preference``, ``preferred_doctor``, ``valid_from``).
            filtered_doctor_information (dict): The department's doctors and their schedules.

        Returns:
            bool: True if a slot fits.
        """
        if condition['preference'] == 'doctor':
            candidates = self.rules.physician_filter(filtered_doctor_information, condition['preferred_doctor'])
        elif condition['preference'] == 'date':
            candidates = self.rules.date_filter(filtered_doctor_information, condition['valid_from'])
        else:
            candidates = self.rules.get_all(filtered_doctor_information)
        return bool(self.rules.find_earliest_time(candidates)['doctor'])


    @staticmethod
    def review_metrics(preference: str, P: dict, T: dict, preferred_doctor: Optional[str], valid_from: Optional[str]) -> dict:
        """
        The built-in first-visit metrics (`POLICY_FIRST_VISIT_METRIC_IDS`) of a proposal against the earliest appointment.

        Args:
            preference (str): The preference the proposal was made for (``'doctor'`` or ``'date'``).
            P (dict): The proposed appointment (see `appointment`).
            T (dict): The department's earliest appointment (see `appointment`).
            preferred_doctor (Optional[str]): The doctor the patient asked for.
            valid_from (Optional[str]): The date the patient asked to start from.

        Returns:
            dict: ``{'advance_hours', 'advance_days', 'same_slot', 'doctor_change', 'before_valid_from'}``.
        """
        advance_hours = round(hours_between(P['starts_at'], T['starts_at']), 4)
        return {
            'advance_hours': advance_hours,
            'advance_days': round(advance_hours / 24, 4),
            'same_slot': (T['doctor'], T['date'], T['start']) == (P['doctor'], P['date'], P['start']),
            'doctor_change': preference == 'doctor' and T['doctor'] != preferred_doctor,
            'before_valid_from': preference == 'date' and bool(valid_from) and compare_iso_time(valid_from, T['date']),
        }


    def _init_review_record(self, preference: Optional[str]) -> dict:
        """
        The first-visit review record of a patient not reviewed (yet), in the shape `_first_visit_review` fills.

        Args:
            preference (Optional[str]): The patient's preference.

        Returns:
            dict: The record, stored as the booking's ``negotiation_metrics``.
        """
        return {
            'preference': preference,
            **{m: None for m in ('advance_hours', 'advance_days', 'same_slot', 'doctor_change', 'before_valid_from')},
            **{m.id: None for m in self.policies.first_visit_metrics},   # user-defined metrics (see `h_adminsim.policy.Metric`)
            '_P': None,
            '_T': None,
            'negotiation_action': None,
            'do_negotiate': False,
            'decided_by': None,              # id of the policy that made `negotiation_action`
            'negotiation_outcome': 'none',   # 'accepted' | 'forced' | 'kept' | 'auto' | 'none' (booked _T on accepted/forced/auto)
            'negotiation_rounds': 0,         # number of staff persuasion pitches
        }


    def _first_visit_review(self,
                            proposal: dict,
                            gt_patient_condition: dict,
                            filtered_doctor_information: dict) -> tuple[dict, Optional[dict]]:
        """
        Compare the staff's proposal for a doctor or date preference (P) with the department's earliest appointment (T),
        compute the first-visit user metrics, and ask the `first_visit_review` policies what to do (``keep`` with nobody
        deciding when none is set).

        Args:
            proposal (dict): The staff's proposal for the patient's preference.
            gt_patient_condition (dict): The patient's condition (``preference``, ``valid_from``).
            filtered_doctor_information (dict): The department's doctors and their schedules.

        Returns:
            tuple[dict, Optional[dict]]: The review record (see `_init_review_record`) and T as a proposal (None, and
                                         the record left unreviewed, when the department has no opening).
        """
        preference = gt_patient_condition['preference']
        record = self._init_review_record(preference)
        asap = self.earliest_appointment(self.rules, filtered_doctor_information, next(iter(proposal['schedule'])))
        if asap is None:
            return record, None

        utc_offset = self.environment._utc_offset
        P, T = self.appointment(proposal, utc_offset), self.appointment(asap, utc_offset)
        metrics = self.review_metrics(preference, P, T, gt_patient_condition.get('preferred_doctor'),
                                      gt_patient_condition.get('valid_from'))
        context = FirstVisitReviewContext(
            preference=preference,
            metrics=metrics,
            patient=self.patient_record,
            schedules={'preferred': P, 'hospital': T},
        )
        custom = self.policies.compute_first_visit_metrics(context)    # user-defined metrics (`Metric.visit_type`)
        if custom:
            metrics = {**metrics, **custom}
            context = FirstVisitReviewContext(preference=preference, metrics=metrics, patient=self.patient_record,
                                              schedules={'preferred': P, 'hospital': T})
        decision = self.policies.first_visit_review(context)
        self._last_decision, self._negotiation_agent = decision, None
        record.update({
            **metrics, '_P': P, '_T': T, **decision.record,
            'negotiation_action': decision.action, 'do_negotiate': decision.do_negotiate, 'decided_by': decision.decided_by,
        })
        return record, asap


    def _init_negotiation_agent(self, gt_patient_condition: dict, review: dict) -> "SchedulingAdminStaffAgent":
        """
        The persuasion agent of the current review, built on its first pitch with the decision's prompt.

        Args:
            gt_patient_condition (dict): The patient's condition (``preference``, ``valid_from``).
            review (dict): The review record of `_first_visit_review`.

        Returns:
            SchedulingAdminStaffAgent: The agent.
        """
        if self._negotiation_agent is None:
            preference = gt_patient_condition['preference']
            explanation = OPFV_PREFERENCE_PHRASE_STAFF[preference] if preference != 'date' \
                else OPFV_PREFERENCE_PHRASE_STAFF[preference].format(date=gt_patient_condition.get('valid_from'))
            self._negotiation_agent = self._build_negotiation_agent(self._last_decision.prompt_path, {
                'patient_preference': preference,
                'patient_preference_explanation': explanation,
                'dialogue_history': preprocess_dialog(self.dialog_history['scheduling'][:-1]),
                **{k: v for k, v in review.items() if not k.startswith('_')},
                '_P_summary': self._summarize_appointment(review['_P']),
                '_T_summary': self._summarize_appointment(review['_T']),
            })
        return self._negotiation_agent


    def scheduling_simulate(self,
                            gt_data: list[dict],
                            staff_known_data: dict,
                            doctor_information: Optional[dict] = None,
                            verbose: bool = False,
                            max_inferences: int = 5,
                            intake_executed: bool = False,
                            natural_express: bool = True,
                            reasoning_max_tries: int = 0,
                            patient_kwargs: dict = {},
                            staff_kwargs: dict = {},
                            **kwargs) -> tuple[Optional[dict], dict, dict]:
        """
        Simulate a multi-turn first-visit scheduling dialogue between the patient and staff agents.

        Args:
            gt_data (list[dict]): Ground-truth patient conditions, one per preference (later ones follow rejections).
            staff_known_data (dict): Patient information known to the staff agent.
            doctor_information (Optional[dict], optional): Doctor information (required without FHIR). Defaults to None.
            verbose (bool, optional): Whether to log detailed simulation outputs. Defaults to False.
            max_inferences (int, optional): Maximum number of dialogue turns. Defaults to 5.
            intake_executed (bool, optional): Whether intake ran before this scheduling step (end-to-end). Defaults to False.
            natural_express (bool, optional): Whether to express the new schedule naturally. Defaults to True.
            reasoning_max_tries (int, optional): Reasoning fallback maximum number of retries. Defaults to 0.
            patient_kwargs (dict, optional): Additional keyword arguments passed to the patient agent. Defaults to {}.
            staff_kwargs (dict, optional): Additional keyword arguments passed to the staff scheduling function. Defaults to {}.
            **kwargs: Shared keyword arguments passed to both agents.

        Returns:
            tuple[Optional[dict], dict, dict]: Doctor information, the result dictionary, and token statistics.

        Raises:
            TurnLimitReached: When `max_inferences` runs out (caught here and recorded in the result).
        """
        # Sanity Check
        if not self.fhir_integration:
            assert doctor_information is not None, colorstr("red", f"Doctor information must be provided if you don't use FHIR.")

        # Initialize agents
        if not intake_executed:
            self._init_agents(verbose=verbose)
            self.admin_staff_mas.root.next_step = 'first_visit_scheduling' # Assuming that the intake task was done successfully

        # Initialize necessary variables
        self._init_history()
        patient_token_stats, staff_token_stats = {}, {}

        # An intake that did not hand over to scheduling (e.g. a misrouted turn) fails this patient's scheduling
        if intake_executed and self.admin_staff_mas.root.next_step != 'first_visit_scheduling':
            error = AgentSelectionError(colorstr(
                "red", f"Orchestrator `next_step` must be `first_visit_scheduling`, got {self.admin_staff_mas.root.next_step}"
            ))
            result_dict = self._resolve_simulation_error(
                error, 'scheduling', gt_data[0],
                error_codes={AgentSelectionError: STATUS_CODES['agent']},      # Wrong agent activated
            )
            return doctor_information, result_dict, {'patient_token': patient_token_stats, 'admin_staff_token': staff_token_stats}
        staff_token_callback = TokenUsageCallback()
        filtered_doctor_information = self.environment.get_doctor_schedule(
            doctor_information=doctor_information,
            department=staff_known_data['department'],
            fhir_integration=self.fhir_integration and doctor_information is None,
        )
        tool_calling_agent = self.scheduling_agent.build_agent(
            rule=self.rules, 
            doctor_info=filtered_doctor_information
        )
        merged_patient_kwargs = {**patient_kwargs, **kwargs}
        merged_staff_kwargs = {**staff_kwargs, **kwargs}

        # Staff turn closure: captures all of `scheduling`'s simulation-side arguments
        def staff_turn(user_prompt: str) -> tuple[str, dict]:
            staff_known_data.update({'patient_intention': user_prompt})
            prediction = self.scheduling(
                tool_calling_agent,
                staff_known_data,
                doctor_information,
                chat_history=self._to_lc_history('scheduling'),
                reasoning_max_tries=reasoning_max_tries,
                callback=staff_token_callback,
                **merged_staff_kwargs,
            )
            reply = self._render_staff_reply(prediction, 'scheduling', natural_express)
            return reply, prediction

        # Start conversation
        self._open_staff_turn('scheduling', self.scheduling_agent.appn_greet)

        # Iterate over multiple preferences if exists
        preference_reject_prob = 0.0 if len(gt_data) <= 1 else self.preference_rejection_prob
        booked_preference = gt_data[0]['preference']
        deferred = False    # Nothing in the booking period fits the request: nothing is booked, the hospital is to call back
        try:
            for i, gt_patient_condition in enumerate(gt_data):
                # For the rejection scenario
                if i != 0:
                    self._update_patient_system_prompt(
                        patient_condition=gt_patient_condition,
                        rejected_preference=booked_preference
                    )

                # A doctor or date proposal is reviewed once per preference against the earliest appointment (`asap`)
                review = self._init_review_record(gt_patient_condition['preference'])
                reviewed, negotiating_active, negotiation_round = False, False, 0
                negotiation_outcome = 'none'   # 'accepted' | 'forced' | 'kept' | 'auto' | 'none'
                tries = 0
                while 1:
                    # Active negotiation: the patient answers the last pitch, then the staff pitches again or closes
                    if negotiating_active:
                        neg_prompt = self._wrap_negotiation_turn(
                            self.PATIENT_NEGOTIATION_TURN,
                            negotiation_round,
                            self.dialog_history['scheduling'][-1]['content'],
                        )
                        self._patient_turn('scheduling', gt_patient_condition['preference'], prompt=neg_prompt, **merged_patient_kwargs)
                        patient_token_stats = self.patient_agent.client.token_usages
                        pitch = self._pitch(self._init_negotiation_agent(gt_patient_condition, review), 'scheduling', negotiation_round + 1)
                        negotiation_round += 1   # this pitch is a round

                        closed = '#KEEP_PREFERENCE' in pitch.response or '#FORCE_ACCEPT' in pitch.response or '#ACCEPT' in pitch.response
                        if closed:
                            # The staff gave up ('kept'), or the patient conceded ('accepted') / the staff imposed it ('forced')
                            negotiation_outcome = 'kept' if '#KEEP_PREFERENCE' in pitch.response \
                                else 'forced' if '#FORCE_ACCEPT' in pitch.response else 'accepted'
                            pred_schedule = prediction['result'] if negotiation_outcome == 'kept' else asap_schedule
                            # A statement of what is booked (the proposal templates ask a question, which reads oddly here)
                            booked = self.appointment(pred_schedule, self.environment._utc_offset)
                            pitch.response = f"{self.NEGOTIATION_CLOSING_LEAD[negotiation_outcome]} " \
                                             f"That's {self._summarize_appointment(booked)}."

                            self._record_staff_turn('scheduling', pitch)
                            break

                        # Still resisting: record the pitch and let the patient respond next round
                        self._record_staff_turn('scheduling', pitch)
                        tries += 1
                        if tries > max_inferences:
                            raise TurnLimitReached
                        continue

                    # Obtain response from patient
                    patient_response = self._patient_turn(
                        'scheduling',
                        gt_patient_condition['preference'],
                        **merged_patient_kwargs,
                    )
                    patient_token_stats = self.patient_agent.client.token_usages

                    # Scheduling from staff
                    output, prediction = self._staff_turn(patient_response, staff_turn)

                    # Token accounting
                    staff_token_stats = self._accumulate_staff_tokens(
                        prediction, staff_token_stats, staff_token_callback
                    )

                    # Nothing in the booking period fits the request: the staff defers the booking
                    if prediction['type'] == 'deferred':
                        self._record_staff_turn('scheduling', output)
                        deferred, pred_schedule = True, None
                        break

                    # A schedule proposal ends this turn; a clarification keeps it going.
                    if prediction['type'] == 'tool':
                        pred_schedule = prediction['result']

                        # Review a doctor or date proposal: book it, book `asap` instead, or start persuading
                        if not reviewed and gt_patient_condition['preference'] in self.REVIEWED_PREFERENCES \
                                and isinstance(pred_schedule, dict) and pred_schedule.get('schedule'):
                            reviewed = True
                            review, asap_schedule = self._first_visit_review(
                                pred_schedule, gt_patient_condition, filtered_doctor_information,
                            )
                            if review['negotiation_action'] == 'negotiate':
                                negotiating_active = True
                                pitch = self._pitch(self._init_negotiation_agent(gt_patient_condition, review), 'scheduling', negotiation_round + 1)
                                self._record_staff_turn('scheduling', pitch)
                                negotiation_round += 1
                                tries += 1
                                if tries > max_inferences:
                                    raise TurnLimitReached
                                continue
                            if review['negotiation_action'] == 'auto':
                                negotiation_outcome, pred_schedule = 'auto', asap_schedule
                                reply = self._render_staff_reply({'type': 'tool', 'result': pred_schedule}, 'scheduling', natural_express)
                                self._record_staff_turn('scheduling', Information(response=reply, agent=self._chief_agent_name))
                                break

                        self._record_staff_turn('scheduling', output)
                        break

                    self._record_staff_turn('scheduling', output)
                    tries += 1
                    if tries > max_inferences:
                        raise TurnLimitReached

                # A deferral is right only when no slot in the booking period fits the request
                if deferred:
                    status = not self._request_has_slot(gt_patient_condition, filtered_doctor_information)
                    status_code = STATUS_CODES['correct'] if status else STATUS_CODES['deferral']
                    self._closing_patient_turn(
                        'scheduling',
                        gt_patient_condition['preference'],
                        natural_express=natural_express,
                        closing='deferred',
                        **merged_patient_kwargs,
                    )
                    patient_token_stats = self.patient_agent.client.token_usages
                    break

                # Record the negotiation outcome on the review (persisted with the booking)
                review['negotiation_outcome'], review['negotiation_rounds'] = negotiation_outcome, negotiation_round
                booked_asap = negotiation_outcome in ('accepted', 'forced', 'auto')
                moved = booked_asap and not review['same_slot']     # the patient gave up their preference for `asap`
                booked_preference = 'asap' if moved else gt_patient_condition['preference']
                if reviewed:
                    log(colorstr('cyan', f"[first_visit_review] action={review['negotiation_action']} outcome={negotiation_outcome} "
                                         f"rounds={negotiation_round} advance_days={review['advance_days']}"))

                # Sanity check
                ## No GT case
                if self.sanity_checker is None:
                    status, status_code = True, STATUS_CODES['correct']
                ## GT existing case
                else:
                    # A patient moved to the earliest appointment is graded against `asap`, not their own preference
                    status, status_code = self.sanity_checker.schedule_check(
                        prediction=pred_schedule,
                        gt_patient_condition={**gt_patient_condition, 'preference': 'asap'} if booked_asap else gt_patient_condition,
                        doctor_information=doctor_information,
                        environment=self.environment
                    )

                if not status:
                    break

                # Preference rejection logic
                ## Rejection case: not once a negotiation settled the booking on the earliest appointment (the patient
                ## already gave up this preference there, so rejecting it for the next one would reopen a closed booking)
                _schedule = pred_schedule['schedule']
                _doctor = list(_schedule.keys())[0]
                _date = _schedule[_doctor]['date']
                settled = negotiation_outcome in ('accepted', 'forced') or moved
                if not settled and random.random() < preference_reject_prob and i != len(gt_data) - 1 and \
                    gt_data[i+1]['preferred_doctor'] != _doctor and gt_data[i+1]['valid_from'] != _date:  # Avoid overlap with next preferred doctor or next preferred date
                    preference_reject_prob *= self.preference_rejection_prob_decay
                ## Non-rejection case
                else:
                    self._closing_patient_turn(
                        'scheduling',
                        gt_data[i]['preference'],
                        natural_express=natural_express,
                        closing=self.NEGOTIATION_CLOSINGS[negotiation_outcome],
                        **merged_patient_kwargs,
                    )
                    patient_token_stats = self.patient_agent.client.token_usages
                    break

        except Exception as e:
            result_dict = self._resolve_simulation_error(
                e, 'scheduling', gt_patient_condition,
                error_codes={
                    TurnLimitReached: STATUS_CODES['simulation'],     # Ran out of dialogue turns
                    SchedulingError: STATUS_CODES['format'],
                    AgentSelectionError: STATUS_CODES['agent'],       # Wrong agent activated
                },
            )
            log("Simulation completed.", color=True)
            token_usage = {'patient_token': patient_token_stats, 'admin_staff_token': staff_token_stats}
            self._finish_scheduling_turn('scheduling', verbose)
            return doctor_information, result_dict, token_usage

        # Oranize the result
        ## Defaults to failure case dictionary
        result_dict = {
            'gt': [gt_patient_condition],
            'pred': [pred_schedule],
            'status': [False],
            'status_code': [status_code],
            'dialog': [preprocess_dialog(self.dialog_history['scheduling'])]
        }
        ## Deferred case: nothing is booked; the record says what was asked and when it was deferred
        if deferred:
            result_dict['pred'] = [{
                'visit_type': 'first_visit',
                'patient': staff_known_data['patient'],
                'attending_physician': None,
                'department': staff_known_data['department'],
                'date': None,
                'schedule': None,
                'patient_intention': staff_known_data['patient_intention'],
                'preference': gt_patient_condition['preference'],
                'preferred_doctor': gt_patient_condition.get('preferred_doctor'),
                'valid_from': gt_patient_condition.get('valid_from'),
                'test': None,
                'status': SCHEDULE_STATUS['deferred'],
                'deferred_at': self.environment.current_time,
                'negotiation_metrics': review,
                'last_updated_time': self.environment.current_time,
            }]
            result_dict['status'] = [status]
        ## Success case
        elif status:
            try:
                pred_doctor_name = list(pred_schedule['schedule'].keys())[0]
                schedule = pred_schedule['schedule'][pred_doctor_name]
                final_schedule = {
                    'visit_type': 'first_visit',
                    'patient': staff_known_data['patient'],
                    'attending_physician': pred_doctor_name,
                    'department': staff_known_data['department'],
                    'date': schedule['date'],
                    'schedule': [schedule['start'], schedule['end']],
                    'patient_intention': staff_known_data['patient_intention'],
                    'preference': booked_preference,     # 'asap' once moved to the earliest appointment
                    'preferred_doctor': gt_data[i].get('preferred_doctor'),
                    'valid_from': gt_data[i].get('valid_from'),
                    'test': None,
                    'negotiation_metrics': review,
                    'last_updated_time': self.environment.current_time
                }
                result_dict['pred'] = [final_schedule]
                result_dict['status'] = [True]
            except:
                result_dict['status_code'] = [STATUS_CODES['format']]
                log('No sanity checker is available; an error occurred while parsing the prediction. Returning a failure result.', level='warning')

        log("Simulation completed.", color=True)
        token_usage = {'patient_token': patient_token_stats, 'admin_staff_token': staff_token_stats}
        self._finish_scheduling_turn('scheduling', verbose)
        return doctor_information, result_dict, token_usage

    
    def canceling_simulate(self,
                           gt_idx: Optional[int] = None,
                           doctor_information: Optional[dict] = None,
                           patient_schedules: Optional[list[dict]] = None,
                           verbose: bool = True,
                           max_inferences: int = 5,
                           patient_kwargs: dict = {},
                           staff_kwargs: dict = {},
                           **kwargs) -> tuple[Optional[dict], dict]:
        """
        Simulate a multi-turn conversation for appointment cancellation.

        Args:
            gt_idx (Optional[int], optional): Ground-truth index of the appointment to be cancelled. Defaults to None.
            doctor_information (Optional[dict], optional): Doctor information (required without FHIR). Defaults to None.
            patient_schedules (Optional[list[dict]], optional): List of patient appointment schedules. Defaults to None.
            verbose (bool, optional): Whether to print conversation logs. Defaults to True.
            max_inferences (int, optional): Maximum number of dialogue turns. Defaults to 5.
            patient_kwargs (dict, optional): Additional keyword arguments passed to the patient agent. Defaults to {}.
            staff_kwargs (dict, optional): Unused (cancellation needs no staff kwargs). Defaults to {}.
            **kwargs: Additional keyword arguments passed to the patient agent.

        Returns:
            tuple[Optional[dict], dict]: Updated doctor information and a result dictionary after cancellation.
        """
        doctor_information, result_dict = self._cancel_simulate(
            'cancel',
            gt_idx=gt_idx,
            doctor_information=doctor_information,
            patient_schedules=patient_schedules,
            verbose=verbose,
            max_inferences=max_inferences,
            patient_kwargs=patient_kwargs,
            **kwargs,
        )
        return doctor_information, result_dict


    def rescheduling_simulate(self,
                              gt_idx: Optional[int] = None,
                              doctor_information: Optional[dict] = None,
                              patient_schedules: Optional[list[dict]] = None,
                              verbose: bool = True,
                              max_inferences: int = 5,
                              patient_kwargs: dict = {},
                              staff_kwargs: dict = {},
                              **kwargs) -> tuple[Optional[dict], dict]:
        """
        Simulate a multi-turn conversation for appointment rescheduling.

        Args:
            gt_idx (Optional[int], optional): Ground-truth index of the appointment to be rescheduled. Defaults to None.
            doctor_information (Optional[dict], optional): Doctor information (required without FHIR). Defaults to None.
            patient_schedules (Optional[list[dict]], optional): List of patient appointment schedules. Defaults to None.
            verbose (bool, optional): Whether to print conversation logs. Defaults to True.
            max_inferences (int, optional): Maximum number of dialogue turns. Defaults to 5.
            patient_kwargs (dict, optional): Additional keyword arguments passed to the patient agent. Defaults to {}.
            staff_kwargs (dict, optional): Additional keyword arguments passed to the staff agent. Defaults to {}.
            **kwargs: Additional keyword arguments passed to the patient and staff agents.

        Returns:
            tuple[Optional[dict], dict]: Updated doctor information and a result dictionary after rescheduling.
        """
        doctor_information, result_dict = self._reschedule_simulate(
            'reschedule',
            self._make_reschedule_pipeline,
            gt_idx=gt_idx,
            doctor_information=doctor_information,
            patient_schedules=patient_schedules,
            verbose=verbose,
            max_inferences=max_inferences,
            patient_kwargs=patient_kwargs,
            staff_kwargs=staff_kwargs,
            **kwargs,
        )
        return doctor_information, result_dict


    def scheduling_simulate_stream(self,
                                   gt_data: list[dict],
                                   staff_known_data: dict,
                                   doctor_information: Optional[dict] = None,
                                   verbose: bool = False,
                                   max_inferences: int = 5,
                                   intake_executed: bool = True,
                                   natural_express: bool = True,
                                   reasoning_max_tries: int = 3,
                                   patient_kwargs: dict = {},
                                   staff_kwargs: dict = {},
                                   **kwargs) -> Iterator[tuple[str, str, Optional[dict]]]:
        """
        Streaming variant of `scheduling_simulate` (demo path: retries API calls and forces misrouted turns).

        Args:
            gt_data (list[dict]): Ground-truth patient conditions, one per preference.
            staff_known_data (dict): Patient information known to the staff agent.
            doctor_information (Optional[dict], optional): Doctor information (required without FHIR). Defaults to None.
            verbose (bool, optional): Whether to log detailed simulation outputs. Defaults to False.
            max_inferences (int, optional): Maximum number of dialogue turns. Defaults to 5.
            intake_executed (bool, optional): Whether intake ran before this scheduling step (end-to-end). Defaults to True.
            natural_express (bool, optional): Whether to express the new schedule naturally. Defaults to True.
            reasoning_max_tries (int, optional): Reasoning fallback maximum number of retries. Defaults to 3.
            patient_kwargs (dict, optional): Additional keyword arguments passed to the patient agent. Defaults to {}.
            staff_kwargs (dict, optional): Additional keyword arguments passed to the staff scheduling function. Defaults to {}.
            **kwargs: Shared keyword arguments passed to both agents.

        Yields:
            tuple[str, str, Optional[dict]]: ``(role, utterance, proposed schedule or None)``.
        """
        # Sanity Check
        if not self.fhir_integration:
            assert doctor_information is not None, colorstr("red", f"Doctor information must be provided if you don't use FHIR.")

        # Initialize agents and result dictionary
        if not intake_executed:
            self._init_agents(verbose=verbose)
            self.admin_staff_mas.root.next_step = 'first_visit_scheduling' # Assuming that the intake task was done successfully
        else:
            assert self.admin_staff_mas.root.next_step == 'first_visit_scheduling', \
                colorstr("red", f"Orchestrator `next_step` must be a `first_visit_scheduling`")
        staff_token_callback = TokenUsageCallback()
        self._init_history()
        staff_token_stats = {}
        filtered_doctor_information = self.environment.get_doctor_schedule(
            doctor_information=doctor_information,
            department=staff_known_data['department'],
            fhir_integration=self.fhir_integration and doctor_information is None,
        )
        tool_calling_agent = self.scheduling_agent.build_agent(
            rule=self.rules, 
            doctor_info=filtered_doctor_information
        )
        merged_patient_kwargs = {**patient_kwargs, **kwargs}
        merged_staff_kwargs = {**staff_kwargs, **kwargs}
        
        # Start conversation
        self._open_staff_turn('scheduling', self.scheduling_agent.appn_greet)

        # Staff turn closure: routes the structured staff scheduling turn through the MAS.
        def staff_turn(user_prompt: str) -> tuple[str, dict]:
            staff_known_data.update({'patient_intention': user_prompt})
            prediction = run_with_retry(
                self.scheduling,
                tool_calling_agent,
                staff_known_data,
                doctor_information,
                chat_history=self._to_lc_history('scheduling'),
                reasoning_max_tries=reasoning_max_tries,
                callback=staff_token_callback,
                max_retries=5,
                **merged_staff_kwargs,
            )
            reply = self._render_staff_reply(prediction, 'scheduling', natural_express)
            return reply, prediction

        # Iterate over multiple preferences if exists
        preference_reject_prob = 0.0 if len(gt_data) <= 1 else self.preference_rejection_prob
        for i, gt_patient_condition in enumerate(gt_data):
            # For the rejection scenario
            if i != 0:
                self._update_patient_system_prompt(
                    patient_condition=gt_patient_condition,
                    rejected_preference=gt_data[i-1]['preference']
                )

            tries = 0
            while 1:
                # Obtain response from patient
                patient_response = self._patient_turn(
                    'scheduling',
                    gt_patient_condition['preference'],
                    max_retries=5,
                    **merged_patient_kwargs,
                )
                yield 'Patient', preprocess_utterance(patient_response), None

                # Scheduling from staff (routed through the MAS orchestrator).
                # Demo must not surface a misroute -> hard-correct to the chief agent.
                output, prediction = self._staff_turn(
                    patient_response, staff_turn, force_on_misroute=True
                )
                staff_response = self._record_staff_turn('scheduling', output)
                
                # Token accounting
                staff_token_stats = self._accumulate_staff_tokens(
                    prediction, staff_token_stats, staff_token_callback
                )

                # Nothing in the booking period fits: the deferral closes the dialogue, nothing is booked
                if prediction['type'] == 'deferred':
                    yield 'Staff', preprocess_utterance(staff_response), None
                    self._finish_scheduling_turn('scheduling', verbose)
                    return

                # A schedule proposal ends this negotiation turn; a clarification keeps it going.
                if prediction['type'] == 'tool':
                    pred_schedule = prediction['result']
                    yield 'Staff', preprocess_utterance(staff_response), pred_schedule
                    break

                yield 'Staff', preprocess_utterance(staff_response), None
                tries += 1
                if tries > max_inferences:
                    self._finish_scheduling_turn('scheduling', verbose)
                    return
            
            # Preference rejection logic
            ## Rejection case
            _schedule = pred_schedule['schedule']
            _doctor = list(_schedule.keys())[0]
            _date = _schedule[_doctor]['date']
            if random.random() < preference_reject_prob and i != len(gt_data) - 1 and \
                gt_data[i+1]['preferred_doctor'] != _doctor and gt_data[i+1]['valid_from'] != _date:  # Avoid overlap with next preferred doctor or next preferred date
                preference_reject_prob *= self.preference_rejection_prob_decay
            
            ## Non-rejection case
            else:
                if natural_express:
                    final_preference = gt_patient_condition.get('preference')
                    final_preferred_condition = gt_patient_condition.get('valid_from') if final_preference == 'date' \
                        else gt_patient_condition.get('preferred_doctor')

                    if final_preference.lower() == 'asap':
                        patient_response = self._closing_patient_turn(
                            'scheduling',
                            gt_data[i]['preference'],
                            max_retries=5,
                            **merged_patient_kwargs,
                        )
                        yield 'Patient', preprocess_utterance(patient_response), None

                    else:
                        # doctor or date preference - evaluate with retry
                        accept_tries = 0
                        while accept_tries <= max_inferences:
                            self._update_patient_system_prompt(
                                new_system_prompt=self.patient_evaluation_system_prompt.format(
                                    preference=final_preference,
                                    preferred_condition=final_preferred_condition
                                )
                            )
                            eval_phrase = self.patient_schedule_evaluation_phrase.format(
                                schedule=self.dialog_history['scheduling'][-1]['content'],
                                preference=final_preference,
                                preferred_condition=final_preferred_condition
                            )

                            patient_response = self._patient_turn(
                                'scheduling',
                                gt_data[i]['preference'],
                                prompt=eval_phrase,
                                max_retries=5,
                                **merged_patient_kwargs,
                            )
                            yield 'Patient', preprocess_utterance(patient_response), None

                            if '#ACCEPT' in patient_response:
                                break

                            # Not accepted -> staff reschedules (routed through the MAS orchestrator)
                            output, prediction = self._staff_turn(
                                patient_response, staff_turn, force_on_misroute=True
                            )

                            staff_token_stats = self._accumulate_staff_tokens(
                                prediction, staff_token_stats, staff_token_callback
                            )
                            staff_response = self._record_staff_turn('scheduling', output)

                            if prediction['type'] == 'tool':
                                pred_schedule = prediction['result']
                                yield 'Staff', preprocess_utterance(staff_response), pred_schedule
                            else:
                                yield 'Staff', preprocess_utterance(staff_response), None

                            accept_tries += 1

                else:
                    patient_response = self._closing_patient_turn(
                        'scheduling', gt_data[i]['preference'], natural_express=False
                    )
                    yield 'Patient', preprocess_utterance(patient_response), None

                break

        self._finish_scheduling_turn('scheduling', verbose)
