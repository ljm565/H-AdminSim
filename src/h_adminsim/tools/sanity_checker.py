from decimal import Decimal
from typing import Union, Optional, TYPE_CHECKING

from h_adminsim.registry.errors import STATUS_CODES
from h_adminsim.utils import colorstr
from h_adminsim.utils.common_utils import (
    iso_to_hour,
    get_iso_time,
    compare_iso_time,
    normalize_unavailable,
    convert_segment_to_time,
    convert_time_to_segment,
    group_consecutive_segments,
    unavailable_blocked_interval,
)

if TYPE_CHECKING:
    from h_adminsim.environment.hospital import HospitalEnvironment




class SanityChecker:
    def __init__(self,
                 start_hour: Optional[float] = None,
                 end_hour: Optional[float] = None,
                 time_unit: Optional[float] = None,):
        """
        Store the hospital day window and time unit used by the schedule checks.

        Args:
            start_hour (Optional[float], optional): Hospital opening hour. Defaults to None.
            end_hour (Optional[float], optional): Hospital closing hour. Defaults to None.
            time_unit (Optional[float], optional): Time-slot length in hours. Defaults to None.
        """
        # Initialization
        self._START_HOUR = start_hour
        self._END_HOUR = end_hour
        self._TIME_UNIT = time_unit


    def intake_check(self,
                     prediction: dict, 
                     gt: dict,
                     conversations: str) -> tuple[dict[str, bool], dict[str, str]]:
        """
        Check the intake prediction (patient info, department) against the ground truth and the dialogue.

        Args:
            prediction (dict): Model output with ``patient`` (dict) and ``department`` (list; first item is checked).
            gt (dict): Ground truth with ``patient`` (dict) and ``department`` (list of acceptable departments).
            conversations (str): Full patient-staff dialogue text.

        Returns:
            tuple[dict[str, bool], dict[str, str]]: Pass flags and status codes, each keyed by ``'patient'`` and ``'staff'``.
        """
        ############################ Incomplete simulation case #############################
        patient_agent_status, patient_agent_status_code = True, STATUS_CODES['correct']
        if not all(v.lower() in conversations.lower() for k, v in gt['patient'].items()):
            patient_agent_status, patient_agent_status_code = False, STATUS_CODES['simulation']
        
        ############################ Check the prediciton format #############################
        if not isinstance(prediction['patient'], dict):
            return {'patient': patient_agent_status, 'staff': False}, \
                {'patient': patient_agent_status_code, 'staff': STATUS_CODES['format']}   # Could not be parsed as a dictionary
        
        ############################ Check with the ground truth #############################
        wrong_department = prediction['department'][0] not in gt['department']
        wrong_info = not all(v == 'none' or v.lower() in conversations.lower() for k, v in prediction['patient'].items())   # Check whether the the not 'none' values are same or not
        if wrong_department and wrong_info:
            return {'patient': patient_agent_status, 'staff': False}, \
                {'patient': patient_agent_status_code, 'staff': STATUS_CODES['department & patient']}
        elif wrong_department:
            return {'patient': patient_agent_status, 'staff': False}, \
                {'patient': patient_agent_status_code, 'staff': STATUS_CODES['department']}
        elif wrong_info:
            return {'patient': patient_agent_status, 'staff': False}, \
                {'patient': patient_agent_status_code, 'staff': STATUS_CODES['patient']}
        
        return {'patient': patient_agent_status, 'staff': True}, \
            {'patient': patient_agent_status_code, 'staff': STATUS_CODES['correct']}
    

    def _check_is_earliest(self, 
                           prediction: dict, 
                           gt_patient_condition: dict, 
                           doctor_information: dict, 
                           environment: "HospitalEnvironment",
                           min_time: Optional[str] = None ) -> bool:
        """
        Check that no earlier free consultation slot exists than the predicted one.

        Asserts (AssertionError) that the prediction itself starts after the current time and ``min_time``.

        Args:
            prediction (dict): Prediction with ``schedule`` = ``{doctor: {'date', 'start', 'end'}}``.
            gt_patient_condition (dict): Ground truth with ``department``, ``preference`` and ``valid_from``.
            doctor_information (dict): Doctors' schedules.
            environment (HospitalEnvironment): Provides the current time and UTC offset.
            min_time (Optional[str], optional): Earliest acceptable ISO start time. Defaults to None.

        Returns:
            bool: True if the prediction is the earliest available slot.
        """
        # Init grount thruth values
        department = gt_patient_condition['department']
        preference_type = gt_patient_condition['preference']
        valid_from = gt_patient_condition['valid_from']
        fixed_schedules = environment.get_doctor_schedule(doctor_information=doctor_information, department=department)['doctor']

        # Get predicted results
        pred_doctor_name = list(prediction['schedule'].keys())[0]
        pred_start = prediction['schedule'][pred_doctor_name]['start']
        pred_end = prediction['schedule'][pred_doctor_name]['end']
        pred_date = prediction['schedule'][pred_doctor_name]['date']
        current_time = environment.current_time
        utc_offset = environment._utc_offset

        # Lower-bound validity assertions on the prediction itself.
        pred_start_iso = get_iso_time(pred_start, pred_date, utc_offset=utc_offset)
        assert compare_iso_time(pred_start_iso, current_time), \
            colorstr("red", f"Predicted start ({pred_start_iso}) must be after current_time ({current_time})")
        if min_time is not None:
            assert not compare_iso_time(min_time, pred_start_iso), \
                colorstr("red", f"Predicted start ({pred_start_iso}) must be at or after min_time ({min_time})")

        # Time segments
        prediction_schedule_segments = convert_time_to_segment(self._START_HOUR,
                                                               self._END_HOUR,
                                                               self._TIME_UNIT,
                                                               [pred_start, pred_end])
        
        for k, v in fixed_schedules.items():
            if preference_type == 'doctor' and k != pred_doctor_name:
                continue
            
            min_time_slot_n = int(Decimal(str(v['outpatient_duration'])) / Decimal(str(self._TIME_UNIT)))
            fixed_schedule = v['schedule']
            for date, schedule in fixed_schedule.items():
                # date > pred_date case
                if compare_iso_time(date, pred_date):
                    continue
                
                # valid_from > date case (preference == 'date' case)
                if valid_from and compare_iso_time(valid_from, date):
                    continue

                fixed_schedule_segments = sum([convert_time_to_segment(self._START_HOUR, 
                                                                       self._END_HOUR, 
                                                                       self._TIME_UNIT, 
                                                                       fs) for fs in schedule], [])
                all_time_segments = convert_time_to_segment(self._START_HOUR, self._END_HOUR, self._TIME_UNIT)
                free_time = [s for s in range(len(all_time_segments)) if s not in fixed_schedule_segments]
                
                if len(free_time):
                    valid_time_segments = [seg for seg in group_consecutive_segments(free_time) if len(seg) >= min_time_slot_n]
                    for valid_time in valid_time_segments:
                        earlier_than_pred = (
                            (pred_date == date and valid_time[0] < prediction_schedule_segments[0])
                            or compare_iso_time(pred_date, date)
                        )
                        if not earlier_than_pred:
                            continue

                        for seg_idx in valid_time:
                            if pred_date == date and seg_idx >= prediction_schedule_segments[0]:
                                break
                            if valid_time[-1] - seg_idx + 1 < min_time_slot_n:
                                break

                            seg_start, _ = convert_segment_to_time(self._START_HOUR, self._END_HOUR, self._TIME_UNIT, [seg_idx])
                            seg_start_iso = get_iso_time(seg_start, date, utc_offset=utc_offset)
                            if not compare_iso_time(seg_start_iso, current_time):
                                continue
                            if min_time is not None and compare_iso_time(min_time, seg_start_iso):
                                continue

                            return False
        return True
    

    def schedule_check(self,
                      prediction: Union[str, dict], 
                      gt_patient_condition: dict,
                      doctor_information: dict,
                      environment: "HospitalEnvironment") -> tuple[bool, str]:
        """
        Validate a predicted first-visit consultation (format, times, duration, conflicts, preference, earliest slot).

        Args:
            prediction (Union[str, dict]): Prediction with ``schedule`` = ``{doctor: {'date', 'start', 'end'}}``; a str means parsing failed.
            gt_patient_condition (dict): Ground truth with ``department``, ``preference`` and related fields.
            doctor_information (dict): ``{doctor: data}`` with each doctor's ``schedule``, ``department`` and ``capacity_per_hour``.
            environment (HospitalEnvironment): Provides the current time and UTC offset.

        Returns:
            tuple[bool, str]: Whether the prediction passed and its status code.
        """
        ############################ Check the prediciton format #############################
        if not isinstance(prediction, dict):
            return False, STATUS_CODES['format']    # Could not be parsed as a dictionary
        elif len(prediction['schedule']) > 1:
            return False, STATUS_CODES['conflict']['physician']    # Allocated more than one doctor; cannot determine target
    
        ################## Check the predicted schedule type and validities ##################
        try:
            pred_doctor_name = list(prediction['schedule'].keys())[0]
            start = prediction['schedule'][pred_doctor_name]['start']
            end = prediction['schedule'][pred_doctor_name]['end']
            date = prediction['schedule'][pred_doctor_name]['date']
            fixed_schedules = doctor_information[pred_doctor_name]['schedule']
            start_iso_time = get_iso_time(start, date, utc_offset=environment._utc_offset)
            assert isinstance(start, float) and isinstance(end, float) and isinstance(date, str) \
                and start < end and start >= self._START_HOUR and end <= self._END_HOUR \
                and compare_iso_time(start_iso_time, environment.current_time) and date in fixed_schedules
            assert gt_patient_condition['department'] == doctor_information[pred_doctor_name]['department']
            
            # Duration mismatched case
            if not float(Decimal(str(1)) / Decimal(str(doctor_information[pred_doctor_name]['capacity_per_hour']))) == float(Decimal(str(end)) - Decimal(str(start))):
                return False, STATUS_CODES['duration']
            
        except KeyError:
            return False, STATUS_CODES['format']    # Schedule allocation missing or doctor not found
        except AssertionError:
            return False, STATUS_CODES['schedule']    # Invalid schedule times or department

        ####################### Check the duplication of the schedules #######################
        prediction_schedule_segments = convert_time_to_segment(self._START_HOUR,
                                                               self._END_HOUR,
                                                               self._TIME_UNIT,
                                                               [start, end])
        fixed_schedule_segments = sum([convert_time_to_segment(self._START_HOUR, 
                                                               self._END_HOUR, 
                                                               self._TIME_UNIT, 
                                                               fs) for fs in fixed_schedules[date]], [])
        
        if len(set(prediction_schedule_segments) & set(fixed_schedule_segments)):
            return False, STATUS_CODES['conflict']['time']    # Overlaps with an existing schedule
        
        ####################### Check the patient's preferences  #######################
        if gt_patient_condition['preference'] == 'doctor':
            if gt_patient_condition.get('preferred_doctor') != pred_doctor_name:
                return False, STATUS_CODES['preference']['physician']
        
        if gt_patient_condition['preference'] == 'date':
            if compare_iso_time(gt_patient_condition.get('valid_from'), date):
                return False, STATUS_CODES['preference']['date']
        
        is_earliest = self._check_is_earliest(
            prediction, 
            gt_patient_condition,
            doctor_information,
            environment,
        )

        if not is_earliest:
            return False, STATUS_CODES['preference']['asap']

        return True, STATUS_CODES['correct']


    def test_deferral_check(self,
                            gt_patient_condition: dict,
                            test_device_information: dict,
                            rule: Optional[object] = None) -> tuple[bool, str]:
        """
        Grade a follow-up none of whose tests the staff placed (the booking is deferred): right only when the
        rule-based optimum for the patient's preference places none either.

        Args:
            gt_patient_condition (dict): Ground truth with ``test``, ``preference`` and optional ``unavailable``.
            test_device_information (dict): ``HospitalEnvironment.get_test_device_schedule`` output covering the required tests.
            rule (Optional[object], optional): ``SchedulingRule`` (with the policies' blocked dates); without it the
                                               deferral is taken as right. Defaults to None.

        Returns:
            tuple[bool, str]: Whether the deferral was right and its status code.
        """
        if rule is None:
            return True, STATUS_CODES['correct']
        preference = gt_patient_condition.get('preference')
        if preference not in ('throughput_max', 'visit_min', 'stay_min'):
            preference = 'throughput_max'
        optimal = rule.schedule_tests(
            preference, test_device_information, [t['code'] for t in gt_patient_condition['test']], 10,
            unavailable=normalize_unavailable(gt_patient_condition.get('unavailable')),
        )
        if optimal['test_schedule']:
            return False, STATUS_CODES['deferral']
        return True, STATUS_CODES['correct']


    def test_schedule_check(self,
                            prediction: Union[str, dict],
                            gt_patient_condition: dict,
                            test_device_information: dict,
                            environment: "HospitalEnvironment",
                            doctor_information: Optional[dict] = None,
                            rule: Optional[object] = None) -> tuple[bool, str]:
        """
        Validate a predicted follow-up test schedule and its follow-up consultation.

        A partial schedule (predicted tests a subset of the required ones) is valid coverage.

        Args:
            prediction (Union[str, dict]): Prediction with ``test_schedule``, ``test_visit_dates``, ``idle_waiting_time``, ``fu_schedule`` and ``all_results_ready_at``; a str means parsing failed.
            gt_patient_condition (dict): Ground truth with ``test``, ``preference``, ``attending_physician`` and optional ``unavailable`` (dates/half-days every test must avoid).
            test_device_information (dict): ``HospitalEnvironment.get_test_device_schedule`` output covering the required tests.
            environment (HospitalEnvironment): Provides the current time and UTC offset.
            doctor_information (Optional[dict], optional): Doctors' schedules; the consultation check is skipped if None. Defaults to None.
            rule (Optional[object], optional): ``SchedulingRule`` for the optimality and restriction (``blocked``) checks; skipped if None. Defaults to None.

        Returns:
            tuple[bool, str]: Whether the prediction passed and its status code.
        """
        ts_codes = STATUS_CODES['test_schedule']
        test_information = test_device_information['test']

        ############################ Format ############################
        necessary_keys = ['test_schedule', 'test_visit_dates', 'idle_waiting_time', 'fu_schedule', 'all_results_ready_at']
        if not isinstance(prediction, dict):
            return False, ts_codes['format']
        if not all(nk in prediction for nk in necessary_keys):
            return False, ts_codes['format']
        
        test_schedule = prediction['test_schedule']
        if not isinstance(test_schedule, list):
            return False, ts_codes['format']
        for schedule_info in test_schedule:
            if not isinstance(schedule_info, dict):
                return False, ts_codes['format']

        ############################ Coverage ############################
        # Check predicted test coverage
        gt_test_codes = {t['code'] for t in gt_patient_condition['test']}
        try:
            pred_test_codes = {test['code'] for test in prediction['test_schedule']}
            if not pred_test_codes.issubset(gt_test_codes):
                return False, ts_codes['coverage']
        except KeyError:
            return False, ts_codes['format']

        ############################ Test Schedule validity ############################
        prev_priority, prev_end_time = -1, None
        result_ready_iso_by_test, date_by_test = {}, {}
        utc_offset = environment._utc_offset

        # Dates / half-days the patient cannot attend; every placed test must stay clear of them.
        unavailable = normalize_unavailable(gt_patient_condition.get('unavailable'))
        unavailable_dates = set(unavailable['day']) if unavailable else set()
        unavailable_interval = unavailable_blocked_interval(
            unavailable['half_day'], self._START_HOUR, self._END_HOUR
        ) if unavailable else None

        try:
            for schedule_info in test_schedule:
                tc, pr = schedule_info['code'], schedule_info['priority']
                date, start, end = str(schedule_info['date']), float(schedule_info['start']), float(schedule_info['end'])
                start_iso = get_iso_time(start, date, utc_offset=utc_offset)
                end_iso = get_iso_time(end, date, utc_offset=utc_offset)
                device = schedule_info['device']

                # Schedule validity
                if not (start < end and start >= self._START_HOUR and end <= self._END_HOUR):
                    return False, ts_codes['schedule']
                
                # Start must be later than current_time
                if not compare_iso_time(start_iso, environment.current_time):
                    return False, ts_codes['schedule']
                
                # Test start_time must be later than the previous end_time
                if prev_end_time is not None and compare_iso_time(prev_end_time, start_iso):
                    return False, ts_codes['schedule']
                prev_end_time = end_iso
                
                # Duration check
                device_duration = test_information[tc]['duration_hour']
                if Decimal(str(end)) - Decimal(str(start)) != Decimal(str(device_duration)):
                    return False, ts_codes['duration']
                
                # Priority check
                if prev_priority > pr:
                    return False, ts_codes['priority']
                prev_priority = pr

                # Time conflict
                fixed = test_information[tc]['devices'][device]['schedule'][date]
                fixed_intervals = [
                    [s['start'], s['end']] if isinstance(s, dict) else s for s in fixed
                ]
                pred_segments = convert_time_to_segment(
                    self._START_HOUR, self._END_HOUR, self._TIME_UNIT, [start, end]
                )
                fixed_segments = sum(
                    [convert_time_to_segment(self._START_HOUR, self._END_HOUR, self._TIME_UNIT, fs)
                    for fs in fixed_intervals], [],
                )
                if set(pred_segments) & set(fixed_segments):
                    return False, ts_codes['conflict']

                # Patient unavailability: the whole date is blocked, or only the half-day they cannot make
                if date in unavailable_dates:
                    if unavailable_interval is None:
                        return False, ts_codes['unavailable']
                    blocked_segments = convert_time_to_segment(
                        self._START_HOUR, self._END_HOUR, self._TIME_UNIT, unavailable_interval
                    )
                    if set(pred_segments) & set(blocked_segments):
                        return False, ts_codes['unavailable']

                # Restriction policy (e.g. urgent capacity protection): the patient may not take a blocked (test, date)
                if rule is not None and (tc, date) in rule.blocked:
                    return False, ts_codes['protection']

                # Update conditions
                result_ready_iso_by_test[tc] = schedule_info['result_ready_at']
                date_by_test[tc] = date
        except:
            return False, ts_codes['format']

        ############################ Dependency / avoid_same_day ############################
        for schedule_info in test_schedule:
            tc = schedule_info['code']
            start_iso = get_iso_time(schedule_info['start'], schedule_info['date'], utc_offset=utc_offset)

            # Test dependency condition
            for dep in test_information[tc]['depends_on']:
                if dep in result_ready_iso_by_test and compare_iso_time(result_ready_iso_by_test[dep], start_iso):
                    return False, ts_codes['dependency']
            
            # Avoid same day condition
            for other in test_information[tc]['avoid_same_day']:
                if other in date_by_test and date_by_test[other] == date_by_test[tc]:
                    return False, ts_codes['avoid_same_day']

        ############################ Schedule optimality ############################
        # Compute the rule-based optimum only after the predicted schedule has passed all validity checks.
        preference, optimal = gt_patient_condition.get('preference'), None
        if preference == 'indifferent':
            preference = 'throughput_max'

        if rule is not None and preference in ('throughput_max', 'visit_min', 'stay_min'):
            optimal = rule.schedule_tests(
                preference, test_device_information, list(gt_test_codes), 10, unavailable=unavailable
            )

        if optimal is not None:
            # Simple post-processing
            for _test in optimal['test_schedule'].values():
                _test['start'] = iso_to_hour(_test['start'])
                _test['end'] = iso_to_hour(_test['end'])
                
            if preference == 'visit_min':
                pred_distinct_dates = prediction['test_visit_dates']
                opt_distinct_dates  = optimal['test_visit_dates']
                if len(pred_distinct_dates) > len(opt_distinct_dates):
                    return False, ts_codes['preference']['visit_min']
            elif preference == 'stay_min':
                if len(optimal['test_schedule']) >= len(prediction['test_schedule']) \
                        and optimal['idle_waiting_time'] < prediction['idle_waiting_time']:
                    return False, ts_codes['preference']['stay_min']
                
            try:
                if preference == 'throughput_max' and optimal['all_results_ready_at'] is not None \
                        and compare_iso_time(prediction['all_results_ready_at'], optimal['all_results_ready_at']):
                    return False, ts_codes['preference']['throughput_max']

                if len(optimal['test_schedule']) > len(prediction['test_schedule']):
                    return False, ts_codes['coverage']
            
            except:
                return False, ts_codes['format']

        ############################ Follow-up consultation optimality ############################        
        if rule is not None and doctor_information is not None:
            attending_physician = gt_patient_condition['attending_physician']
            pred_fu = prediction['fu_schedule']
            if pred_fu:
                # Check attending phyisician
                pred_doctor = next(iter(pred_fu))
                if pred_doctor != attending_physician:
                    return False, STATUS_CODES['preference']['physician']

                # Check whether the schedule is the earliest or not
                is_earliest = self._check_is_earliest(
                    {'schedule': pred_fu},
                    {**gt_patient_condition, 'preference': 'doctor', 'valid_from': None},
                    doctor_information,
                    environment,
                    min_time=prediction.get('all_results_ready_at'),
                )

                if not is_earliest:
                    return False, ts_codes['fu_schedule']

        return True, STATUS_CODES['correct']
