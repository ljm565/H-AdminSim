import os
import re
import random
from pathlib import Path
from typing import Optional

from h_adminsim.registry.variables import HALF_DAY_ALIASES
from h_adminsim.tools.capacity import HospitalCapacity
from h_adminsim.tools.custom_data import load_symptom_map, symptom_problem
from h_adminsim.utils import colorstr, log
from h_adminsim.utils.random_utils import generate_random_symptom
from h_adminsim.utils.validation_utils import is_integer, is_iso_date
from h_adminsim.utils.filesys_utils import AGENT_DATA_SUFFIX, json_load, json_save_fast

FIRST_VISIT_PREFERENCES = ('asap', 'doctor', 'date')
FOLLOW_UP_PREFERENCES = ('throughput_max', 'visit_min', 'stay_min', 'indifferent')
PATIENT_FIELDS = ('gender', 'telecom', 'birthDate', 'identifier', 'address', 'occupation', 'distance')
PATIENT_FIELD_TYPES = {'gender': str, 'telecom': list, 'birthDate': str, 'identifier': list, 'address': list,
                       'occupation': str, 'distance': str}
SYMPTOM_LEVELS = ('simple', 'with_history')
UNAVAILABLE_TYPES = (None, 'day', 'half_day')
COHORT_NAME_PATTERN = re.compile(r'^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$')


def _unavailable_problem(unavailable) -> Optional[str]:
    """
    What is wrong with a follow-up patient's unavailable dates: ``{'type': None | 'day' | 'half_day', 'day': [YYYY-MM-DD,
    ...], 'half_day': None | 'am' | 'pm', 'explanation': str}``.

    Args:
        unavailable: The value (not None).

    Returns:
        Optional[str]: The problem, or None if there is none.
    """
    if not isinstance(unavailable, dict):
        return 'must be a mapping {type, day, half_day, explanation} or null'
    if unavailable.get('type') not in UNAVAILABLE_TYPES:
        return f"`type` must be one of {list(UNAVAILABLE_TYPES)}"
    if not isinstance(unavailable.get('day', []), list) or not all(is_iso_date(d) for d in unavailable.get('day', [])):
        return '`day` must list ISO dates (YYYY-MM-DD)'
    if unavailable.get('type') == 'half_day' and str(unavailable.get('half_day')).strip().lower() not in HALF_DAY_ALIASES:
        return "`half_day` must be 'am' or 'pm' for a half-day type"
    if not isinstance(unavailable.get('explanation', ''), str):
        return '`explanation` must be a string'
    return None



class AgentDataBuilder:
    """
    Agent simulation data from a hospital and its patient cohort: one ``(gt, agent input)`` pair per visit, the
    hospital's ``metadata`` / ``department`` / ``doctor`` / ``test`` alongside.

    A cohort (``data/<hospital>/cohort/<name>.json``) is ``{'seed': int (optional), 'patient': {name: patient}}``;
    a patient holds ``gender``, ``telecom``,
    ``birthDate``, ``identifier``, ``address``, ``occupation``, ``distance`` and

    - ``first_visit``: ``department``, ``attending_physician`` (a doctor of that department), ``preference`` (ranked
      ``asap`` / ``doctor`` / ``date``), ``symptom_level``, with a ``date`` preference either ``valid_from_offset_days``
      (the patient asks for a date that many days after their call) or ``valid_from`` (an ISO date), and optionally
      ``symptom`` (a disease listing the department: ``{disease, department, urgency, symptom}``; drawn from the
      symptom file when left out);
    - optionally ``follow_up_visit``: ``required_tests`` (test codes of the hospital, in order, each after the tests
      it depends on), ``preference`` (ranked ``throughput_max`` / ``visit_min`` / ``stay_min`` / ``indifferent``) and
      ``unavailable`` (or null).
    """

    @staticmethod
    def validate(hospital: dict, cohort: dict, symptom_file_path: Optional[str] = None) -> tuple[list[str], list[str]]:
        """
        Check a cohort against its hospital.

        Args:
            hospital (dict): Hospital data.
            cohort (dict): Patient cohort.
            symptom_file_path (Optional[str], optional): Symptom file the diseases of patients without a ``symptom``
                                                         are drawn from; the packaged ``symptom.json`` if None. Defaults to None.

        Returns:
            tuple[list[str], list[str]]: Errors (the cohort cannot be simulated: an unknown doctor or test, a test
                                         before one it depends on, a missing field, a malformed disease or none to
                                         draw) and warnings (follow-ups whose tests and result consultation do not
                                         fit even an empty calendar, a cohort made for another hospital).
        """
        errors, warnings, infeasible, symptom_map = [], [], [], None
        patients = cohort.get('patient') if isinstance(cohort, dict) else None
        if not isinstance(patients, dict) or not patients:
            return ['the cohort has no `patient` mapping'], []
        if cohort.get('hospital') not in (None, hospital['metadata']['hospital_name']):
            warnings.append(f"the cohort was made for {cohort['hospital']!r}, not {hospital['metadata']['hospital_name']!r}")

        capacity = HospitalCapacity(hospital)
        for name, patient in patients.items():
            if not isinstance(patient, dict):
                errors.append(f'{name}: a patient must be a mapping')
                continue
            missing = [k for k in (*PATIENT_FIELDS, 'first_visit') if k not in patient]
            if missing:
                errors.append(f'{name}: missing {missing}')
                continue
            wrong = [k for k, kind in PATIENT_FIELD_TYPES.items() if not isinstance(patient[k], kind)]
            if wrong:
                errors.append(f'{name}: {wrong} must be {[PATIENT_FIELD_TYPES[k].__name__ for k in wrong]}')
            if not is_iso_date(patient['birthDate']):
                errors.append(f"{name}: `birthDate` must be an ISO date (YYYY-MM-DD), got {patient['birthDate']!r}")
            fv = patient['first_visit']
            if not isinstance(fv, dict):
                errors.append(f'{name}: `first_visit` must be a mapping')
                continue

            department, doctor, preference = fv.get('department'), fv.get('attending_physician'), fv.get('preference')
            known_department = isinstance(department, str) and department in hospital['department']
            known_doctor = known_department and isinstance(doctor, str) and doctor in hospital['department'][department]['doctor']
            if not known_department:
                errors.append(f'{name}: unknown department {department!r}')
            elif not known_doctor:
                errors.append(f'{name}: {doctor!r} is not a doctor of {department}')
            if not isinstance(preference, list) or not preference or any(p not in FIRST_VISIT_PREFERENCES for p in preference):
                errors.append(f'{name}: first-visit preference {preference!r} must rank {FIRST_VISIT_PREFERENCES}')
            elif 'date' in preference:
                offset, valid_from = fv.get('valid_from_offset_days'), fv.get('valid_from')
                if offset is None and not valid_from:
                    errors.append(f'{name}: a date preference needs `valid_from_offset_days` or `valid_from`')
                elif offset is not None and (not is_integer(offset) or offset < 0):
                    errors.append(f'{name}: `valid_from_offset_days` must be a non-negative integer, got {offset!r}')
                elif offset is None and not is_iso_date(valid_from):
                    errors.append(f'{name}: `valid_from` must be an ISO date (YYYY-MM-DD), got {valid_from!r}')
            if fv.get('symptom_level') not in SYMPTOM_LEVELS:
                errors.append(f"{name}: first-visit `symptom_level` must be one of {list(SYMPTOM_LEVELS)}, got {fv.get('symptom_level')!r}")
            if fv.get('symptom') is not None:
                problem = symptom_problem(fv['symptom'], department)
                if problem:
                    errors.append(f'{name}: first-visit `symptom` {problem}')
            elif known_department:
                symptom_map = load_symptom_map(symptom_file_path) if symptom_map is None else symptom_map
                if department not in symptom_map:
                    errors.append(f'{name}: no `symptom` given, and the symptom file has no disease of {department!r} to draw')

            fu = patient.get('follow_up_visit')
            if fu is None:
                continue
            if not isinstance(fu, dict):
                errors.append(f'{name}: `follow_up_visit` must be a mapping (or left out)')
                continue
            tests = fu.get('required_tests')
            codes = [t if isinstance(t, str) else t.get('code') if isinstance(t, dict) else None
                     for t in (tests if isinstance(tests, list) else [])]
            unknown = [c for c in codes if not isinstance(c, str) or c not in capacity.tests]
            if not codes or unknown:
                errors.append(f'{name}: follow-up tests {tests!r} must list test codes of the hospital (unknown: {unknown})')
                continue
            for i, code in enumerate(codes):
                late = [dep for dep in capacity.tests[code]['depends_on'] if dep not in codes[:i]]
                if late:
                    errors.append(f'{name}: {code} comes before the tests it depends on ({late})')
            if not isinstance(fu.get('preference'), list) or not fu['preference'] or \
                    any(p not in FOLLOW_UP_PREFERENCES for p in fu['preference']):
                errors.append(f"{name}: follow-up preference {fu.get('preference')!r} must rank {FOLLOW_UP_PREFERENCES}")
            if 'unavailable' not in fu:
                errors.append(f'{name}: follow-up has no `unavailable` (null for none)')
            elif fu['unavailable'] is not None:
                problem = _unavailable_problem(fu['unavailable'])
                if problem:
                    errors.append(f'{name}: follow-up `unavailable` {problem}')
            if known_doctor and not capacity.follow_up_feasible(codes, doctor):
                infeasible.append(name)

        if infeasible:
            warnings.append(f'{len(infeasible)} follow-up(s) do not fit an empty calendar, so they cannot be fully booked: '
                            f'{infeasible[:5]}{" ..." if len(infeasible) > 5 else ""}')
        return errors, warnings


    @staticmethod
    def build(hospital: dict,
              cohort: dict,
              save_path: Optional[str] = None,
              symptom_file_path: Optional[str] = None) -> dict:
        """
        Build the agent simulation data of a hospital and its cohort, after checking the cohort (see `validate`).
        A first-visit patient without a ``symptom`` gets a disease of their department drawn from their name and the
        cohort's seed, so building twice gives the same data; a follow-up shares the first visit's disease.

        Args:
            hospital (dict): Hospital data.
            cohort (dict): Patient cohort (see the class docstring).
            save_path (Optional[str], optional): Where to save the result as JSON; not saved if None. Defaults to None.
            symptom_file_path (Optional[str], optional): Per-department symptom JSON; the packaged ``symptom.json`` if None. Defaults to None.

        Returns:
            dict: ``metadata``, ``department``, ``doctor``, ``test`` and ``agent_data`` (list of ``(gt, agent input)`` pairs).

        Raises:
            ValueError: If the cohort does not fit the hospital.
        """
        errors, warnings = AgentDataBuilder.validate(hospital, cohort, symptom_file_path)
        if errors:
            raise ValueError(colorstr("red", f"The cohort of {hospital['metadata']['hospital_name']} does not fit the "
                                             f"hospital ({len(errors)} problem(s)): {errors[:10]}"))
        for warning in warnings:
            log(f"{hospital['metadata']['hospital_name']}: {warning}", level='warning')

        tests = {t['code']: {**t, 'department': dept} for dept, ts in (hospital.get('test') or {}).items() for t in ts}
        agent_data = {
            'metadata': hospital['metadata'],
            'department': hospital['department'],
            'doctor': hospital['doctor'],
            'test': hospital.get('test'),
            'agent_data': [],
        }
        for name, patient in cohort['patient'].items():
            fv = patient['first_visit']
            disease = fv.get('symptom') or AgentDataBuilder._draw_symptom(name, fv, cohort.get('seed', 0), symptom_file_path)
            demographics = {k: patient[k] for k in ('gender', 'telecom', 'birthDate', 'identifier', 'address')}
            dated = 'date' in fv['preference']
            valid_from = (fv.get('valid_from') or 'N/A') if dated else 'N/A'
            offset = fv.get('valid_from_offset_days') if dated and not fv.get('valid_from') else None
            visits = [('first_visit', fv['department'], fv['preference'], None, fv['symptom_level'], None, valid_from, offset)]

            fu = patient.get('follow_up_visit')
            if fu is not None:
                required_tests = [
                    {k: tests[code][k] for k in ('name', 'priority', 'code', 'department', 'result_hours', 'depends_on', 'avoid_same_day')}
                    for code in (t if isinstance(t, str) else t['code'] for t in fu['required_tests'])
                ]
                visits.append(('follow_up_visit', fv['department'], fu['preference'], fu['unavailable'], None, required_tests, 'N/A', None))

            for visit_type, department, preference, unavailable, symptom_level, required_tests, valid_from, offset in visits:
                gt_department = disease['department'] if visit_type == 'first_visit' and isinstance(disease, dict) else [department]
                gt = {
                    'visit_type': visit_type,
                    'patient': name,
                    **demographics,
                    'department': gt_department,
                    'attending_physician': fv['attending_physician'],
                    'valid_from': valid_from,
                    'valid_from_offset_days': offset,
                    'preference': preference,
                    'unavailable': unavailable,
                    'symptom_level': symptom_level,
                    'required_tests': required_tests,
                    'occupation': patient['occupation'],
                    'distance': patient['distance'],
                }
                agent = {
                    'visit_type': visit_type,
                    'patient': name,
                    **demographics,
                    'occupation': patient['occupation'],
                    'distance': patient['distance'],
                    'constraint': {
                        'preference': preference,
                        'unavailable': unavailable,
                        'attending_physician': fv['attending_physician'],
                        'valid_from': valid_from,
                        'valid_from_offset_days': offset,
                        'symptom_level': symptom_level,
                        'symptom': disease,
                        'required_tests': required_tests,
                    }
                }
                agent_data['agent_data'].append((gt, agent))

        if save_path:
            json_save_fast(save_path, agent_data)
        return agent_data


    @staticmethod
    def _draw_symptom(name: str, first_visit: dict, seed: int, symptom_file_path: Optional[str] = None) -> dict:
        """
        Draw a disease of a first-visit patient's department, seeded by the cohort's seed and the patient's name
        (the global random state is left as it was).

        Args:
            name (str): Patient name.
            first_visit (dict): The patient's first visit (``department``, ``preference``).
            seed (int): The cohort's seed.
            symptom_file_path (Optional[str], optional): Per-department symptom JSON; the packaged ``symptom.json`` if None. Defaults to None.

        Returns:
            dict: The disease (see `generate_random_symptom`).
        """
        state = random.getstate()
        random.seed(f'{seed}:{name}')
        try:
            return generate_random_symptom(department=first_visit['department'], symptom_file_path=symptom_file_path,
                                           ensure_unique_department='doctor' in first_visit['preference'])
        finally:
            random.setstate(state)


    @staticmethod
    def agent_data_path(hospital_path: str, cohort_path: str) -> str:
        """
        Where the agent data of a hospital and one of its cohorts goes: the ``agent_data`` folder next to the hospital
        file, ``data/<hospital>/agent_data/<hospital>_<cohort>_agent.json``.

        Args:
            hospital_path (str): Hospital file (``data/<hospital>/<hospital>.json``).
            cohort_path (str): Cohort file.

        Returns:
            str: The agent data file.
        """
        folder = os.path.join(os.path.dirname(os.path.abspath(hospital_path)), 'agent_data')
        return os.path.join(folder, f'{Path(hospital_path).stem}_{Path(cohort_path).stem}{AGENT_DATA_SUFFIX}')


    @staticmethod
    def build_file(hospital_path: str, cohort_path: str, symptom_file_path: Optional[str] = None) -> str:
        """
        Build and save the agent simulation data of a hospital and one of its cohorts (see `agent_data_path`).

        Args:
            hospital_path (str): Hospital file (``data/<hospital>/<hospital>.json``).
            cohort_path (str): Cohort file.
            symptom_file_path (Optional[str], optional): Per-department symptom JSON; the packaged ``symptom.json`` if None. Defaults to None.

        Returns:
            str: The saved agent data file.
        """
        path = AgentDataBuilder.agent_data_path(hospital_path, cohort_path)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        AgentDataBuilder.build(json_load(hospital_path), json_load(cohort_path), path, symptom_file_path)
        return path


    @staticmethod
    def add_cohort(hospital_path: str, cohort: dict, name: str, symptom_file_path: Optional[str] = None) -> tuple[str, str]:
        """
        Add a patient cohort (one written by hand, say) to a hospital of a dataset: check it against the hospital (see
        `validate`), then save it as ``data/<hospital>/cohort/<name>.json`` with its agent data (see `agent_data_path`).

        Args:
            hospital_path (str): Hospital file (``data/<hospital>/<hospital>.json``).
            cohort (dict): The cohort (see the class docstring).
            name (str): Cohort name: letters, digits, dots, dashes and underscores (up to 64, without ``_agent``).
            symptom_file_path (Optional[str], optional): Symptom file the diseases of patients without a ``symptom``
                                                         are drawn from; the packaged ``symptom.json`` if None. Defaults to None.

        Returns:
            tuple[str, str]: The saved cohort and agent data files.

        Raises:
            ValueError: If the name is not allowed.
            FileExistsError: If the hospital already has a cohort of that name.
        """
        if not COHORT_NAME_PATTERN.fullmatch(name) or '_agent' in name:
            raise ValueError(colorstr("red", f"Invalid cohort name {name!r}: use up to 64 letters, digits, dots, dashes "
                                             f"and underscores, starting with a letter or digit, without `_agent`."))
        cohort_path = os.path.join(os.path.dirname(os.path.abspath(hospital_path)), 'cohort', f'{name}.json')
        if os.path.exists(cohort_path):
            raise FileExistsError(f'{cohort_path} already exists; choose another cohort name.')

        agent_data = AgentDataBuilder.build(json_load(hospital_path), cohort, None, symptom_file_path)    # checks the cohort first
        agent_path = AgentDataBuilder.agent_data_path(hospital_path, cohort_path)
        os.makedirs(os.path.dirname(cohort_path), exist_ok=True)
        os.makedirs(os.path.dirname(agent_path), exist_ok=True)
        json_save_fast(cohort_path, cohort)
        json_save_fast(agent_path, agent_data)
        return cohort_path, agent_path
