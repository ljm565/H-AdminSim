import os
import random
from pathlib import Path
from typing import Optional

from h_adminsim.tools.capacity import HospitalCapacity
from h_adminsim.utils import colorstr, log
from h_adminsim.utils.random_utils import generate_random_symptom
from h_adminsim.utils.filesys_utils import json_load, json_save_fast

FIRST_VISIT_PREFERENCES = ('asap', 'doctor', 'date')
FOLLOW_UP_PREFERENCES = ('throughput_max', 'visit_min', 'stay_min', 'indifferent')
PATIENT_FIELDS = ('gender', 'telecom', 'birthDate', 'identifier', 'address', 'occupation', 'distance')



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
      ``symptom`` (a disease of the department; drawn when left out);
    - optionally ``follow_up_visit``: ``required_tests`` (test codes of the hospital, in order, each after the tests
      it depends on), ``preference`` (ranked ``throughput_max`` / ``visit_min`` / ``stay_min`` / ``indifferent``) and
      ``unavailable`` (or null).
    """

    @staticmethod
    def validate(hospital: dict, cohort: dict) -> tuple[list[str], list[str]]:
        """
        Check a cohort against its hospital.

        Args:
            hospital (dict): Hospital data.
            cohort (dict): Patient cohort.

        Returns:
            tuple[list[str], list[str]]: Errors (the cohort cannot be simulated: an unknown doctor or test, a test
                                         before one it depends on, a missing field) and warnings (follow-ups whose
                                         tests and result consultation do not fit even an empty calendar).
        """
        errors, infeasible = [], []
        patients = cohort.get('patient')
        if not isinstance(patients, dict) or not patients:
            return ['the cohort has no `patient` mapping'], []

        capacity = HospitalCapacity(hospital)
        for name, patient in patients.items():
            missing = [k for k in (*PATIENT_FIELDS, 'first_visit') if k not in patient]
            if missing:
                errors.append(f'{name}: missing {missing}')
                continue

            fv = patient['first_visit']
            department, doctor, preference = fv.get('department'), fv.get('attending_physician'), fv.get('preference')
            if department not in hospital['department']:
                errors.append(f'{name}: unknown department {department!r}')
            elif doctor not in hospital['department'][department]['doctor']:
                errors.append(f'{name}: {doctor!r} is not a doctor of {department}')
            if not preference or any(p not in FIRST_VISIT_PREFERENCES for p in preference):
                errors.append(f'{name}: first-visit preference {preference!r} must rank {FIRST_VISIT_PREFERENCES}')
            elif 'date' in preference and fv.get('valid_from_offset_days') is None and not fv.get('valid_from'):
                errors.append(f'{name}: a date preference needs `valid_from_offset_days` or `valid_from`')
            if 'symptom_level' not in fv:
                errors.append(f'{name}: first visit has no `symptom_level`')

            fu = patient.get('follow_up_visit')
            if fu is None:
                continue
            codes = [t if isinstance(t, str) else t.get('code') for t in fu.get('required_tests') or []]
            unknown = [c for c in codes if c not in capacity.tests]
            if not codes or unknown:
                errors.append(f'{name}: follow-up tests {codes!r} are empty or unknown to the hospital ({unknown})')
                continue
            for i, code in enumerate(codes):
                late = [dep for dep in capacity.tests[code]['depends_on'] if dep not in codes[:i]]
                if late:
                    errors.append(f'{name}: {code} comes before the tests it depends on ({late})')
            if not fu.get('preference') or any(p not in FOLLOW_UP_PREFERENCES for p in fu['preference']):
                errors.append(f"{name}: follow-up preference {fu.get('preference')!r} must rank {FOLLOW_UP_PREFERENCES}")
            if 'unavailable' not in fu:
                errors.append(f'{name}: follow-up has no `unavailable` (null for none)')
            if department in hospital['department'] and doctor in hospital['doctor'] and \
                    not capacity.follow_up_feasible(codes, doctor):
                infeasible.append(name)

        warnings = [f'{len(infeasible)} follow-up(s) do not fit an empty calendar, so they cannot be fully booked: '
                    f'{infeasible[:5]}{" ..." if len(infeasible) > 5 else ""}'] if infeasible else []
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
        errors, warnings = AgentDataBuilder.validate(hospital, cohort)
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
    def build_file(hospital_path: str, cohort_path: str, symptom_file_path: Optional[str] = None) -> str:
        """
        Build and save the agent simulation data of a hospital and one of its cohorts, in the ``agent_data`` folder
        next to the hospital file: ``data/<hospital>/agent_data/<hospital>_<cohort>_agent.json``.

        Args:
            hospital_path (str): Hospital file (``data/<hospital>/<hospital>.json``).
            cohort_path (str): Cohort file.
            symptom_file_path (Optional[str], optional): Per-department symptom JSON; the packaged ``symptom.json`` if None. Defaults to None.

        Returns:
            str: The saved agent data file.
        """
        folder = os.path.join(os.path.dirname(os.path.abspath(hospital_path)), 'agent_data')
        os.makedirs(folder, exist_ok=True)
        path = os.path.join(folder, f'{Path(hospital_path).stem}_{Path(cohort_path).stem}_agent.json')
        AgentDataBuilder.build(json_load(hospital_path), json_load(cohort_path), path, symptom_file_path)
        return path
