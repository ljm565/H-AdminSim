import os
import random
import numpy as np
from tqdm import tqdm
from pathlib import Path
from typing import Optional, TYPE_CHECKING

from h_adminsim.tools.capacity import HospitalCapacity
from h_adminsim.tools.synthdat.data_synthesizer import DataSynthesizer
from h_adminsim.utils import log
from h_adminsim.utils.common_utils import generate_date_range
from h_adminsim.utils.filesys_utils import json_load, json_save_fast
from h_adminsim.utils.random_utils import (
    generate_random_date,
    generate_random_code,
    generate_random_symptom,
    generate_random_address,
    generate_random_telecom,
    generate_random_id_number,
    generate_random_occupation,
    generate_random_code_with_prob,
    generate_random_test_preference,
    generate_random_occupation_unavailable,
)

if TYPE_CHECKING:
    from sconf import Config



def largest_remainder(n: int, weights: dict) -> dict:
    """
    Split a count in proportion to weights: each key gets the floor of its share, and the rest go one by one to the
    largest remainders. Equal shares for all-zero weights.

    Args:
        n (int): The count to split.
        weights (dict): ``{key: weight}``.

    Returns:
        dict: ``{key: count}``, summing to `n`.
    """
    total = sum(weights.values())
    if total <= 0:
        weights, total = {k: 1 for k in weights}, len(weights)
    shares = {k: n * w / total for k, w in weights.items()}
    counts = {k: int(share) for k, share in shares.items()}
    for k in sorted(shares, key=lambda k: shares[k] - counts[k], reverse=True)[:n - sum(counts.values())]:
        counts[k] += 1
    return counts



class CohortSynthesizer:
    def __init__(self, config: 'Config', with_follow_up: bool = False):
        """
        Set up patient cohort synthesis for hospitals synthesized beforehand (see `HospitalSynthesizer`).

        Args:
            config (Config): Data synthesis config (``cohort_seed``, ``hospital_data.n_patients`` and the
                             ``first_visit`` / ``follow_up_visit`` patient settings).
            with_follow_up (bool, optional): If True, a `follow_up_visit.ratio` share of the patients also get a
                                             follow-up visit. Defaults to False.
        """
        self.config = config
        self.with_follow_up = with_follow_up


    @property
    def name(self) -> str:
        """
        The cohorts' file name, from the patient count and seed: ``cohort_n<n_patients>_s<cohort_seed>``.

        Returns:
            str: The name (without ``.json``).
        """
        return f'cohort_n{self.config.hospital_data.n_patients}_s{self.config.cohort_seed}'


    def synthesize(self, hospital_paths: list[Path], symptom_file_path: Optional[str] = None) -> list[Path]:
        """
        Draw and save a cohort for each hospital, in the ``cohort`` folder next to the hospital file
        (``data/<hospital>/cohort/<name>.json``, see `name`). Each hospital's cohort is seeded by ``cohort_seed`` and
        its position, so the same settings draw the same cohorts.

        Args:
            hospital_paths (list[Path]): Hospital files.
            symptom_file_path (Optional[str], optional): Per-department symptom JSON; the packaged ``symptom.json`` if None. Defaults to None.

        Returns:
            list[Path]: The saved cohort files, in the order of `hospital_paths`.

        Raises:
            FileExistsError: If a hospital already has a cohort of that name (change `n_patients` or `cohort_seed`).
        """
        targets = [Path(hospital_path).parent / 'cohort' / f'{self.name}.json' for hospital_path in hospital_paths]
        taken = [str(t) for t in targets if t.exists()]
        if taken:
            raise FileExistsError(f'Cohort {self.name} already exists ({taken[0]}); change `n_patients` or `cohort_seed`, or delete it.')

        paths = []
        for i, (hospital_path, path) in tqdm(enumerate(zip(hospital_paths, targets)), desc='Synthesizing patient cohorts..', total=len(targets)):
            seed = self.config.cohort_seed + i
            random.seed(seed)
            np.random.seed(seed)
            cohort = self.cohort(json_load(hospital_path), seed, symptom_file_path)
            os.makedirs(path.parent, exist_ok=True)
            json_save_fast(path, cohort)
            paths.append(path)
        log(f"Total {len(paths)} cohorts `{self.name}` synthesized.", color=True)
        return paths


    def cohort(self, hospital: dict, seed: int, symptom_file_path: Optional[str] = None) -> dict:
        """
        Draw one hospital's patients: `n_patients` first-visit patients, split over the departments in proportion
        to their capacity and over each department's doctors at random in proportion to theirs, and, with
        follow-ups, a share of them with a structurally feasible test combination.

        Args:
            hospital (dict): Hospital data.
            seed (int): The cohort's seed (recorded in the cohort).
            symptom_file_path (Optional[str], optional): Per-department symptom JSON; the packaged ``symptom.json`` if None. Defaults to None.

        Returns:
            dict: ``{'hospital', 'seed', 'patient': {name: patient}}`` (see `AgentDataBuilder.build` for a patient's fields).
        """
        capacity = HospitalCapacity(hospital)
        metadata = hospital['metadata']
        fv_config = self.config.hospital_data.first_visit
        n = self.config.hospital_data.n_patients

        # First visits: departments by quota, then doctors at random, both in proportion to capacity
        doctor_weight = {doctor: capacity.doctor_capacity(doctor, [d for d in capacity.doctor_dates(doctor) if d >= metadata['start_date']])
                         for doctor in hospital['doctor']}
        department_weight = {dept: sum(doctor_weight[d] for d in info['doctor']) for dept, info in hospital['department'].items()}
        doctors = []
        for dept, quota in largest_remainder(n, department_weight).items():
            members = hospital['department'][dept]['doctor']
            weights = [doctor_weight[d] for d in members]
            doctors += random.choices(members, weights=weights if sum(weights) > 0 else None, k=quota)
        random.shuffle(doctors)

        patients = {}
        for name, doctor in zip(DataSynthesizer.name_list_generator(n), doctors):
            department = hospital['doctor'][doctor]['department']
            preference = DataSynthesizer.second_preference_generator(
                generate_random_code_with_prob(fv_config.preference.type, fv_config.preference.probs),
                fv_config.preference.type,
            )
            birth_date = generate_random_date()
            patients[name] = {
                'gender': generate_random_code('gender'),
                'telecom': [{'system': 'phone', 'value': generate_random_telecom(), 'use': generate_random_code('use')}],
                'birthDate': birth_date,
                'identifier': [{'value': generate_random_id_number(birth_date=birth_date), 'use': 'official'}],
                'address': [{'type': 'postal', 'text': generate_random_address(), 'use': 'home'}],
                'occupation': generate_random_occupation(),
                'distance': generate_random_code('distance'),
                'first_visit': {
                    'department': department,
                    'attending_physician': doctor,
                    'preference': preference,
                    'symptom_level': generate_random_code_with_prob(fv_config.symptom.type, fv_config.symptom.probs),
                    'valid_from_offset_days': random.randint(fv_config.valid_from_offset_days.min, fv_config.valid_from_offset_days.max)
                                              if 'date' in preference else None,
                    'symptom': generate_random_symptom(department=department, symptom_file_path=symptom_file_path,
                                                       ensure_unique_department='doctor' in preference),
                },
            }

        if self.with_follow_up:
            self._add_follow_ups(patients, capacity, metadata)

        return {'hospital': metadata['hospital_name'], 'seed': seed, 'patient': patients}


    def _add_follow_ups(self, patients: dict, capacity: HospitalCapacity, metadata: dict) -> None:
        """
        Give a `follow_up_visit.ratio` share of the patients a follow-up visit (in place): a test combination that
        fits an empty calendar, its preference and the patient's unavailable dates. A patient no combination is
        found for is replaced by another one.

        Args:
            patients (dict): The first-visit patients.
            capacity (HospitalCapacity): The hospital's free slots.
            metadata (dict): Hospital metadata.
        """
        fu_config = self.config.hospital_data.follow_up_visit
        target = round(len(patients) * fu_config.ratio)
        dates = generate_date_range(metadata['start_date'], metadata['days'])
        candidates = list(patients)
        random.shuffle(candidates)

        added = 0
        for name in candidates:
            if added >= target:
                break
            patient = patients[name]
            codes = self._test_combination(capacity, patient['first_visit']['department'], patient['first_visit']['attending_physician'])
            if not codes:
                continue
            patient['follow_up_visit'] = {
                'required_tests': codes,
                'preference': DataSynthesizer.second_preference_generator(
                    generate_random_test_preference(patient['distance'], patient['occupation'], fu_config.preference.type),
                    fu_config.preference.type,
                ),
                'unavailable': generate_random_occupation_unavailable(patient['occupation'], dates),
            }
            added += 1

        if added < target:
            log(f"{metadata['hospital_name']}: {added} follow-up patients drawn, {target} asked for "
                f"({len(patients) - added} patients had no feasible test combination)", level='warning')


    def _test_combination(self, capacity: HospitalCapacity, department: str, doctor: str) -> list[str]:
        """
        Draw a structurally feasible test combination: the first test from the patient's department and with no
        dependency, each later one from another department with `cross_department_test_prob`, never lowering the
        priority and only once the tests it depends on are in, picked among the lowest priority that still fits
        at random in proportion to test capacity; every test and the result consultation must fit an empty calendar
        one after another (see `HospitalCapacity.follow_up_feasible`). Retried up to `test_per_patient.trial` times
        for a combination of at least `test_per_patient.min` tests, else the largest one found.

        Args:
            capacity (HospitalCapacity): The hospital's free slots.
            department (str): The attending physician's department.
            doctor (str): The attending physician.

        Returns:
            list[str]: Test codes in order (empty if none fits).
        """
        fu_config = self.config.hospital_data.follow_up_visit
        min_n = max(1, fu_config.test_per_patient.min)
        max_n = max(min_n, min(fu_config.test_per_department.max, fu_config.test_per_patient.max))
        weight = {code: capacity.test_capacity(code) for code in capacity.tests}

        best, failures = [], 0
        while failures < fu_config.test_per_patient.trial:
            chain = HospitalCapacity.new_chain(capacity.window_start())
            combination, n_tests = [], random.randint(min_n, max_n)
            for step in range(n_tests):
                allow_cross = step > 0 and random.random() < fu_config.cross_department_test_prob
                last_priority = capacity.tests[combination[-1]]['priority'] if combination else None
                candidates = [
                    code for code, test in capacity.tests.items()
                    if code not in combination and weight[code] > 0
                    and (allow_cross or test['department'] == department)
                    and (last_priority is None or test['priority'] >= last_priority)
                    and set(test['depends_on']) <= set(combination)
                ]
                placed = None
                for priority in sorted({capacity.tests[code]['priority'] for code in candidates}):
                    group = [code for code in candidates if capacity.tests[code]['priority'] == priority]
                    while group and placed is None:
                        code = random.choices(group, weights=[weight[c] for c in group])[0]
                        slot = capacity.place_test(code, chain)
                        if slot is None:
                            group.remove(code)
                        else:
                            placed = (code, slot)
                    if placed is not None:
                        break
                if placed is None:
                    break
                capacity.add_test(*placed, chain)
                combination.append(placed[0])

            # The result consultation must fit once every result is out
            if combination and capacity.consultation_slot(doctor, max(chain['results'].values())) is None:
                combination = []
            if len(combination) > len(best):
                best = combination
            if len(combination) >= min_n:
                return combination
            failures += 1

        if best and len(best) < min_n:
            log(f'A test combination of at least {min_n} tests could not be built; {len(best)} test(s) assigned', level='warning')
        return best
