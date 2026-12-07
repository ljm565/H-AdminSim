import os
import math
import random
from tqdm import tqdm
from pathlib import Path
from copy import deepcopy
from importlib import resources
from decimal import Decimal, getcontext
from typing import Optional, TYPE_CHECKING

from h_adminsim.registry import variables
from h_adminsim.task.schedule_assign import ScheduleAssigner
from h_adminsim.tools.synthdat.data_synthesizer import DataSynthesizer
from h_adminsim.utils import log, colorstr
from h_adminsim.utils.common_utils import generate_date_range, padded_int, to_dict
from h_adminsim.utils.filesys_utils import json_load, json_save_fast
from h_adminsim.utils.random_utils import generate_random_prob

if TYPE_CHECKING:
    from sconf import Config



class HospitalSynthesizer(DataSynthesizer):
    def __init__(self, config: 'Config', with_follow_up: bool = False):
        """
        Set up a new project directory for hospital synthesis; each hospital gets a folder under its ``data`` folder.

        Args:
            config (Config): Data synthesis config (``hospital_data`` settings).
            with_follow_up (bool, optional): If True, hospitals also get tests and devices, and doctor schedules cover
                                             the follow-up extra days. Defaults to False.
        """
        super().__init__(config)
        self.with_follow_up = with_follow_up
        self.data_dir = self.save_dir / 'data'
        os.makedirs(self.data_dir, exist_ok=True)
        getcontext().prec = 10


    def synthesize(self, department_info_path: Optional[str] = None) -> list[Path]:
        """
        Synthesize and save every hospital: departments, doctors and their schedules, and (with follow-ups) tests and
        their devices' schedules. Patients are drawn separately (see `CohortSynthesizer`).

        Args:
            department_info_path (Optional[str], optional): Department info file; the packaged ``department.json`` if None. Defaults to None.

        Returns:
            list[Path]: The saved hospital files, ``data/hospital_<i>/hospital_<i>.json`` (the folder later holds the
                        hospital's ``cohort/`` and ``agent_data/`` too).
        """
        paths = []
        hospitals = DataSynthesizer.hospital_list_generator(self._n)
        for i, hospital in tqdm(enumerate(hospitals), desc='Synthesizing hospitals..', total=len(hospitals)):
            data = to_dict(DataSynthesizer.define_hospital_info(
                self.config, hospital, department_info_path, with_follow_up=self.with_follow_up
            ))
            if self.with_follow_up:
                data['test'] = HospitalSynthesizer._generate_test_schedule(self.config, data, department_info_path)
            name = f'hospital_{padded_int(i, len(str(self._n)))}'
            os.makedirs(self.data_dir / name, exist_ok=True)
            path = self.data_dir / name / f'{name}.json'
            json_save_fast(path, data)
            paths.append(path)
        log(f"Total {len(paths)} hospitals synthesized. Path: `{self.data_dir}`", color=True)
        return paths


    @staticmethod
    def _generate_test_schedule(config: 'Config', 
                                hospital_data: dict,
                                department_info_path: Optional[str] = None) -> dict:
        """
        Pick each department's tests and generate their devices' fixed schedules.

        Test durations are rounded up to a multiple of the hospital time unit.

        Args:
            config (Config): Data synthesis config (``hospital_data.follow_up_visit`` settings).
            hospital_data (dict): Hospital data with ``metadata`` and ``department``.
            department_info_path (Optional[str], optional): Department info file; the packaged ``department.json`` if None. Defaults to None.

        Returns:
            dict: ``{department: [test dict with devices and schedules]}`` (the value for ``hospital_data['test']``).
        """
        # Hospital time parameters
        metadata = hospital_data['metadata']
        start_hour = float(metadata['time']['start_hour'])
        end_hour = float(metadata['time']['end_hour'])
        interval_hour = float(metadata['time']['interval_hour'])
        start_date = metadata['start_date']
        days = metadata['days']
        fu_config = config.hospital_data.follow_up_visit
        
        # Initialize eligible tests
        departments = list(hospital_data['department'].keys())
        eligible_tests = {
            d: HospitalSynthesizer._test_list_generator(
                d,
                fu_config.test_per_department.min,
                fu_config.test_per_department.max,
                department_info_path,
            ) for d in departments
        }

        # Round each test duration up to a multiple of the hospital time unit, so every downstream consumer
        # (scheduling tools, sanity checker, environment capacity, FHIR conversion) books and checks the same length
        adjusted = []
        for test_list in eligible_tests.values():
            for _test in test_list:
                n_units = max(1, math.ceil(Decimal(str(_test['duration_hour'])) / Decimal(str(interval_hour))))
                aligned = float(n_units * Decimal(str(interval_hour)))
                if aligned != _test['duration_hour']:
                    adjusted.append(f"{_test['code']} ({_test['duration_hour']}h -> {aligned}h)")
                    _test['duration_hour'] = aligned
        if adjusted:
            log(f"Test durations rounded up to the time unit ({interval_hour}h): {', '.join(adjusted)}")

        # Assign random fixed schedules for the tests
        dates = generate_date_range(start_date, days)
        scheduler = ScheduleAssigner(start_hour, end_hour, interval_hour)
        day_closed_prob = fu_config.test_day_closed_prob
        for test_list in eligible_tests.values():
            for _test in test_list:
                device_n = random.randint(fu_config.n_machines_per_test.min, fu_config.n_machines_per_test.max)
                _test['device_n'] = device_n
                _test['devices'] = dict()

                # Fixed bookings occupy one exam's duration each, instead of scattered single segments
                block_size = max(1, math.ceil(Decimal(str(_test['duration_hour'])) / Decimal(str(interval_hour))))
                for i in range(device_n):
                    device_name = f"{_test['code']}-{i}"
                    _test['devices'][device_name] = dict()
                    test_schedule = {}
                    for date in dates:
                        # Randomly close the whole day for this device (coverage=1.0 => zero vacancy)
                        if random.random() < day_closed_prob:
                            test_schedule[date] = scheduler(1.0)[1]     # One full-day interval marks the closed day
                            continue
                        coverage = generate_random_prob(
                            fu_config.test_has_schedule_prob,
                            fu_config.test_fixed_schedule_ratio.min,
                            fu_config.test_fixed_schedule_ratio.max,
                        )
                        test_schedule[date] = scheduler(coverage, block_size=block_size)[1]
                    _test['devices'][device_name]['schedule'] = test_schedule
        
        # Pick out scheduling dependencies based on the current test information
        code_to_test_name = {test['code']: test['name'] for _, tests in eligible_tests.items() for test in tests}
        for tests in eligible_tests.values():
            for test in tests:
                test['depends_on'] = [dep for dep in test.get('depends_on', []) if dep in code_to_test_name]
                test['avoid_same_day'] = [dep for dep in test.get('avoid_same_day', []) if dep in code_to_test_name]
        
        return eligible_tests


    @staticmethod
    def _test_list_generator(department: str,
                             min_n_per_department: int, 
                             max_n_per_department: int, 
                             file_path: Optional[str] = None) -> list[dict]:
        """
        Randomly pick a department's tests, always including their dependencies.

        Args:
            department (str): Target department.
            min_n_per_department (int): Minimum number of tests (only warned about if not met).
            max_n_per_department (int): Maximum number of tests.
            file_path (Optional[str], optional): Department/test JSON file; the packaged ``department.json`` if None. Defaults to None.
        
        Returns:
            list[dict]: The selected test dicts.
        """
        if file_path == None:
            file_path = str(resources.files("h_adminsim.assets.departments").joinpath("department.json"))
        
        if variables.DEPARTMENT_TESTS is None:
            department_data = json_load(file_path)['specialty']
            variables.DEPARTMENT_TESTS = {
                k2: v2['tests']
                for v1 in department_data.values()
                for k2, v2 in v1['subspecialty'].items()
                if 'tests' in v2
            }
        
        all_tests = deepcopy(variables.DEPARTMENT_TESTS[department])
        code_to_test = {t['code']: t for t in all_tests}
        for test in all_tests:
            test['depends_on'] = [dep if isinstance(dep, str) else random.choice(dep) for dep in test['depends_on']]

        def _transitive_closure(code: str) -> set:
            """
            Codes required by ``code``, transitively, including itself.

            Args:
                code (str): Test code.

            Returns:
                set: The required test codes.
            """
            visited, stack = set(), [code]
            while stack:
                c = stack.pop()
                if c in visited:
                    continue
                visited.add(c)
                for dep in code_to_test.get(c, {}).get('depends_on', []):
                    stack.append(dep)
            return visited

        test_n = min(random.randint(min_n_per_department, max_n_per_department), len(all_tests))

        # Greedily pick tests in random order; add each test's full dep closure only
        # if it doesn't push the total over max_n_per_department.
        candidates = list(all_tests)
        random.shuffle(candidates)
        selected_codes = set()
        selected = list()

        for t in candidates:
            if len(selected_codes) >= test_n:
                break
            new_codes = sorted(list(_transitive_closure(t['code']) - selected_codes))
            if len(selected_codes) + len(new_codes) <= max_n_per_department:
                for c in new_codes:
                    selected_codes.add(c)
                    selected.append(code_to_test[c])

        # Sanity check: every depends_on must be present in the selected list
        final_codes = {t['code'] for t in selected}
        for t in selected:
            for dep in t.get('depends_on', []):
                assert dep in final_codes, \
                    colorstr("red",
                        (
                            f"[_test_list_generator] {t['code']} depends on {dep}, "
                            f"but {dep} is missing in selected tests for department '{department}'"
                        )
                    )

        if not (min_n_per_department <= len(selected) <= max_n_per_department):
            log(
                f"[_test_list_generator] department '{department}': selected {len(selected)} tests, "
                f"expected [{min_n_per_department}, {max_n_per_department}]",
                level='warning'
            )

        return selected
