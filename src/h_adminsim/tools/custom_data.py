from typing import Any, Iterable, Optional, TYPE_CHECKING

from h_adminsim.utils.filesys_utils import bundled_symptom_file, json_load
from h_adminsim.utils.validation_utils import is_integer, is_number, is_text_list

if TYPE_CHECKING:
    from sconf import Config

URGENCY_LEVELS = ('urgent', 'normal')
TEST_FIELDS = ('name', 'code', 'duration_hour', 'priority', 'result_hours', 'depends_on', 'avoid_same_day', 'description')



def load_symptom_map(path: Optional[str] = None) -> Any:
    """
    Read a symptom file.

    Args:
        path (Optional[str], optional): The file; the packaged ``symptom.json`` if None. Defaults to None.

    Returns:
        Any: Its content (see `check_symptom_map` for the format).
    """
    return json_load(path or bundled_symptom_file())



def check_department_info(data: Any, config: Optional['Config'] = None, with_follow_up: bool = False) -> tuple[list[str], list[str]]:
    """
    Check a department info file before hospitals are synthesized from it. The format is the packaged
    ``department.json``'s: ``{'specialty': {<group>: {'code', 'subspecialty': {<department>: {'code', 'field': [<specialty
    name>, ...], 'tests': [<test>, ...]}}}}}``, a test being ``{name, code, duration_hour, priority, result_hours,
    depends_on, avoid_same_day, description}`` (``depends_on`` lists codes of the same department, an entry may be a
    list of alternatives).

    Args:
        data (Any): The file's content.
        config (Optional[Config], optional): Synthesis config, to check the departments and tests a hospital may draw
                                             (``department_per_hospital.max``, ``test_per_department.min``). Defaults to None.
        with_follow_up (bool, optional): Whether the hospitals get tests (each department then needs its own).
                                         Defaults to False.

    Returns:
        tuple[list[str], list[str]]: Errors (synthesis would fail or make unusable hospitals) and warnings.
    """
    specialty = data.get('specialty') if isinstance(data, dict) else None
    if not isinstance(specialty, dict) or not specialty:
        return ['`specialty` must map specialty groups to their departments'], []

    errors, warnings, departments = [], [], {}
    for group, group_info in specialty.items():
        subspecialty = group_info.get('subspecialty') if isinstance(group_info, dict) else None
        if not isinstance(subspecialty, dict) or not subspecialty:
            errors.append(f'specialty.{group}: `subspecialty` must map department names to their information')
            continue
        for department, info in subspecialty.items():
            where = f'specialty.{group}.subspecialty.{department}'
            if department in departments:
                errors.append(f'{where}: the department is also listed under specialty.{departments[department][0]}')
            elif not isinstance(info, dict):
                errors.append(f'{where}: must be a mapping')
            else:
                departments[department] = (f'specialty.{group}', info)
                if not isinstance(info.get('code'), str) or not info['code'].strip():
                    errors.append(f'{where}.code: a non-empty string is required')
                if not is_text_list(info.get('field')):
                    errors.append(f'{where}.field: a non-empty list of specialty names is required')

    codes = [info.get('code') for _, info in departments.values()]
    repeated = sorted({c for c in codes if isinstance(c, str) and codes.count(c) > 1})
    if repeated:
        errors.append(f'department codes must be unique: {repeated}')
    if config is not None and len(departments) < config.hospital_data.department_per_hospital.max:
        errors.append(f'{len(departments)} department(s) listed, but a hospital may draw up to '
                      f'{config.hospital_data.department_per_hospital.max} (`department_per_hospital.max`)')
    if with_follow_up:
        tests_errors, tests_warnings = _check_tests(departments, config)
        errors += tests_errors
        warnings += tests_warnings
    return errors, warnings



def _check_tests(departments: dict, config: Optional['Config'] = None) -> tuple[list[str], list[str]]:
    """
    Check each department's tests (see `check_department_info`).

    Args:
        departments (dict): ``{department: (location, info)}``.
        config (Optional[Config], optional): Synthesis config (``test_per_department.min``). Defaults to None.

    Returns:
        tuple[list[str], list[str]]: Errors and warnings.
    """
    errors, warnings, owner, valid = [], [], {}, {}
    for department, (group, info) in departments.items():
        where = f'{group}.subspecialty.{department}.tests'
        tests = info.get('tests')
        if not isinstance(tests, list) or not tests:
            errors.append(f'{where}: follow-up data needs a non-empty list of tests for every department')
            continue
        if config is not None and len(tests) < config.hospital_data.follow_up_visit.test_per_department.min:
            warnings.append(f'{where}: {len(tests)} test(s), fewer than `test_per_department.min` '
                            f'({config.hospital_data.follow_up_visit.test_per_department.min})')
        valid[department] = []
        for i, test in enumerate(tests):
            at = f'{where}[{i}]'
            if not isinstance(test, dict):
                errors.append(f'{at}: must be a mapping')
                continue
            missing = [k for k in TEST_FIELDS if k not in test]
            if missing:
                errors.append(f'{at}: missing {missing}')
                continue
            problems = []
            if not isinstance(test['code'], str) or not test['code'].strip():
                problems.append('`code` must be a non-empty string')
            elif test['code'] in owner:
                problems.append(f"code {test['code']!r} is also used in {owner[test['code']]}")
            if not isinstance(test['name'], str) or not test['name'].strip():
                problems.append('`name` must be a non-empty string')
            if not is_number(test['duration_hour']) or test['duration_hour'] <= 0:
                problems.append('`duration_hour` must be a positive number')
            if not is_integer(test['priority']) or test['priority'] < 0:
                problems.append('`priority` must be a non-negative integer')
            if not is_number(test['result_hours']) or test['result_hours'] < 0:
                problems.append('`result_hours` must be a non-negative number')
            if not isinstance(test['description'], str):
                problems.append('`description` must be a string')
            if not isinstance(test['depends_on'], list) or not all(
                    isinstance(d, str) or is_text_list(d) for d in test['depends_on']):
                problems.append('`depends_on` must list test codes (an entry may be a list of alternatives)')
            if not isinstance(test['avoid_same_day'], list) or not all(isinstance(d, str) for d in test['avoid_same_day']):
                problems.append('`avoid_same_day` must list test codes')
            if problems:
                errors.append(f"{at}: {'; '.join(problems)}")
                continue
            owner[test['code']] = department
            valid[department].append((at, test))

    # Dependencies: tests of the same department, no cycle, not a higher priority than the test needing them
    for department, tests in valid.items():
        by_code = {test['code']: test for _, test in tests}
        for at, test in tests:
            for dep in (d for entry in test['depends_on'] for d in ([entry] if isinstance(entry, str) else entry)):
                if dep == test['code']:
                    errors.append(f'{at}: depends on itself')
                elif dep not in owner:
                    errors.append(f'{at}: depends on an unknown test {dep!r}')
                elif owner[dep] != department:
                    errors.append(f'{at}: depends on {dep!r} of {owner[dep]}; a test can only depend on tests of its own department')
                elif by_code[dep]['priority'] > test['priority']:
                    warnings.append(f"{at}: depends on {dep!r} of a higher priority, so it is never given to a patient "
                                    f"(a patient's tests never go down in priority)")
            unknown = [d for d in test['avoid_same_day'] if d not in owner]
            if unknown:
                warnings.append(f'{at}: `avoid_same_day` names unknown tests {unknown} (ignored)')
        cycle = _dependency_cycle(by_code)
        if cycle:
            errors.append(f"{department}: tests depend on each other in a cycle ({' -> '.join(cycle)})")
    return errors, warnings



def _dependency_cycle(tests: dict) -> Optional[list[str]]:
    """
    A cycle among one department's test dependencies (every alternative counted), if any.

    Args:
        tests (dict): ``{code: test}``.

    Returns:
        Optional[list[str]]: The codes along the cycle (the first repeated at the end), or None.
    """
    edges = {code: [d for entry in test['depends_on'] for d in ([entry] if isinstance(entry, str) else entry) if d in tests]
             for code, test in tests.items()}
    state, path = {}, []

    def visit(code: str) -> Optional[list[str]]:
        state[code] = 'open'
        path.append(code)
        for dep in edges[code]:
            if state.get(dep) == 'open':
                return path[path.index(dep):] + [dep]
            if dep not in state:
                found = visit(dep)
                if found:
                    return found
        state[code] = 'done'
        path.pop()
        return None

    for code in edges:
        if code not in state:
            found = visit(code)
            if found:
                return found
    return None



def symptom_problem(symptom: Any, department: Optional[str] = None) -> Optional[str]:
    """
    What is wrong with a patient's disease (as a cohort's ``first_visit.symptom`` holds it): ``{'disease', 'department':
    [...], 'urgency', 'symptom': [...]}``.

    Args:
        symptom (Any): The disease.
        department (Optional[str], optional): The department the patient visits, which the disease must list.
                                              Defaults to None.

    Returns:
        Optional[str]: The problem, or None if there is none.
    """
    if not isinstance(symptom, dict):
        return 'must be a mapping {disease, department, urgency, symptom}'
    problems = []
    if not isinstance(symptom.get('disease'), str) or not symptom['disease'].strip():
        problems.append('`disease` must be a non-empty string')
    if not is_text_list(symptom.get('department')):
        problems.append('`department` must be a non-empty list of departments')
    elif department is not None and department not in symptom['department']:
        problems.append(f'`department` must list {department!r}')
    if symptom.get('urgency') not in URGENCY_LEVELS:
        problems.append(f'`urgency` must be one of {list(URGENCY_LEVELS)}')
    if not is_text_list(symptom.get('symptom')):
        problems.append('`symptom` must be a non-empty list of symptoms')
    return '; '.join(problems) or None



def check_symptom_map(data: Any, departments: Optional[Iterable[str]] = None) -> tuple[list[str], list[str]]:
    """
    Check a symptom file before patients' diseases are drawn from it. The format is the packaged ``symptom.json``'s:
    ``{<department>: [{<disease>: {'department': [<departments treating it>, ...], 'urgency': 'urgent' | 'normal',
    'symptom': [<symptom>, ...]}}, ...]}``.

    Args:
        data (Any): The file's content.
        departments (Optional[Iterable[str]], optional): Departments patients will visit (the hospitals'), each of
                                                         which needs diseases. Defaults to None.

    Returns:
        tuple[list[str], list[str]]: Errors (diseases could not be drawn, or would be malformed) and warnings.
    """
    if not isinstance(data, dict) or not data:
        return ['the symptom file must map department names to lists of diseases'], []

    errors, warnings = [], []
    for department, diseases in data.items():
        if not isinstance(diseases, list) or not diseases:
            errors.append(f'{department}: a non-empty list of diseases is required')
            continue
        for i, item in enumerate(diseases):
            if not isinstance(item, dict) or len(item) != 1:
                errors.append(f'{department}[{i}]: each disease must be {{<disease name>: {{department, urgency, symptom}}}}')
                continue
            (name, info), = item.items()
            problem = symptom_problem({'disease': name, **info} if isinstance(info, dict) else info, department)
            if problem:
                errors.append(f'{department}[{i}] ({name}): {problem}')

    if departments is not None:
        departments = sorted(set(departments))
        missing = [d for d in departments if d not in data]
        if missing:
            errors.append(f'no diseases for the departments {missing}: every department patients visit needs its diseases')
        for department in departments:
            diseases = data.get(department)
            if isinstance(diseases, list) and diseases and not any(
                    isinstance(item, dict) and len(item) == 1 and isinstance(info := next(iter(item.values())), dict)
                    and isinstance(info.get('department'), list) and len(info['department']) == 1 for item in diseases):
                warnings.append(f'{department}: no disease treated by this department alone, so a patient asking for '
                                f'one of its doctors may be sent to another department')
    return errors, warnings
