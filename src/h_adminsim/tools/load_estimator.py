import math
from datetime import timedelta
from dataclasses import dataclass
from collections import Counter
from typing import Iterable, Optional, TYPE_CHECKING

from h_adminsim.policy.builtin.capacity_protection import CapacityProtectionPolicy
from h_adminsim.tools.capacity import HospitalCapacity
from h_adminsim.utils import log
from h_adminsim.utils.common_utils import str_to_datetime

if TYPE_CHECKING:
    from h_adminsim.policy.stack import PolicyStack

LOAD_WARN = 0.8         # Load from which a resource is warned about: bookings are likely to spill past the simulated days
LOAD_STRONG = 1.0       # Load from which the demand exceeds the free slots outright
SIMULATION_START_DAY_BEFORE = 3     # The simulation's default `booking_days_before_simulation`, for loads worked out before a run



@dataclass
class Demand:
    """One patient's demand on the hospital: their first visit (if simulated) and follow-up."""
    doctor: str                         # Attending physician
    first_visit: bool                   # Whether the first visit is booked in the simulation (not a seeded past visit)
    preference: Optional[str] = None    # First-visit primary preference
    tests: tuple = ()                   # Follow-up test codes (none without a follow-up)
    urgent: bool = False                # Whether the follow-up patient is `urgent`



@dataclass
class ResourceLoad:
    """A resource's demand against its free slots over the days the simulation books into."""
    kind: str           # 'department', 'doctor', 'test', 'virtual first visit' or 'calls'
    name: str
    demand: float
    capacity: float
    load: float
    days: int           # Days of capacity counted



def demands_from_cohort(cohort: dict) -> list[Demand]:
    """
    The demands of a patient cohort (see `AgentDataBuilder`).

    Args:
        cohort (dict): Patient cohort.

    Returns:
        list[Demand]: One per patient.
    """
    demands = []
    for patient in cohort['patient'].values():
        fv, fu = patient['first_visit'], patient.get('follow_up_visit')
        tests = tuple(t if isinstance(t, str) else t['code'] for t in (fu or {}).get('required_tests') or [])
        symptom = fv.get('symptom') if isinstance(fv.get('symptom'), dict) else {}
        demands.append(Demand(fv['attending_physician'], True, fv['preference'][0], tests, symptom.get('urgency') == 'urgent'))
    return demands



def demands_from_agent_data(first_visits: Iterable[tuple], follow_ups: Iterable[tuple]) -> list[Demand]:
    """
    The demands of the visits a simulation runs.

    Args:
        first_visits (Iterable[tuple]): First-visit ``(gt, test_data)`` pairs.
        follow_ups (Iterable[tuple]): Follow-up ``(gt, test_data)`` pairs (their first visit is simulated when it is
                                      among `first_visits`, else seeded in the past).

    Returns:
        list[Demand]: One per patient.
    """
    demands = {gt['patient']: Demand(gt['attending_physician'], True, gt['preference'][0]) for gt, _ in first_visits}
    for gt, test_data in follow_ups:
        symptom = (test_data.get('constraint') or {}).get('symptom')
        urgent = isinstance(symptom, dict) and symptom.get('urgency') == 'urgent'
        tests = tuple(t['code'] for t in gt.get('required_tests') or [])
        demand = demands.setdefault(gt['patient'], Demand(gt['attending_physician'], False))
        demand.tests, demand.urgent = tests, urgent
    return list(demands.values())



def estimate_load(hospital: dict,
                  demands: list[Demand],
                  start_day_before: float = 0.0,
                  call_interval: Optional[tuple[float, float]] = None,
                  protection_ratio: float = 0.0) -> list[ResourceLoad]:
    """
    Each resource's load: its demand over its free slots (before any booking) on the days the simulation books into,
    from the day the clock starts on.

    - department: first visits and follow-up result consultations of its doctors, over all its doctors' slots;
    - doctor: the first visits asking for them and their follow-up consultations (both bound to the doctor);
    - test: follow-ups needing it, over all its devices' slots; with a `protection_ratio` held back for urgent
      patients, the other patients' demand is weighed against the rest;
    - virtual first visit: the follow-ups whose first visit is not simulated (a follow-up-only run seeds it as a past
      visit), over their attending doctor's slots on the days before the clock starts (a seed that does not fit there
      lands later and moves the clock on);
    - calls (with `call_interval`): the time the calls take to come in, over the time from the clock's start to the
      end of the last simulated day (later calls can book nothing in it).

    Args:
        hospital (dict): Hospital or agent data (``metadata``, ``department``, ``doctor``, ``test``).
        demands (list[Demand]): The patients' demands.
        start_day_before (float, optional): Days before the start date the clock starts at. Defaults to 0.
        call_interval (Optional[tuple[float, float]], optional): ``(min, max)`` minutes between calls; None when
                                                                 bookings move the clock on. Defaults to None.
        protection_ratio (float, optional): Share of each test's capacity held back for urgent patients. Defaults to 0.

    Returns:
        list[ResourceLoad]: Every resource with demand, highest load first.
    """
    capacity = HospitalCapacity(hospital)
    metadata = hospital['metadata']
    first_day = str((str_to_datetime(metadata['start_date']) - timedelta(days=start_day_before)).date())
    doctor_department = {doctor: info['department'] for doctor, info in hospital['doctor'].items()}

    loads = []
    def add(kind: str, name: str, demand: float, cap: float, load: float, days: int) -> None:
        loads.append(ResourceLoad(kind, name, demand, cap, load if cap > 0 else math.inf, days))

    # Doctors and departments: consultations
    doctor_dates = {d: [x for x in capacity.doctor_dates(d) if x >= first_day] for d in hospital['doctor']}
    doctor_capacity = {d: capacity.doctor_capacity(d, dates) for d, dates in doctor_dates.items()}
    consultations = Counter()
    bound = Counter()
    for demand in demands:
        if demand.first_visit:
            consultations[demand.doctor] += 1
            bound[demand.doctor] += demand.preference == 'doctor'
        if demand.tests:
            consultations[demand.doctor] += 1
            bound[demand.doctor] += 1
    department_demand, department_capacity = Counter(), Counter()
    for doctor, count in consultations.items():
        department_demand[doctor_department[doctor]] += count
    for doctor, cap in doctor_capacity.items():
        department_capacity[doctor_department[doctor]] += cap
    for department, demand in department_demand.items():
        days = max(len(doctor_dates[d]) for d in hospital['department'][department]['doctor'])
        add('department', department, demand, department_capacity[department], demand / max(department_capacity[department], 1), days)
    for doctor, demand in bound.items():
        if demand:
            add('doctor', doctor, demand, doctor_capacity[doctor], demand / max(doctor_capacity[doctor], 1), len(doctor_dates[doctor]))

    # Tests: exams on their devices
    total, normal = Counter(), Counter()
    for demand in demands:
        for code in demand.tests:
            total[code] += 1
            normal[code] += not demand.urgent
    test_dates = [d for d in capacity.test_dates if d >= first_day]
    for code, demand in total.items():
        cap = capacity.test_capacity(code, test_dates)
        load = demand / max(cap, 1)
        if protection_ratio > 0:
            load = max(load, normal[code] / max(cap * (1 - protection_ratio), 1))
        add('test', code, demand, cap, load, len(test_dates))

    # Seeded first visits: before the clock starts, with the attending doctor
    seeded = Counter(demand.doctor for demand in demands if not demand.first_visit and demand.tests)
    for doctor, demand in seeded.items():
        before = [x for x in capacity.doctor_dates(doctor) if x < first_day]
        cap = capacity.doctor_capacity(doctor, before)
        add('virtual first visit', doctor, demand, cap, demand / max(cap, 1), len(before))

    # Calls: the time they take to come in
    if call_interval is not None:
        calls = sum(demand.first_visit for demand in demands) + sum(bool(demand.tests) for demand in demands)
        span = calls * (call_interval[0] + call_interval[1]) / 2
        start = str_to_datetime(metadata['start_date']) - timedelta(days=start_day_before)
        window = (str_to_datetime(metadata['end_date']) + timedelta(hours=float(metadata['time']['end_hour'])) - start).total_seconds() / 60
        add('calls', f'{calls} calls', span, window, span / max(window, 1), int(window // 1440))

    return sorted(loads, key=lambda r: r.load, reverse=True)



def cohort_loads(hospital: dict, cohort: dict, start_day_before: float = SIMULATION_START_DAY_BEFORE) -> list[ResourceLoad]:
    """
    The loads a cohort puts on its hospital, worked out before any run (a manual check: the simulation reports the
    loads of what it runs, see `Simulator`): its first visits and follow-ups together, plus the first visits a
    follow-up-only run would seed in the past (see `estimate_load`).

    Args:
        hospital (dict): Hospital data.
        cohort (dict): Patient cohort.
        start_day_before (float, optional): Days before the start date the clock starts at. Defaults to
                                            `SIMULATION_START_DAY_BEFORE`.

    Returns:
        list[ResourceLoad]: Every resource with demand, highest load first.
    """
    demands = demands_from_cohort(cohort)
    loads = estimate_load(hospital, demands, start_day_before)
    follow_up_only = [Demand(d.doctor, False, tests=d.tests, urgent=d.urgent) for d in demands if d.tests]
    loads += [r for r in estimate_load(hospital, follow_up_only, start_day_before) if r.kind == 'virtual first visit']
    return sorted(loads, key=lambda r: r.load, reverse=True)



def protection_ratio(policies: Optional['PolicyStack']) -> float:
    """
    The share of test capacity a follow-up policy stack holds back for urgent patients (its `capacity_protection`
    policies; 0 without one).

    Args:
        policies (Optional[PolicyStack]): The follow-up scheduling policies, or None.

    Returns:
        float: The largest ``ratio`` of its capacity protection policies.
    """
    return max((p.ratio for p in getattr(policies, 'policies', []) if isinstance(p, CapacityProtectionPolicy)), default=0.0)



def log_load_report(loads: list[ResourceLoad], hospital_name: str, n_patients: int, call_interval: Optional[tuple[float, float]] = None) -> None:
    """
    Log a hospital's resource loads: the highest ones, then a warning for each resource at `LOAD_WARN` or above
    (bookings are likely to spill past the simulated days) with what would bring it under: more days, fewer
    patients, more clinic days before the start for seeded first visits or, for the calls, a shorter interval.

    Args:
        loads (list[ResourceLoad]): The loads (see `estimate_load`).
        hospital_name (str): Hospital name, for the messages.
        n_patients (int): First-visit patients (or follow-up patients when only those are simulated).
        call_interval (Optional[tuple[float, float]], optional): ``(min, max)`` minutes between calls. Defaults to None.
    """
    if not loads:
        return
    top = ', '.join(f'{r.kind} {r.name} {r.load:.2f}' for r in loads[:3])
    log(f'[LOAD] {hospital_name}: highest resource loads {top} (warned from {LOAD_WARN})')

    flagged = [r for r in loads if r.load >= LOAD_WARN]
    for r in flagged[:10]:
        level = 'over capacity' if r.load >= LOAD_STRONG else 'near capacity'
        if r.kind == 'calls':
            calls = r.demand / ((call_interval[0] + call_interval[1]) / 2)
            hint = (f'the calls take {r.demand / 1440:.1f} days to come in, the simulation {r.capacity / 1440:.1f}; '
                    f'a mean interval under {r.capacity * LOAD_WARN / calls:.1f} minutes fits them')
        elif r.kind == 'virtual first visit':
            if not r.days:
                fix = 'there is no clinic day before it: `doctor_schedule_extra_days_before` must exceed `booking_days_before_simulation`'
            elif not math.isfinite(r.load):
                fix = 'the doctor works none of those days: more of them (`doctor_schedule_extra_days_before`) give the doctor working days there'
            else:
                fix = f'about {math.ceil(r.days * r.load / LOAD_WARN) - r.days} more of those days (`doctor_schedule_extra_days_before`) would bring it under {LOAD_WARN}'
            hint = (f'a follow-up-only run seeds {r.demand:.0f} past first visits in {r.capacity:.0f} free slots over the '
                    f'{r.days} clinic days before the clock starts, and later seeds move the clock on; {fix}')
        elif not math.isfinite(r.load):
            hint = f'{r.demand:.0f} bookings and no free slot'
        else:
            hint = (f'{r.demand:.0f} bookings for {r.capacity:.0f} free slots over {r.days} days; about '
                    f'{math.ceil(r.days * r.load / LOAD_WARN) - r.days} more days would bring it under {LOAD_WARN}')
        log(f'[LOAD] {hospital_name}: {r.kind} {r.name} is {level} (load {r.load:.2f}): {hint}', level='warning')
    if len(flagged) > 10:
        log(f'[LOAD] {hospital_name}: {len(flagged) - 10} more resources at load {LOAD_WARN} or above', level='warning')
    worst = max((r.load for r in flagged if r.kind != 'calls'), default=0.0)
    if math.isfinite(worst) and worst >= LOAD_WARN:
        log(f'[LOAD] {hospital_name}: at most {int(n_patients * LOAD_WARN / worst)} of the {n_patients} patients would keep '
            f'every resource under {LOAD_WARN}', level='warning')
