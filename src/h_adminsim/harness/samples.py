import os
import re
import json
import time
import random
import hashlib
from typing import Callable, Optional
from datetime import timedelta

from h_adminsim import __version__
from h_adminsim.registry.harness import (
    HARNESS_SAMPLES_FILE,
    HARNESS_SAMPLES_VERSION,
    HARNESS_SAMPLE_ADVANCE_BOUNDS,
    HARNESS_SAMPLE_FIRST_VISIT_MAX,
    HARNESS_FIRST_VISIT_SAMPLES_FILE,
    HARNESS_SAMPLE_FIRST_VISIT_PER_KIND,
    HARNESS_SAMPLE_BUSY_LOADS,
    HARNESS_SAMPLE_REVIEW_MAX,
    HARNESS_SAMPLE_TIME_BUDGET_S,
    HARNESS_SAMPLE_REVIEW_PER_KIND,
    HARNESS_SAMPLE_SHIFT_LEAD_HOURS,
    HARNESS_SAMPLE_SCHEDULE_BUDGET_S,
)
from h_adminsim.tools.scheduling_rule import SchedulingRule
from h_adminsim.environment.hospital import HospitalEnvironment
from h_adminsim.tools.negotiation_metrics import NegotiationMetrics
from h_adminsim.policy.context import RestrictContext, ReviewContext, FirstVisitReviewContext
from h_adminsim.simulation.opfu_scheduling_simulation import OPFUSchedulingSimulation
from h_adminsim.simulation.opfv_scheduling_simulation import OPFVSchedulingSimulation
from h_adminsim.registry.policy import POLICY_BUILTIN_METRIC_IDS
from h_adminsim.utils import log
from h_adminsim.utils.filesys_utils import get_files, json_load
from h_adminsim.utils.policy_utils import followup_patient_records, first_visit_patient_records
from h_adminsim.utils.common_utils import encode_non_finite, decode_non_finite, resolve_valid_from, str_to_datetime


# Scheduling objective the staff books for each preference (`indifferent` patients get the earliest results)
_SCHEDULING_MODE = {'visit_min': 'visit_min', 'stay_min': 'stay_min', 'throughput_max': 'throughput_max'}
_MEMO: dict = {}       # (digest, cache file name) -> samples built in this process
_DIGESTS: dict = {}    # (file, mtime, size) stamps -> digest
_ISO_DATE = re.compile(r'^\d{4}-\d{2}-\d{2}$')



def _agent_data_files(agent_data_path: str) -> list[str]:
    """
    The agent data JSON files of a file or directory path, sorted.

    Args:
        agent_data_path (str): An agent data JSON file, or a directory of them.

    Returns:
        list[str]: The files.
    """
    return [agent_data_path] if agent_data_path.endswith('.json') else sorted(get_files(agent_data_path, ext='json'))



def agent_data_digest(agent_data_path: str) -> str:
    """
    Fingerprint of agent data, the package version and the sample format version, which together determine the
    generated samples.

    Args:
        agent_data_path (str): An agent data JSON file, or a directory of them.

    Returns:
        str: A sha256 hex digest.
    """
    files = _agent_data_files(agent_data_path)
    stamp = tuple((p, os.path.getmtime(p), os.path.getsize(p)) for p in files)   # unchanged files are not hashed again
    if stamp not in _DIGESTS:
        digest = hashlib.sha256(f"{__version__}/{HARNESS_SAMPLES_VERSION}".encode())
        for path in files:
            digest.update(os.path.basename(path).encode())
            with open(path, 'rb') as f:
                digest.update(f.read())
        _DIGESTS[stamp] = digest.hexdigest()
    return _DIGESTS[stamp]



def _gain_kind(gpc: float) -> str:
    """
    Kind of the hospital's gain from a patient switching to ``throughput_max``.

    Args:
        gpc (float): The patient's gain per concession.

    Returns:
        str: ``'zero'``, ``'finite'`` or ``'inf'`` (a free win).
    """
    if not gpc:
        return 'zero'
    return 'inf' if gpc == float('inf') else 'finite'



def _review_context(data: dict, env: HospitalEnvironment, gt: dict, record: dict) -> Optional[ReviewContext]:
    """
    The review context of one follow-up patient, as the simulator builds it when the staff books the patient's own
    preference with the scheduling tool: the preferred schedule, the ``throughput_max`` counterfactual and the metrics.

    Args:
        data (dict): The hospital's agent data.
        env (HospitalEnvironment): The hospital environment.
        gt (dict): The patient's ground-truth entry.
        record (dict): The patient record (`ctx.patient`).

    Returns:
        Optional[ReviewContext]: The context, or None if the tests cannot all be scheduled.
    """
    preference = (gt.get('preference') or ['throughput_max'])[0]
    codes = [t['code'] for t in gt.get('required_tests') or []]
    rule = SchedulingRule(data['metadata'], data['department'], env)
    devices = env.get_test_device_schedule(test_code=codes, test_device_information=data['test'])
    result = rule.schedule_tests(_SCHEDULING_MODE.get(preference, 'throughput_max'), devices, codes,
                                 time_budget_s=HARNESS_SAMPLE_SCHEDULE_BUDGET_S, unavailable=gt.get('unavailable'))
    if result['status'] != 'ok' or result['unscheduled']:
        return None
    preferred = OPFUSchedulingSimulation.postprocessing('tool_calling', {**result, 'fu_schedule': {'doctor': [], 'schedule': []}})
    metrics = NegotiationMetrics(preference=preference, achieved_schedule=preferred, filtered_test_device_information=devices,
                                 rule=rule, environment=env, unavailable=gt.get('unavailable')).to_dict()
    return ReviewContext(preference=preference,
                         metrics={k: metrics[k] for k in POLICY_BUILTIN_METRIC_IDS | {'preference'}},
                         patient=record,
                         schedules={'preferred': metrics['_P'], 'hospital': metrics['_T']})



def _restrict_contexts(data: dict, env: HospitalEnvironment, record: dict) -> list[RestrictContext]:
    """
    Snapshots of one hospital's test capacity for `restrict` hooks:
        - the simulation start (the fixed and pre-filled bookings only);
        - later, so that the first open date opens `HARNESS_SAMPLE_SHIFT_LEAD_HOURS` from now (the start has no date
          opening within a day);
        - the later one on a busy day: each open (test, date) booked to at least a share of its capacity cycling through
          `HARNESS_SAMPLE_BUSY_LOADS` (a synthetic load, since the samples do not run the simulation that fills dates).

    Args:
        data (dict): The hospital's agent data.
        env (HospitalEnvironment): The hospital environment at the simulation start.
        record (dict): A patient record for `ctx.patient` (the smoke test swaps in other patients).

    Returns:
        list[RestrictContext]: The snapshots.
    """
    start = RestrictContext(current_time=env.current_time, start_hour=data['metadata']['time']['start_hour'],
                            utc_offset=env._utc_offset, test_capacity=env.test_capacity,
                            test_duration=env.test_duration, booked_hours=env.booked_test_hours(), patient=record)
    open_pairs = sorted((c, d) for (c, d), h in start.test_capacity.items() if h > 0)
    if not open_pairs:
        return [start]
    first = min(start.lead_hours(d) for _, d in open_pairs)
    later_time = str_to_datetime(start.current_time) + timedelta(hours=first - HARNESS_SAMPLE_SHIFT_LEAD_HOURS)
    later = {**start.to_dict(), 'current_time': later_time.isoformat(timespec='seconds')}
    busy_hours = dict(start.booked_hours)
    for i, pair in enumerate(open_pairs):
        load = HARNESS_SAMPLE_BUSY_LOADS[i % len(HARNESS_SAMPLE_BUSY_LOADS)]
        busy_hours[pair] = max(busy_hours.get(pair, 0.0), load * start.test_capacity[pair])
    busy = {**later, 'booked_hours': [[c, d, h] for (c, d), h in busy_hours.items()]}
    return [start, RestrictContext.from_dict(later), RestrictContext.from_dict(busy)]



def build_sample_contexts(agent_data_path: str,
                          per_kind: int = HARNESS_SAMPLE_REVIEW_PER_KIND,
                          max_review: int = HARNESS_SAMPLE_REVIEW_MAX,
                          time_budget_s: float = HARNESS_SAMPLE_TIME_BUDGET_S,
                          seed: int = 0) -> tuple[list[ReviewContext], list[RestrictContext]]:
    """
    Smoke-test inputs built from agent data with the simulator's own scheduler and metrics (no LLM).

    Review contexts are spread over (preference, urgency, gain kind): follow-up patients are taken in a seeded random
    order, one (preference, urgency) group at a time in turn, and kept while their kind has fewer than `per_kind`
    samples; a group whose three gain kinds are all filled is skipped. It stops at `max_review` samples, when every
    group is filled or exhausted, or at the time budget.
    Restrict contexts are capacity snapshots of every hospital (see `_restrict_contexts`).

    Args:
        agent_data_path (str): An agent data JSON file, or a directory of them.
        per_kind (int, optional): Review samples per (preference, urgency, gain kind). Defaults to
                                  `HARNESS_SAMPLE_REVIEW_PER_KIND`.
        max_review (int, optional): Most review samples. Defaults to `HARNESS_SAMPLE_REVIEW_MAX`.
        time_budget_s (float, optional): Wall-clock budget for computing review samples. Defaults to
                                         `HARNESS_SAMPLE_TIME_BUDGET_S`.
        seed (int, optional): Seed of the patient order. Defaults to 0.

    Returns:
        tuple[list[ReviewContext], list[RestrictContext]]: The review and restrict contexts.
    """
    rng = random.Random(seed)
    hospitals = []
    for path in _agent_data_files(agent_data_path):
        data = json_load(path)
        records = followup_patient_records(data)
        if not records:
            continue
        env = HospitalEnvironment(data)
        patients = [gt for gt, _ in data.get('agent_data') or [] if gt.get('visit_type') == 'follow_up_visit']
        rng.shuffle(patients)
        hospitals.append((data, env, records, patients))

    restrict = [ctx for data, env, records, _ in hospitals
                for ctx in _restrict_contexts(data, env, rng.choice(list(records.values())))]

    # Patients grouped by (preference, urgency), in seeded random order within each group
    groups = {}
    for hospital in hospitals:
        for gt in hospital[3]:
            record = hospital[2].get(gt.get('patient'))
            if record:
                key = ((gt.get('preference') or ['throughput_max'])[0], record.get('urgency'))
                groups.setdefault(key, []).append((hospital, gt, record))
    for members in groups.values():
        rng.shuffle(members)

    review, kinds, start = [], {}, time.time()
    while groups and len(review) < max_review and time.time() - start < time_budget_s:
        for key in sorted(groups, key=str):     # one patient per group per round
            members = groups[key]
            if not members or all(kinds.get((*key, g), 0) >= per_kind for g in ('zero', 'finite', 'inf')):
                del groups[key]
                continue
            (data, env, _, _), gt, record = members.pop()
            try:
                ctx = _review_context(data, env, gt, record)
            except Exception as e:
                log(f"Skipped a sample patient ({type(e).__name__}: {e})", level='warning')
                continue
            kind = (*key, _gain_kind(ctx.metrics['gpc'])) if ctx else None
            if ctx and kinds.get(kind, 0) < per_kind:
                kinds[kind] = kinds.get(kind, 0) + 1
                review.append(ctx)
            if len(review) >= max_review or time.time() - start >= time_budget_s:
                break
    return review, restrict



def _advance_kind(metrics: dict) -> str:
    """
    Kind of how much earlier the department's earliest appointment is than the proposal.

    Args:
        metrics (dict): The built-in first-visit metrics.

    Returns:
        str: ``'same'`` (the proposal itself), or the band of ``advance_days`` (`HARNESS_SAMPLE_ADVANCE_BOUNDS`), e.g.
             ``'<1d'``, ``'<7d'``, ``'>=7d'``.
    """
    if metrics['same_slot']:
        return 'same'
    for bound in HARNESS_SAMPLE_ADVANCE_BOUNDS:
        if metrics['advance_days'] < bound:
            return f"<{bound:g}d"
    return f">={HARNESS_SAMPLE_ADVANCE_BOUNDS[-1]:g}d"



def _first_visit_context(data: dict, env: HospitalEnvironment, gt: dict, preference: str, record: dict,
                         departments: dict) -> Optional[FirstVisitReviewContext]:
    """
    The review context of one first-visit patient's doctor or date preference, as the simulator builds it when the staff
    books that preference with the scheduling tool at the simulation start: the proposal (the preferred doctor's
    earliest appointment, or the earliest one from the date asked for), the department's earliest appointment and the
    built-in first-visit metrics.

    Args:
        data (dict): The hospital's agent data.
        env (HospitalEnvironment): The hospital environment at the simulation start.
        gt (dict): The patient's ground-truth entry.
        preference (str): ``'doctor'`` or ``'date'``.
        record (dict): The patient record (`ctx.patient`).
        departments (dict): Cache of each department's doctor schedules, filled here.

    Returns:
        Optional[FirstVisitReviewContext]: The context, or None if the preference cannot be booked (an unknown doctor
                                           or date, no opening).
    """
    department = gt.get('department')
    department = department[0] if isinstance(department, list) and department else department
    if department not in departments:
        departments[department] = env.get_doctor_schedule(department, doctor_information=data['doctor'])
    doctors = departments[department]
    rule = SchedulingRule(data['metadata'], data['department'], env)
    if preference == 'doctor':
        preferred_doctor, valid_from = gt.get('attending_physician'), None
        if preferred_doctor not in (doctors.get('doctor') or {}):
            return None
        candidates = rule.physician_filter(doctors, preferred_doctor)
    else:
        preferred_doctor, valid_from = None, resolve_valid_from(gt, env.current_time)    # as asked on a call at the start
        if not (isinstance(valid_from, str) and _ISO_DATE.match(valid_from)):
            return None
        record = {**record, 'valid_from': valid_from}
        candidates = rule.date_filter(doctors, valid_from)
    if not candidates:
        return None
    doctor, start = min((c.split(';;;') for c in candidates), key=lambda c: (str_to_datetime(c[1]), c[0]))
    proposal = OPFVSchedulingSimulation.postprocessing('tool_calling', {'doctor': [doctor], 'schedule': [start]}, doctors)
    asap = OPFVSchedulingSimulation.earliest_appointment(rule, doctors, doctor)
    if asap is None:
        return None
    P, T = (OPFVSchedulingSimulation.appointment(proposal, env._utc_offset),
            OPFVSchedulingSimulation.appointment(asap, env._utc_offset))
    metrics = OPFVSchedulingSimulation.review_metrics(preference, P, T, preferred_doctor, valid_from)
    return FirstVisitReviewContext(preference=preference, metrics=metrics, patient=record,
                                   schedules={'preferred': P, 'hospital': T})



def build_first_visit_contexts(agent_data_path: str,
                               per_kind: int = HARNESS_SAMPLE_FIRST_VISIT_PER_KIND,
                               max_samples: int = HARNESS_SAMPLE_FIRST_VISIT_MAX,
                               time_budget_s: float = HARNESS_SAMPLE_TIME_BUDGET_S,
                               seed: int = 0) -> list[FirstVisitReviewContext]:
    """
    First-visit smoke-test inputs built from agent data with the simulator's scheduling rule and metrics (no LLM): one
    `first_visit_review` context per sampled (patient, preference), for the patients asking for a doctor or a date.

    Contexts are spread over (preference, advance kind) as in `build_sample_contexts` (urgency is not known when a
    first visit is booked): patients are taken in a seeded random order, one preference at a time in turn, and kept
    while their advance kind (`_advance_kind`) has fewer than `per_kind` samples. It stops at `max_samples`, when
    every group is filled or exhausted, or at the time budget.

    Args:
        agent_data_path (str): An agent data JSON file, or a directory of them.
        per_kind (int, optional): Samples per (preference, advance kind). Defaults to
                                  `HARNESS_SAMPLE_FIRST_VISIT_PER_KIND`.
        max_samples (int, optional): Most samples. Defaults to `HARNESS_SAMPLE_FIRST_VISIT_MAX`.
        time_budget_s (float, optional): Wall-clock budget. Defaults to `HARNESS_SAMPLE_TIME_BUDGET_S`.
        seed (int, optional): Seed of the patient order. Defaults to 0.

    Returns:
        list[FirstVisitReviewContext]: The contexts.
    """
    rng = random.Random(seed)
    groups = {}
    for path in _agent_data_files(agent_data_path):
        data = json_load(path)
        records = first_visit_patient_records(data)
        if not records:
            continue
        hospital = (data, HospitalEnvironment(data), {})
        for gt, _ in data.get('agent_data') or []:
            record = records.get(gt.get('patient'))
            if gt.get('visit_type') != 'first_visit' or record is None:
                continue
            preferences = gt.get('preference') or []
            for preference in dict.fromkeys(preferences if isinstance(preferences, list) else [preferences]):
                if preference in OPFVSchedulingSimulation.REVIEWED_PREFERENCES:
                    groups.setdefault((preference,), []).append((hospital, gt, preference, record))
    for members in groups.values():
        rng.shuffle(members)

    kinds = ('same', *(f"<{b:g}d" for b in HARNESS_SAMPLE_ADVANCE_BOUNDS), f">={HARNESS_SAMPLE_ADVANCE_BOUNDS[-1]:g}d")
    samples, filled, start = [], {}, time.time()
    while groups and len(samples) < max_samples and time.time() - start < time_budget_s:
        for key in sorted(groups, key=str):     # one patient per group per round
            members = groups[key]
            if not members or all(filled.get((*key, k), 0) >= per_kind for k in kinds):
                del groups[key]
                continue
            (data, env, departments), gt, preference, record = members.pop()
            try:
                ctx = _first_visit_context(data, env, gt, preference, record, departments)
            except Exception as e:
                log(f"Skipped a first-visit sample patient ({type(e).__name__}: {e})", level='warning')
                continue
            kind = (*key, _advance_kind(ctx.metrics.to_dict())) if ctx else None
            if ctx and filled.get(kind, 0) < per_kind:
                filled[kind] = filled.get(kind, 0) + 1
                samples.append(ctx)
            if len(samples) >= max_samples or time.time() - start >= time_budget_s:
                break
    return samples



def _cached(agent_data_path: str, cache_dir: Optional[str], file_name: str, build: Callable[[], dict]) -> dict:
    """
    Samples of agent data built once (`build`), then reused from memory and, with `cache_dir`, from
    ``<cache_dir>/<file_name>`` (rebuilt when the data or the package version changes).

    Args:
        agent_data_path (str): An agent data JSON file, or a directory of them.
        cache_dir (Optional[str]): Directory of the cache file. None keeps them in memory only.
        file_name (str): The cache file name.
        build (Callable[[], dict]): Builds the samples as a JSON-serializable dict (non-finite numbers encoded).

    Returns:
        dict: The stored samples, with ``digest`` and ``source``.
    """
    digest = agent_data_digest(agent_data_path)
    cache = os.path.join(cache_dir, file_name) if cache_dir else None
    cached = None
    if cache and os.path.isfile(cache):
        with open(cache) as f:
            cached = json.load(f)
        if cached.get('digest') != digest:
            cached = None           # built from other data or another package version
    stored = _MEMO.get((digest, file_name)) or cached
    if stored is None:
        log(f"Building smoke-test samples ({file_name}) from {agent_data_path} ...")
        stored = {'digest': digest, 'source': os.path.abspath(agent_data_path), **build()}
    if cache and cached is None:
        os.makedirs(cache_dir, exist_ok=True)
        with open(cache, 'w') as f:
            json.dump(stored, f, indent=4, ensure_ascii=False, allow_nan=False)   # readable; inf already stored as 'inf'
    _MEMO[(digest, file_name)] = stored
    return stored



def first_visit_sample_contexts(agent_data_path: str, cache_dir: Optional[str] = None) -> list[FirstVisitReviewContext]:
    """
    The first-visit smoke-test inputs for agent data: built once per data (`build_first_visit_contexts`), then reused
    from memory and, with `cache_dir`, from ``<cache_dir>/first_visit_samples.json``.

    Args:
        agent_data_path (str): An agent data JSON file, or a directory of them.
        cache_dir (Optional[str], optional): Directory of the cache file (e.g. the policy directory). Defaults to None.

    Returns:
        list[FirstVisitReviewContext]: The `first_visit_review` contexts.
    """
    stored = _cached(agent_data_path, cache_dir, HARNESS_FIRST_VISIT_SAMPLES_FILE, lambda: encode_non_finite(
        {'first_visit_review': [c.to_dict() for c in build_first_visit_contexts(agent_data_path)]}))
    return [FirstVisitReviewContext.from_dict({**c, 'metrics': decode_non_finite(c['metrics'])})
            for c in stored['first_visit_review']]



def sample_contexts(agent_data_path: str, cache_dir: Optional[str] = None) -> tuple[list[ReviewContext], list[RestrictContext]]:
    """
    The smoke-test inputs for agent data: built once per data (`build_sample_contexts`), then reused from memory and, with
    `cache_dir`, from ``<cache_dir>/samples.json`` (rebuilt when the data or the package version changes).

    Args:
        agent_data_path (str): An agent data JSON file, or a directory of them.
        cache_dir (Optional[str], optional): Directory of the cache file (e.g. the policy directory). Defaults to None.

    Returns:
        tuple[list[ReviewContext], list[RestrictContext]]: The review and restrict contexts.
    """
    def build() -> dict:
        review, restrict = build_sample_contexts(agent_data_path)
        return encode_non_finite({'review': [c.to_dict() for c in review], 'restrict': [c.to_dict() for c in restrict]})

    stored = _cached(agent_data_path, cache_dir, HARNESS_SAMPLES_FILE, build)
    return ([ReviewContext.from_dict({**c, 'metrics': decode_non_finite(c['metrics'])}) for c in stored['review']],
            [RestrictContext.from_dict(c) for c in stored['restrict']])
