"""
Per-run follow-up analysis: one run's results in a form that runs on the same dataset are compared by (e.g. the
dashboard's results step). Values that need several runs are left to the comparison, which has every run's analysis:
device ΔU against a baseline run, where to cut the U curves, and the dates over in every run.
"""
import os
import math
from collections import Counter, defaultdict
from decimal import Decimal, getcontext
from typing import Iterable, Iterator, Optional

import numpy as np

from h_adminsim.policy.builtin.capacity_protection import CapacityProtectionPolicy
from h_adminsim.tools.evaluator import FollowUpVisitEvaluator
from h_adminsim.tools.negotiation_metrics import frontload_pairs
from h_adminsim.utils.common_utils import compare_iso_time, encode_non_finite, get_iso_time, str_to_datetime
from h_adminsim.utils.filesys_utils import get_files, json_load
from h_adminsim.utils.policy_utils import run_policy_summary

ANALYSIS_VERSION = 1
# Protection window a run without capacity protection is measured over (the built-in policy's defaults)
DEFAULT_WINDOW = {'horizon_days': CapacityProtectionPolicy.horizon_days,
                  'release_hours': CapacityProtectionPolicy.release_hours}
# Ratios the reserved slice is measured at, so a run without protection can stand in for a protected one's baseline
RESERVED_RATIOS = (0.1, 0.2, 0.3, 0.4)



def segment_range(interval: list, start_hour: float, time_unit: float, nseg: int) -> range:
    """
    Slot indices `[a, b)` an `[start, end]` hour interval covers within the operating day.

    The epsilon keeps float noise (e.g. 9.05 / 0.05 = 0.9999...) from shifting a boundary slot.

    Args:
        interval (list): `[start hour, end hour]`.
        start_hour (float): Opening hour.
        time_unit (float): Slot length in hours.
        nseg (int): Slots per day.

    Returns:
        range: The slot indices.
    """
    a = max(0, math.floor((float(interval[0]) - start_hour) / time_unit + 1e-9))
    b = min(nseg, math.ceil((float(interval[1]) - start_hour) / time_unit - 1e-9))
    return range(a, b)


def calendar_axis(sources: Iterable[dict], start_hour: float, end_hour: float, time_unit: float) -> dict:
    """
    Every device's slots over its whole calendar (every date of its schedule, every slot of the day) and the slots
    taken before the simulation, closed days included.

    Args:
        sources (Iterable[dict]): Hospital data (`agent_data/<hospital>_agent.json`) of the run's hospitals.
        start_hour (float): Opening hour.
        end_hour (float): Closing hour.
        time_unit (float): Slot length in hours.

    Returns:
        dict: `{device: (offset {date: first slot}, universe set, initially booked set)}`.
    """
    nseg = round((end_hour - start_hour) / time_unit)
    busy = {}
    for data in sources:
        for tests in (data.get('test') or {}).values():
            for test in tests:
                for device, info in (test.get('devices') or {}).items():
                    per_date = busy.setdefault(device, {})
                    for date, intervals in (info.get('schedule') or {}).items():
                        occupied = set()
                        for interval in (intervals or []):
                            if isinstance(interval, (list, tuple)) and len(interval) >= 2:
                                occupied.update(segment_range(interval, start_hour, time_unit, nseg))
                        per_date[date] = occupied

    axis = {}
    for device, per_date in busy.items():
        offset, booked0, acc = {}, set(), 0
        for date in sorted(per_date):
            offset[date] = acc
            booked0.update(acc + s for s in per_date[date])
            acc += nseg
        axis[device] = (offset, set(range(acc)), booked0)
    return axis


def replay_bookings(preds: Iterable[dict],
                    axis: dict,
                    start_hour: float,
                    time_unit: float,
                    nseg: int) -> Iterator[tuple[dict, dict, dict]]:
    """
    Replay a run's follow-up bookings on the calendar axis in processing order, releasing cancelled ones.

    A cancelled booking keeps only its cancellation time (`last_updated_time` is overwritten on cancel), so its slots
    are held from its position until the hospital clock (the latest `last_updated_time` of a live booking so far)
    reaches that time, then released before the next booking. Slots are reference-counted, so a release never frees
    a slot another live booking or the initial schedule still holds.

    Args:
        preds (Iterable[dict]): Final predictions in stored (processing) order.
        axis (dict): `calendar_axis` of the run's hospitals.
        start_hour (float): Opening hour.
        time_unit (float): Slot length in hours.
        nseg (int): Slots per day.

    Returns:
        Iterator[tuple[dict, dict, dict]]: `(pred, freed, added)` per booking with test slots; `freed` / `added` are
                                           `{device: [slot index]}` released just before it / taken by it.
    """
    base = {d: b0 for d, (_, _, b0) in axis.items()}
    holds = {d: Counter() for d in axis}
    pending, clock = [], None                   # pending: (cancel time, device, slots)
    for fp in preds:
        added = {}
        for t in (fp.get('test') or []):
            dev, date, sch = t.get('device'), t.get('date'), t.get('schedule')
            if not (dev and date and sch) or dev not in axis or date not in axis[dev][0]:
                continue
            off = axis[dev][0][date]
            added.setdefault(dev, []).extend(off + i for i in segment_range(sch, start_hour, time_unit, nseg))
        if not added:
            continue
        cancelled = fp.get('status') == 'cancelled'
        at = fp.get('last_updated_time')
        if at and not cancelled and (clock is None or compare_iso_time(at, clock)):
            clock = at

        # Release the cancellations the clock has reached
        freed, keep = {}, []
        for ct, dev, slots in pending:
            if clock is None or compare_iso_time(ct, clock):
                keep.append((ct, dev, slots))
                continue
            for i in slots:
                holds[dev][i] -= 1
                freed.setdefault(dev, set()).add(i)
        pending = keep

        for dev, slots in added.items():
            for i in slots:
                holds[dev][i] += 1
        freed = {dev: [i for i in s if holds[dev][i] <= 0 and i not in base[dev]] for dev, s in freed.items()}
        freed = {dev: s for dev, s in freed.items() if s}

        if cancelled and at:
            pending.extend((at, dev, slots) for dev, slots in added.items())
        yield fp, freed, added


def frontload_score(slots: np.ndarray) -> Optional[float]:
    """
    Mann-Whitney front-loading of a 0/1 slot array (1 = booked): the share of (booked, free) pairs with the booking
    first.

    Args:
        slots (np.ndarray): 0/1 per slot, in calendar order.

    Returns:
        Optional[float]: The score, None without a booked or a free slot.
    """
    nb = int(slots.sum())
    nf = slots.size - nb
    if nb == 0 or nf == 0:
        return None
    before = np.cumsum(slots)                # booked slots at or before each index
    return float(before[slots == 0].sum()) / (nb * nf)


def frontload_curve(preds: Iterable[dict], sources: Iterable[dict], start_hour: float, end_hour: float,
                    time_unit: float) -> dict:
    """
    Mean device front-loading U after every booking (the initial schedule first), over each device's whole calendar.

    Args:
        preds (Iterable[dict]): Final predictions in stored (processing) order.
        sources (Iterable[dict]): Hospital data of the run's hospitals.
        start_hour (float): Opening hour.
        end_hour (float): Closing hour.
        time_unit (float): Slot length in hours.

    Returns:
        dict: `y` (U per step) and `clock_cross` (index of the first booking made once the hospital clock reached the
              first test date; past it, free slots on past dates distort U), None if it never did.
    """
    nseg = round((end_hour - start_hour) / time_unit)
    axis = calendar_axis(sources, start_hour, end_hour, time_unit)
    arrs = {}
    for d, (_, uni, b0) in axis.items():
        a = np.zeros(len(uni), dtype=np.int64)
        a[list(b0)] = 1
        arrs[d] = a
    cur = {d: frontload_score(a) for d, a in arrs.items()}

    def mean() -> float:
        v = [x for x in cur.values() if x is not None]
        return sum(v) / len(v)

    first_date = min(date for offset, _, _ in axis.values() for date in offset)
    calendar_start, clock_cross, ys = None, None, [mean()]
    for fp, freed, added in replay_bookings(preds, axis, start_hour, time_unit, nseg):
        for dev, slots in freed.items():
            arrs[dev][slots] = 0
        for dev, slots in added.items():
            arrs[dev][slots] = 1
        for dev in set(freed) | set(added):
            cur[dev] = frontload_score(arrs[dev])
        ys.append(mean())
        booked_at = fp.get('last_updated_time')
        if clock_cross is None and booked_at and fp.get('status') != 'cancelled':
            calendar_start = calendar_start or get_iso_time(start_hour, first_date, booked_at[-6:])
            if not compare_iso_time(calendar_start, booked_at):
                clock_cross = len(ys) - 1
    return {'y': ys, 'clock_cross': clock_cross}


def device_frontload(preds: list[dict], source: dict, start_hour: float, end_hour: float, time_unit: float) -> dict:
    """
    Front-loading U of each device's bookings over its slots free before the simulation (open dates only), as in
    the evaluator's per-device ΔU.

    Args:
        preds (list[dict]): Final predictions.
        source (dict): The hospital's data.
        start_hour (float): Opening hour.
        end_hour (float): Closing hour.
        time_unit (float): Slot length in hours.

    Returns:
        dict: `{device: {'u': score or None, 'n': bookings}}` for every device with free slots.
    """
    nseg = round((end_hour - start_hour) / time_unit)
    vacant = {}
    for tests in (source.get('test') or {}).values():
        for test in tests:
            for device, info in (test.get('devices') or {}).items():
                per_date = vacant.setdefault(device, {})
                for date, intervals in (info.get('schedule') or {}).items():
                    occupied = set()
                    for interval in (intervals or []):
                        occupied.update(segment_range(interval, start_hour, time_unit, nseg))
                    free = set(range(nseg)) - occupied
                    if free:                # a date the device is closed all day is left out
                        per_date[date] = free

    bookings = defaultdict(list)
    for fp in preds:
        for t in (fp.get('test') or []):
            dev, date, sch = t.get('device'), t.get('date'), t.get('schedule')
            if dev and date and sch:
                bookings[dev].append((date, sch))

    out = {}
    for dev, per_date in vacant.items():
        if not per_date:
            continue
        offset = {d: i * nseg for i, d in enumerate(sorted(per_date))}
        universe = {offset[d] + s for d, free in per_date.items() for s in free}
        booked = {offset[date] + s for date, sch in bookings.get(dev, []) if date in offset
                  for s in segment_range(sch, start_hour, time_unit, nseg)} & universe
        free = universe - booked
        if not booked:
            u = None
        elif not free:
            u = 1.0
        else:
            good, total = frontload_pairs(booked, free)
            u = good / total
        out[dev] = {'u': round(u, 4) if u is not None else None, 'n': len(bookings.get(dev, []))}
    return out


def _date_capacity(source: dict, start_hour: float, end_hour: float) -> tuple[dict, dict]:
    """
    Working and fixed (pre-booked) hours per (test, date) of the open devices: a device closed all day adds none.

    Args:
        source (dict): The hospital's data.
        start_hour (float): Opening hour.
        end_hour (float): Closing hour.

    Returns:
        tuple[dict, dict]: `{(test code, date): Decimal working hours}` and the same for fixed hours.
    """
    day = Decimal(str(end_hour)) - Decimal(str(start_hour))
    work, fixed = defaultdict(Decimal), defaultdict(Decimal)
    for tests in (source.get('test') or {}).values():
        for t in tests:
            for info in (t.get('devices') or {}).values():
                for date, intervals in (info.get('schedule') or {}).items():
                    busy = sum((Decimal(str(e)) - Decimal(str(s)) for s, e in intervals or []), Decimal(0))
                    if busy >= day:
                        continue
                    work[(t['code'], date)] += day
                    fixed[(t['code'], date)] += busy
    return work, fixed


def _reserved_fill(items: dict, work: dict, fixed: dict, opening: dict, ratio: float, window: dict,
                   dates: set) -> dict:
    """
    Who filled the reserved slice (the top `ratio` of each (test, date) working capacity) on the given dates: the
    live tests stacked on the fixed hours in booking order, the hours above `(1 - ratio)` of the capacity tagged by
    urgency and by the date's lead time at booking (protected window / released / beyond the window).

    Args:
        items (dict): `{(test code, date): [(booked at, urgency, Decimal hours)]}` of the live tests.
        work (dict): Working hours per (test code, date).
        fixed (dict): Fixed hours per (test code, date).
        opening (dict): Opening time (datetime) of each date.
        ratio (float): Share of the capacity reserved.
        window (dict): `horizon_days` and `release_hours` of the protection window.
        dates (set): Dates to measure.

    Returns:
        dict: `{date: {'fixed': hours, '<urgency>|<phase>': hours}}`.
    """
    horizon, release = float(window['horizon_days']) * 24, float(window['release_hours'])
    r = Decimal(str(ratio))
    out = defaultdict(lambda: defaultdict(Decimal))
    for key, cap in work.items():
        date = key[1]
        if date not in dates:
            continue
        limit, level = (1 - r) * cap, fixed[key]
        out[date]['fixed'] += max(Decimal(0), min(level, cap) - limit)
        for booked_at, urgency, hours in sorted(items.get(key, []), key=lambda z: z[0]):
            inside = max(Decimal(0), min(level + hours, cap) - max(level, limit))
            if inside > 0:
                lead = (opening[date] - booked_at).total_seconds() / 3600
                phase = 'protected' if release <= lead < horizon else 'released' if lead < release else 'beyond'
                out[date][f'{urgency}|{phase}'] += inside
            level += hours
    return {d: {k: round(float(v), 2) for k, v in cats.items()} for d, cats in out.items()}


def _hospital_analysis(result_file: str, source: dict, evaluator: FollowUpVisitEvaluator, window: dict,
                       ratios: list[float]) -> dict:
    """
    One hospital's part of `analyze_follow_up_run`.

    Args:
        result_file (str): The hospital's result file.
        source (dict): The hospital's data.
        evaluator (FollowUpVisitEvaluator): An evaluator over the run (operating window, test capacity).
        window (dict): Protection window to measure access and the reserved slice over.
        ratios (list[float]): Reserved slice ratios.

    Returns:
        dict: See `analyze_follow_up_run`.
    """
    start_hour, end_hour, time_unit = evaluator.start_hour, evaluator.end_hour, evaluator.time_unit
    rows = list(evaluator._booking_rows([result_file]))
    preds = [fp for _, fp, _ in rows if isinstance(fp, dict)]

    # Live tests per (test, date) with their booking time and urgency, and the run's last booking time
    items, last, offset = defaultdict(list), None, None
    for _, fp, status in rows:
        if not isinstance(fp, dict) or not fp.get('last_updated_time'):
            continue
        booked_at = str_to_datetime(fp['last_updated_time'])
        offset = booked_at.strftime('%z')
        last = booked_at if last is None or booked_at > last else last
        if status is not True or fp.get('status') == 'cancelled':
            continue
        for t in fp.get('test') or []:
            if t.get('schedule') and t.get('status') != 'cancelled':
                hours = Decimal(str(t['schedule'][1])) - Decimal(str(t['schedule'][0]))
                items[(t['code'], t['date'])].append((booked_at, fp.get('urgency'), hours))

    # Capacity per test date, and whether the date is over by the run's end (nothing on it can change any more)
    work, fixed = _date_capacity(source, start_hour, end_hour)
    all_dates = sorted({d for _, d in work})
    opening = {d: str_to_datetime(get_iso_time(start_hour, d, offset)) for d in all_dates}
    closing = {d: str_to_datetime(get_iso_time(end_hour, d, offset)) for d in all_dates}
    over = {d for d in all_dates if last is not None and closing[d] <= last}
    dates = []
    for d in all_dates:
        keys = [k for k in work if k[1] == d]
        booked = {u: sum((h for k in keys for _, urg, h in items.get(k, []) if urg == u), Decimal(0)) for u in ('urgent', 'normal')}
        total = sum((h for k in keys for _, _, h in items.get(k, [])), Decimal(0))
        dates.append({'date': d, 'work_h': round(float(sum((work[k] for k in keys), Decimal(0))), 2),
                      'fixed_h': round(float(sum((fixed[k] for k in keys), Decimal(0))), 2),
                      'booked_h': round(float(total), 2), 'urgent_h': round(float(booked['urgent']), 2),
                      'normal_h': round(float(booked['normal']), 2), 'over': d in over})

    # Negotiation: the eligible cohort and its statistics
    cohort = evaluator._eligible_cohort([result_file])
    stats = {'n_total': sum(1 for _ in evaluator._iter_metrics([result_file])), **evaluator._cohort_stats(cohort)}

    # Front-loading: the U curve over the run and each device's U over its free slots
    curve = frontload_curve(preds, [source], start_hour, end_hour, time_unit)
    return {
        'hospital': os.path.basename(result_file).split('_agent_result')[0],
        'bookings': {
            'rows': sum(1 for gt, _, _ in rows if isinstance(gt, dict)),
            'booked': sum(1 for gt, fp, st in rows if isinstance(gt, dict) and st is True and isinstance(fp, dict)),
        },
        'negotiation': {'stats': stats, 'cohort': encode_non_finite(cohort)},
        'access': evaluator._protection_summary(result_file, window),
        'dates': dates,
        'reserved': {str(r): _reserved_fill(items, work, fixed, opening, r, window, over) for r in ratios},
        'curve': {'y': [round(v, 6) for v in curve['y']], 'clock_cross': curve['clock_cross']},
        'devices': device_frontload(preds, source, start_hour, end_hour, time_unit),
        'last_booking_at': last.isoformat() if last else None,
    }


def analyze_follow_up_run(result_dir: str, agent_data_dir: str) -> dict:
    """
    Analyze one follow-up run, per hospital: negotiation, access by urgency, capacity per test date, the reserved
    slice and device front-loading.

    A run without capacity protection is measured over the built-in protection's default window, and its reserved
    slice at `RESERVED_RATIOS`, so it can serve as a protected run's baseline.

    Args:
        result_dir (str): The run's results directory (`<hospital>_agent_result.json` files and `_metadata`).
        agent_data_dir (str): The agent data directory the run used (`<hospital>_agent.json` files).

    Returns:
        dict: `version`, `window` (operating hours), `policy` (`mode`, `review`, `capacity_protection`, `policies`),
              `protection_window` (the window measured over) and `hospitals`; per hospital `hospital`, `bookings`,
              `negotiation` (`stats`, `cohort`), `access` (the evaluator's protection summary), `dates` (working,
              fixed and booked hours per test date, `over` once the date passed before the run ended), `reserved`
              (`{ratio: {date: hours by group}}` on the dates over), `curve` (`y`, `clock_cross`), `devices` and
              `last_booking_at`.

    Raises:
        FileNotFoundError: If the run has no result file or a hospital's data is missing.
    """
    getcontext().prec = 10
    files = sorted(get_files(result_dir, '_result.json'))
    if not files:
        raise FileNotFoundError(f"No '*_result.json' under {result_dir}")
    evaluator = FollowUpVisitEvaluator(protection_paths=[result_dir], agent_data_path=agent_data_dir)
    summary = run_policy_summary(json_load(files[0]).get('_metadata') or {}, where=result_dir)
    protection = summary['capacity_protection']
    window = {k: float((protection or {}).get(k, DEFAULT_WINDOW[k])) for k in DEFAULT_WINDOW}
    ratios = sorted(set(RESERVED_RATIOS) | ({float(protection['ratio'])} if protection and protection.get('ratio') else set()))

    hospitals = []
    for file in files:
        hospital_id = os.path.basename(file).split('_agent_result')[0]
        source_path = os.path.join(agent_data_dir, f'{hospital_id}_agent.json')
        if not os.path.isfile(source_path):
            raise FileNotFoundError(f'No hospital data for {file}: {source_path}')
        hospitals.append(_hospital_analysis(file, json_load(source_path), evaluator, window, ratios))

    review = summary['review']
    return {
        'version': ANALYSIS_VERSION,
        'window': {'start_hour': evaluator.start_hour, 'end_hour': evaluator.end_hour, 'time_unit': evaluator.time_unit},
        'policy': {
            'mode': summary['mode'],
            'review': {'id': review.get('id'), 'name': review.get('name'), 'params': review.get('params') or {}} if review else None,
            'capacity_protection': protection,
            'policies': [{k: p.get(k) for k in ('id', 'name', 'source', 'hooks')} for p in summary['policies']],
        },
        'protection_window': window,
        'hospitals': hospitals,
    }
