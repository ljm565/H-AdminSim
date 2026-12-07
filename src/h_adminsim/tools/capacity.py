import math
from decimal import Decimal
from datetime import datetime, timedelta
from typing import Iterable, Optional

from h_adminsim.utils.common_utils import (
    convert_time_to_segment,
    convert_segment_to_time,
    split_into_contiguous_chunks,
)



def at_hour(date: str, hour: float) -> datetime:
    """
    A time of a date.

    Args:
        date (str): ISO date (YYYY-MM-DD).
        hour (float): Hour of the day.

    Returns:
        datetime: The naive datetime.
    """
    return datetime.fromisoformat(date) + timedelta(hours=hour)



class HospitalCapacity:
    """
    A hospital's free appointment slots before any patient books: each doctor's consultation slots and each test
    device's exam slots outside their fixed schedules. Cohorts are drawn against them (see `CohortSynthesizer`) and
    loads measured with them (see `h_adminsim.tools.load_estimator`).
    """
    def __init__(self, hospital: dict):
        """
        Read the hospital's time grid, doctors and tests.

        Args:
            hospital (dict): Hospital data (``metadata``, ``department``, ``doctor``, optional ``test``), or agent
                             data, which holds the same keys.
        """
        time = hospital['metadata']['time']
        self.start_hour = float(time['start_hour'])
        self.end_hour = float(time['end_hour'])
        self.interval_hour = float(time['interval_hour'])
        self.metadata = hospital['metadata']
        self.departments = hospital['department']
        self.doctors = hospital['doctor']
        self.tests = {test['code']: {**test, 'department': department}
                      for department, tests in (hospital.get('test') or {}).items() for test in tests}
        self.test_dates = sorted({date for test in self.tests.values() for device in test['devices'].values()
                                  for date in device['schedule']})
        self._segments = convert_time_to_segment(self.start_hour, self.end_hour, self.interval_hour)
        self._slots = {}


    def units(self, hours: float) -> int:
        """
        Time-grid units an appointment of a length takes (at least one).

        Args:
            hours (float): Length in hours.

        Returns:
            int: The number of units.
        """
        return max(1, math.ceil(Decimal(str(hours)) / Decimal(str(self.interval_hour))))


    def free_slots(self, busy: list[list[float]], units: int) -> list[tuple[float, float]]:
        """
        The non-overlapping slots of a length that fit in a day's free time, packed from the start of each free run.

        Args:
            busy (list[list[float]]): The day's busy ``[start, end]`` hours.
            units (int): Slot length in time-grid units.

        Returns:
            list[tuple[float, float]]: ``(start, end)`` hours of each slot.
        """
        taken = set()
        for start, end in busy:
            taken.update(convert_time_to_segment(self.start_hour, self.end_hour, self.interval_hour, time_range=[start, end]))
        free = [s for s in self._segments if s not in taken]
        return [convert_segment_to_time(self.start_hour, self.end_hour, self.interval_hour, chunk)
                for chunk in split_into_contiguous_chunks(free, units)]


    def doctor_slots(self, doctor: str, date: str) -> list[tuple[float, float]]:
        """
        A doctor's free consultation slots on a date (none on a date outside their schedule).

        Args:
            doctor (str): Doctor name.
            date (str): ISO date.

        Returns:
            list[tuple[float, float]]: ``(start, end)`` hours.
        """
        key = ('doctor', doctor, date)
        if key not in self._slots:
            info = self.doctors[doctor]
            busy = info['schedule'].get(date)
            units = self.units(float(Decimal(1) / Decimal(str(info['capacity_per_hour']))))
            self._slots[key] = [] if busy is None else self.free_slots(busy, units)
        return self._slots[key]


    def device_slots(self, code: str, device: str, date: str) -> list[tuple[float, float]]:
        """
        A test device's free exam slots on a date (none on a date outside its schedule).

        Args:
            code (str): Test code.
            device (str): Device name.
            date (str): ISO date.

        Returns:
            list[tuple[float, float]]: ``(start, end)`` hours.
        """
        key = ('device', device, date)
        if key not in self._slots:
            test = self.tests[code]
            busy = test['devices'][device]['schedule'].get(date)
            self._slots[key] = [] if busy is None else self.free_slots(busy, self.units(test['duration_hour']))
        return self._slots[key]


    def doctor_dates(self, doctor: str) -> list[str]:
        """
        The dates of a doctor's schedule.

        Args:
            doctor (str): Doctor name.

        Returns:
            list[str]: ISO dates, in order.
        """
        return sorted(self.doctors[doctor]['schedule'])


    def doctor_capacity(self, doctor: str, dates: Optional[Iterable[str]] = None) -> int:
        """
        A doctor's free consultation slots over dates.

        Args:
            doctor (str): Doctor name.
            dates (Optional[Iterable[str]], optional): ISO dates; None counts every date of their schedule. Defaults to None.

        Returns:
            int: The number of slots.
        """
        return sum(len(self.doctor_slots(doctor, date)) for date in (self.doctor_dates(doctor) if dates is None else dates))


    def department_capacity(self, department: str, dates: Optional[Iterable[str]] = None) -> int:
        """
        A department's free consultation slots over dates (all of its doctors).

        Args:
            department (str): Department name.
            dates (Optional[Iterable[str]], optional): ISO dates; None counts every scheduled date. Defaults to None.

        Returns:
            int: The number of slots.
        """
        dates = None if dates is None else list(dates)
        return sum(self.doctor_capacity(doctor, dates) for doctor in self.departments[department]['doctor'])


    def test_capacity(self, code: str, dates: Optional[Iterable[str]] = None) -> int:
        """
        A test's free exam slots over dates (all of its devices).

        Args:
            code (str): Test code.
            dates (Optional[Iterable[str]], optional): ISO dates; None counts every scheduled date. Defaults to None.

        Returns:
            int: The number of slots.
        """
        test = self.tests[code]
        return sum(len(self.device_slots(code, device, date))
                   for device, info in test['devices'].items()
                   for date in (sorted(info['schedule']) if dates is None else dates))


    @staticmethod
    def new_chain(after: datetime) -> dict:
        """
        An empty follow-up test chain, to be placed after a time (see `place_test`).

        Args:
            after (datetime): Tests start after this time.

        Returns:
            dict: ``{'after', 'results', 'blocked'}``: the end of the last test, each placed test's result time, and
                  each test's dates ruled out by `avoid_same_day`.
        """
        return {'after': after, 'results': {}, 'blocked': {}}


    def place_test(self, code: str, chain: dict) -> Optional[tuple[datetime, datetime, str]]:
        """
        The earliest free slot of a test that follows a chain: after its last test ended and after the results of the
        tests it depends on, on no date a placed test rules out. Slots booked by patients are not considered.

        Args:
            code (str): Test code.
            chain (dict): The chain so far (see `new_chain`).

        Returns:
            Optional[tuple[datetime, datetime, str]]: ``(start, end, device)``, or None if no slot fits.
        """
        test = self.tests[code]
        earliest = max([chain['after'], *(chain['results'][dep] for dep in test['depends_on'] if dep in chain['results'])])
        blocked = chain['blocked'].get(code, set())
        best = None
        for device, info in sorted(test['devices'].items()):
            for date in sorted(info['schedule']):
                if date < earliest.date().isoformat() or date in blocked:
                    continue
                slot = next(((at_hour(date, st), at_hour(date, tr)) for st, tr in self.device_slots(code, device, date)
                             if at_hour(date, st) > earliest), None)
                if slot is not None:
                    if best is None or slot[0] < best[0]:
                        best = (*slot, device)
                    break
        return best


    def add_test(self, code: str, slot: tuple[datetime, datetime, str], chain: dict) -> None:
        """
        Add a placed test to a chain (in place).

        Args:
            code (str): Test code.
            slot (tuple[datetime, datetime, str]): Its slot (see `place_test`).
            chain (dict): The chain (see `new_chain`).
        """
        test = self.tests[code]
        chain['after'] = slot[1]
        chain['results'][code] = slot[1] + timedelta(hours=test['result_hours'])
        for other in test['avoid_same_day']:
            chain['blocked'].setdefault(other, set()).add(slot[1].date().isoformat())


    def consultation_slot(self, doctor: str, after: datetime) -> Optional[tuple[datetime, datetime]]:
        """
        A doctor's earliest free consultation slot starting at or after a time.

        Args:
            doctor (str): Doctor name.
            after (datetime): The earliest start.

        Returns:
            Optional[tuple[datetime, datetime]]: ``(start, end)``, or None if none is left in their schedule.
        """
        for date in self.doctor_dates(doctor):
            if date < after.date().isoformat():
                continue
            for st, tr in self.doctor_slots(doctor, date):
                if at_hour(date, st) >= after:
                    return at_hour(date, st), at_hour(date, tr)
        return None


    def window_start(self) -> datetime:
        """
        The opening of the hospital's first simulation day, just before its first slot.

        Returns:
            datetime: The time.
        """
        return at_hour(self.metadata['start_date'], self.start_hour) - timedelta(minutes=1)


    def follow_up_feasible(self, codes: list[str], doctor: str, after: Optional[datetime] = None) -> bool:
        """
        Whether a follow-up fits an empty calendar: its tests one after another in the given order (each after the
        previous one and after the results it depends on, avoiding the dates `avoid_same_day` rules out), then the
        attending doctor's result consultation once every result is out.

        Args:
            codes (list[str]): Test codes, in order.
            doctor (str): Attending physician.
            after (Optional[datetime], optional): The tests start after this time; None means the opening of the
                                                  first simulation day. Defaults to None.

        Returns:
            bool: True if every test and the consultation fit.
        """
        chain = HospitalCapacity.new_chain(self.window_start() if after is None else after)
        for code in codes:
            slot = self.place_test(code, chain)
            if slot is None:
                return False
            self.add_test(code, slot, chain)
        return self.consultation_slot(doctor, max(chain['results'].values())) is not None
