FIRST_NAMES = None
LAST_NAMES = None
DEPARTMENTS = None
HOSPITALS = None
COUNTRY_TIMEZONE_MAP = None
SYMPTOM_MAP = None
TELECOM_COUNTRY_CODE = None
SPECIALTIES = None
ADDRESSES = None
DEPARTMENT_TESTS = None
PRIORITY_MAP = {
    'priority_to_code': {
        0: 'initial',
        1: 'intermediate',
        2: 'advanced'
    },
    'code_to_priority': {
        'initial': 0,
        'intermediate': 1,
        'advanced': 2
    }
}
SCHEDULE_STATUS = {
    'scheduled': 'scheduled',
    'in_progress': 'in_progress',
    'completed': 'completed',
    'cancelled': 'cancelled',
    'not_yet': 'not_yet',
    'no_show': 'no_show',
    'deferred': 'deferred',     # No slot in the booking period for the request: the hospital is to contact the patient (not booked)
}
NOSHOW_REBOOK_STATUS = {        # A no-show booking's rebooking call: yet to come, never made, or simulated
    'pending': 'pending',
    'declined': 'declined',
    'done': 'done',
}
HALF_DAY_BOUNDARY_HOUR = 12.0
HALF_DAY_ALIASES = {
    'am': 'am', 'a.m.': 'am', 'morning': 'am', 'mornings': 'am',
    'pm': 'pm', 'p.m.': 'pm', 'afternoon': 'pm', 'afternoons': 'pm',
}
HALF_DAY_WORD = {'am': 'morning', 'pm': 'afternoon'}
HALF_DAY_RANGE = {
    'am': f'from opening until {int(HALF_DAY_BOUNDARY_HOUR)}:00',
    'pm': f'from {int(HALF_DAY_BOUNDARY_HOUR)}:00 until closing',
}
DEPARTMENT_NORMALIZATION = {
    'rheumatory': 'rheumatology',
    'pulmonology': 'pulmonary',
}
OCCUPATION = None
DISTANCE_VISIT_MIN_WEIGHT = {
    'near': 0.0,
    'medium': 0.3,
    'far': 0.6,
}