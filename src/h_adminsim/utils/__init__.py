import os
import threading
import logging.config
from importlib import resources
from contextlib import contextmanager
from typing import Any, Iterator, Optional



version_file_path = resources.files("h_adminsim").joinpath("version.txt")
LOGGING_NAME = f"H-AdminSim_{open(version_file_path).read().strip()}"
VERBOSE = True

_STAFF = threading.local()      # The staff whose call this thread runs (see `staff_scope`)
_STAFF_LOG_HANDLERS = {}        # {staff: file handler} of the staff logging to their own file (see `staff_log_files`)



class ColorFormatter(logging.Formatter):
    """Color a record's message by level; the record itself is left as is, for the other handlers."""
    COLORS = {'ERROR': 'red', 'WARNING': 'yellow', 'DEBUG': 'blue'}

    def format(self, record: logging.LogRecord) -> str:
        """
        Color the message by level, then format the record.

        Args:
            record (logging.LogRecord): The log record.

        Returns:
            str: The formatted message.
        """
        message = record.msg
        if record.levelname in self.COLORS:
            record.msg = colorstr(self.COLORS[record.levelname], message)
        try:
            return super().format(record)
        finally:
            record.msg = message



class MainOutputFilter(logging.Filter):
    """
    The main output's share of the staff's records: tagged ``[staff i]``, and only their warnings and errors for a
    staff who logs to their own file (see `staff_log_files`).
    """
    def filter(self, record: logging.LogRecord) -> bool:
        """
        Tag the record (``staff_tag``) and tell whether the main output shows it.

        Args:
            record (logging.LogRecord): The log record.

        Returns:
            bool: Whether to show it.
        """
        staff = current_staff()
        record.staff_tag = '' if staff is None else f'[staff {staff}] '
        return staff is None or staff not in _STAFF_LOG_HANDLERS or record.levelno >= logging.WARNING



class StaffFilter(logging.Filter):
    """Keep the records of one staff's calls."""
    def __init__(self, staff: int):
        """
        Keep the records of a staff's calls.

        Args:
            staff (int): The staff.
        """
        super().__init__()
        self.staff = staff

    def filter(self, record: logging.LogRecord) -> bool:
        """
        Whether the record comes from a call of the staff.

        Args:
            record (logging.LogRecord): The log record.

        Returns:
            bool: True for the staff's records.
        """
        return current_staff() == self.staff



def set_logging(name: str = LOGGING_NAME, verbose: bool = True, log_file: Optional[str] = None) -> None:
    """
    Configure the named logger with a colored console handler and an optional file handler, both the main output
    (see `MainOutputFilter`).

    Args:
        name (str, optional): Logger name. Defaults to LOGGING_NAME.
        verbose (bool, optional): Log at INFO (on rank -1/0) instead of ERROR. Defaults to True.
        log_file (Optional[str], optional): Path of a log file to append to as well. Defaults to None.
    """
    rank = int(os.getenv('RANK', -1))  # rank in world for Multi-GPU trainings
    level = logging.INFO if verbose and rank in {-1, 0} else logging.ERROR

    handlers = {
        name: {
            'class': 'logging.StreamHandler',
            'formatter': name,
            'filters': ['main_output'],
            'level': level
        }
    }

    if log_file:
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        handlers[f'{name}_file'] = {
            'class': 'logging.FileHandler',
            'formatter': name,
            'filters': ['main_output'],
            'level': level,
            'filename': log_file,
            'mode': 'a',
            'encoding': 'utf-8'
        }

    logging.config.dictConfig({
        'version': 1,
        'disable_existing_loggers': False,
        'formatters': {
            name: {
                '()': ColorFormatter,  # Use the custom formatter
                'format': '[%(asctime)s] [%(levelname)s] [%(name)s] %(staff_tag)s%(message)s'
            }
        },
        'filters': {
            'main_output': {'()': MainOutputFilter}
        },
        'handlers': handlers,
        'loggers': {
            name: {
                'level': level,
                'handlers': list(handlers.keys()),
                'propagate': False
            }
        }
    })
    

set_logging(LOGGING_NAME, verbose=VERBOSE)
LOGGER = logging.getLogger(LOGGING_NAME)



def current_staff() -> Optional[int]:
    """
    The staff whose call this thread runs.

    Returns:
        Optional[int]: The staff (see `staff_scope`); None outside a staff's call.
    """
    return getattr(_STAFF, 'index', None)



@contextmanager
def staff_scope(staff: int) -> Iterator[None]:
    """
    Log as a staff in this thread for a block: to their own file if they have one (see `staff_log_files`), and
    tagged ``[staff i]`` in the main output.

    Args:
        staff (int): The staff.

    Yields:
        None: Nothing.
    """
    _STAFF.index = staff
    try:
        yield
    finally:
        _STAFF.index = None



@contextmanager
def staff_log_files(paths: list[str], name: str = LOGGING_NAME) -> Iterator[None]:
    """
    Log each staff to their own file for a block: staff ``i``'s records (see `staff_scope`) are appended to
    ``paths[i]``, and the main output keeps only their warnings and errors. With no paths, staff log to the main
    output.

    Args:
        paths (list[str]): One log file per staff.
        name (str, optional): Logger name. Defaults to LOGGING_NAME.

    Yields:
        None: Nothing.
    """
    logger = logging.getLogger(name)
    handlers = {}
    try:
        for staff, path in enumerate(paths):
            os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
            handler = logging.FileHandler(path, mode='a', encoding='utf-8')
            handler.setFormatter(ColorFormatter('[%(asctime)s] [%(levelname)s] [%(name)s] %(message)s'))
            handler.addFilter(StaffFilter(staff))
            logger.addHandler(handler)
            handlers[staff] = handler
        _STAFF_LOG_HANDLERS.update(handlers)
        yield
    finally:
        for staff, handler in handlers.items():
            _STAFF_LOG_HANDLERS.pop(staff, None)
            logger.removeHandler(handler)
            handler.close()



def colorstr(*input: Any) -> str:
    """
    Wrap a string in ANSI color/style codes, e.g. ``colorstr('red', 'bold', 'text')``.
    With a single argument, 'blue' and 'bold' are applied.

    Args:
        *input (Any): Color/style names ('red', 'bright_blue', 'bold', 'underline', ...) followed by the value to color.

    Returns:
        str: The colored string, terminated by the reset code.
    """
    *args, string = input if len(input) > 1 else ('blue', 'bold', input[0])  # color arguments, string
    colors = {
        'black': '\033[30m',  # basic colors
        'red': '\033[31m',
        'green': '\033[32m',
        'yellow': '\033[33m',
        'blue': '\033[34m',
        'magenta': '\033[35m',
        'cyan': '\033[36m',
        'white': '\033[37m',
        'bright_black': '\033[90m',  # bright colors
        'bright_red': '\033[91m',
        'bright_green': '\033[92m',
        'bright_yellow': '\033[93m',
        'bright_blue': '\033[94m',
        'bright_magenta': '\033[95m',
        'bright_cyan': '\033[96m',
        'bright_white': '\033[97m',
        'end': '\033[0m',  # misc
        'bold': '\033[1m',
        'underline': '\033[4m'}
    return ''.join(colors[x] for x in args) + f'{string}' + colors['end']



def log(message: Any, level: str = 'info', color: bool = False) -> None:
    """
    Log a message through the package logger.

    Args:
        message (Any): Message to log.
        level (str, optional): 'warning', 'error', or anything else for INFO. Defaults to 'info'.
        color (bool, optional): Color INFO messages with ``colorstr``. Defaults to False.
    """
    if level.lower() == 'warning':
        LOGGER.warning(message)
    elif level.lower() == 'error':
        LOGGER.error(message)
    else:
        if color:
            LOGGER.info(colorstr(message))
        else:
            LOGGER.info(message)



class Information:
    """Attribute container that also supports ``obj[key]`` and ``key in obj``."""
    def __init__(self, **kwargs: Any):
        """
        Store the keyword arguments as attributes.

        Args:
            **kwargs (Any): Attribute names and values.
        """
        self.__dict__.update(kwargs)

    def __getitem__(self, key: str) -> Any:
        return self.__dict__[key]
    
    def update(self, **kwargs: Any) -> 'Information':
        """
        Set or overwrite attributes.

        Args:
            **kwargs (Any): Attribute names and values.

        Returns:
            Information: This object.
        """
        self.__dict__.update(kwargs)
        return self
    
    def __contains__(self, key: str) -> bool:
        return key in self.__dict__
