"""Configure Rich console output and file logging for pfb-imaging.

Use :func:`get_logger` for a named logger and :func:`log_to_file` to
append records from the application to a file. Pass ``extra=NO_MARKUP``
for messages whose square brackets should appear literally on the console.
"""

import functools
import logging
import shutil
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Type, TypeVar, Union

from rich.console import Console
from rich.logging import RichHandler
from rich.panel import Panel
from rich.table import Column, Table
from rich.text import Text
from rich.traceback import install as install_rich_traceback

rich_console = Console()

install_rich_traceback(console=rich_console, show_locals=False)

# A record carrying this attribute goes to the log files only. Used for
# tracebacks the interpreter is about to print to the terminal anyway.
FILE_ONLY = "file_only"


# The console handler renders Rich markup, so a message with literal square
# brackets -- the progress telemetry, `[pid ... peak ... GB]` -- loses them as an
# unknown style tag. Pass this as `extra=` to print such a message verbatim.
NO_MARKUP = {"markup": False}


def _not_file_only(record: logging.LogRecord) -> bool:
    return not getattr(record, FILE_ONLY, False)


class PFBLogger(logging.Logger):
    """
    Enhanced logger class that provides pyscilog-compatible interface
    with Rich formatting capabilities.
    """

    def error_and_raise(self, message: str, exception_type: Type[Exception] = Exception, *args, **kwargs) -> None:
        """
        Log an error message and raise an exception.

        This provides compatibility with pyscilog's error_and_raise method.

        Args:
            message: The error message to log and include in the exception
            exception_type: The type of exception to raise (default: Exception)
            *args: Additional arguments for the logger
            **kwargs: Additional keyword arguments for the logger
        """

        bold_message = f"[bold red]{message}[/bold red]"
        self.error(bold_message, *args, **kwargs)

        raise exception_type(message)

    def log_options_dict(self, options: Dict[str, Any], title: str = "Options") -> None:
        """
        Log a dictionary of options in a formatted way.

        Args:
            options: Dictionary of options to log
            title: Title for the options section
        """
        log_options_dict(self, options, title)


# Any logger created hereafter will be an instance of PFBLogger.
logging.setLoggerClass(PFBLogger)


class LoggingManager:
    """Manage the application logger and its output handlers.

    Args:
        app_name: Name of the application logger and prefix for its children.
        log_level: Initial threshold for console output.
    """

    def __init__(self, app_name: str, log_level: Union[str, int] = logging.INFO) -> None:
        """
        Initialize the logging system.

        Args:
            app_name: Name of the application
            log_level: Logging level of the default console handler.
        """
        self._app_name = app_name
        self._loggers: Dict[str, PFBLogger] = {}
        self._log_files: Dict[str, str] = {}
        self._console = rich_console
        self._root_logger = logging.getLogger(self._app_name)

        # Set up the root logger - this should always be set to DEBUG level to ensure that all
        # log messages are dispatched to the relevant handlers.
        self._root_logger.setLevel(logging.DEBUG)

        # Remove existing handlers to avoid duplicates
        for handler in self._root_logger.handlers:
            self._root_logger.removeHandler(handler)

        # Create console handler with Rich formatting. The RichHandler has limited configuration
        # options. If needed, it is possible to subclass it and modify its methods.
        console_handler = RichHandler(
            console=self._console,
            show_time=False,
            show_level=False,
            show_path=False,
            rich_tracebacks=True,
            tracebacks_show_locals=True,
            markup=True,
        )
        console_handler.setLevel(log_level)

        formatter = logging.Formatter(
            fmt="%(asctime)s - %(name)-15s - %(levelname)-8s - %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
        )
        console_handler.setFormatter(formatter)
        console_handler.addFilter(_not_file_only)

        self._root_logger.addHandler(console_handler)

        # Prevent propagation from the application logger into the Python root logger i.e.
        # the application logger is the final authority.
        self._root_logger.propagate = False

    def get_logger(self, component_name: str) -> PFBLogger:
        """
        Get a logger for a specific component.

        Args:
            component_name: Name of the component

        Returns:
            PFBLogger instance
        """
        if component_name not in self._loggers:
            self._loggers[component_name] = logging.getLogger(name=f"{self._app_name}.{component_name}")

        return self._loggers[component_name]

    def log_to_file(self, filename: Union[str, Path], component_name: Optional[str] = None) -> None:
        """
        Add file logging to the specified file.

        Args:
            filename: Path to the log file
            component_name: Restrict output to this logger and its children.
        """
        filename = Path(filename)

        # Create directory if it doesn't exist
        filename.parent.mkdir(parents=True, exist_ok=True)

        # Create file handler
        file_handler = logging.FileHandler(filename, mode="a")
        file_handler.setLevel(logging.DEBUG)  # File gets all messages

        # File formatter (more detailed than console)
        file_formatter = logging.Formatter(
            fmt="%(asctime)s - %(name)-15s - %(levelname)-8s - %(funcName)s:%(lineno)d - %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        file_handler.setFormatter(file_formatter)

        # Keep every handler on the application logger so close_log_files
        # can detach it. A named filter includes the component's children.
        logger = self._root_logger
        if component_name:
            logger = self.get_logger(component_name)
            file_handler.addFilter(logging.Filter(logger.name))
        self._root_logger.addHandler(file_handler)
        self._log_files[component_name or "root"] = str(filename)
        logger.info(f"Logging to file: {filename}")

    def set_log_level(self, level: Union[str, int]) -> None:
        """Set the threshold on the application logger and its stream handlers.

        Args:
            level: Integer level or standard logging level name.
        """
        if isinstance(level, str):
            level = getattr(logging, level.upper())

        self._root_logger.setLevel(level)  # Should the application logger ever change level?

        # Update all handlers which are not instances of logging.FileHandler.
        for handler in self._root_logger.handlers:
            if isinstance(handler, logging.StreamHandler) and not isinstance(handler, logging.FileHandler):
                handler.setLevel(level)

    def get_log_files(self) -> Dict[str, str]:
        """Return a copy of the most recently registered log paths.

        Returns:
            A mapping from logger keys to filenames. The application logger
            uses the key ``root``. Adding another file for a key updates this
            mapping while the earlier handler stays active.
        """
        return self._log_files.copy()

    def close_log_files(self) -> None:
        """Close file handlers on the application logger and clear the log path mapping."""
        for handler in self._root_logger.handlers[:]:
            if isinstance(handler, logging.FileHandler):
                handler.close()
                self._root_logger.removeHandler(handler)

        # Clear file references
        self._log_files.clear()


# Global manager instance
_logging_manager = LoggingManager("pfb")


def _not_bds_only_warning(record: logging.LogRecord) -> bool:
    return not record.getMessage().startswith("BeamWizard constructed without an image")


# imager and degrid build every BeamWizard without an image on purpose (they
# pass explicit l/m/times/freq), so meerkat-beams' BDS-only warning is noise --
# once per wizard per Ray worker/Serve replica. Filtered at import because the
# replicas never run the driver's logging setup.
logging.getLogger("meerkat_beams").addFilter(_not_bds_only_warning)


def get_logger(component_name: str) -> PFBLogger:
    """
    Get a logger for a specific component.

    Args:
        component_name: Name of the component

    Returns:
        PFBLogger instance
    """
    return _logging_manager.get_logger(component_name)


def log_to_file(filename: Union[str, Path], component_name: Optional[str] = None) -> None:
    """
    Add file logging to the specified file.

    Args:
        filename: Path to the log file
        component_name: Restrict output to this logger and its children.
    """
    _logging_manager.log_to_file(filename, component_name)


def set_log_level(level: Union[str, int]) -> None:
    """Set the threshold on the application logger and its stream handlers.

    Args:
        level: Integer level or standard logging level name.
    """
    _logging_manager.set_log_level(level)


def get_log_files() -> Dict[str, str]:
    """Return the latest file path registered for each logger key.

    Returns:
        A copy of the application's log file mapping, keyed by ``root``
        for application-wide logging.
    """
    return _logging_manager.get_log_files()


def close_log_files() -> None:
    """Close application log files and clear their registered paths."""
    _logging_manager.close_log_files()


F = TypeVar("F", bound=Callable[..., Any])


def log_exceptions(func: F) -> F:
    """Write any exception escaping ``func`` to the log files, then re-raise it.

    Without this an exception that is not raised through ``error_and_raise`` --
    one from xarray, zarr or ducc, or a Ray task failure re-raised by
    ``ray.get`` -- reaches only the terminal, and the log file just stops
    (#348). The record is file-only because the interpreter prints the
    traceback to the terminal when the exception propagates. A ``RayTaskError``
    carries the remote traceback in its message, so that lands in the file too.

    Args:
        func (collections.abc.Callable): A front-end entry point that calls ``log_to_file``.

    Returns:
        collections.abc.Callable: The wrapped function with the same signature.
    """

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except Exception as e:
            # an entry point called from another one logs the exception once
            if not getattr(e, "_pfb_logged", False):
                _logging_manager._root_logger.error(f"{func.__name__} failed", exc_info=e, extra={FILE_ONLY: True})
                try:
                    e._pfb_logged = True
                except AttributeError:  # exception types with __slots__
                    pass
            raise

    return wrapper  # type: ignore[return-value]


def log_options_dict(logger: PFBLogger, options: Dict[str, Any], title: str = "Options") -> None:
    """
    Log a dictionary of options in a formatted way.

    Args:
        logger: PFBLogger instance to use for logging
        options: Dictionary of options to log
        title: Title for the options section
    """
    terminal_width = shutil.get_terminal_size().columns
    panel_width = terminal_width - 2

    name_col = Column(justify="left", overflow="fold")
    spacer_col = Column(justify="center", overflow="fold")
    val_col = Column(justify="left", overflow="fold")

    options_table = Table.grid(name_col, spacer_col, val_col, expand=True)

    for key, value in options.items():
        options_table.add_row(f"[green]{key}[/green]", "|", f"[white]{value}[/white]")

    # We cannot log the table neatly, so instead we use console's print command directly
    # and capture the output so we can add an unformatted version to the log.
    with rich_console.capture() as capture:
        rich_console.print(Panel(options_table, style="cyan", title=f"[cyan]{title}[/cyan]", width=panel_width))

    str_output = Text.from_ansi(capture.get())
    rich_console.print(str_output.markup)  # Display in terminal.
    logger.debug(f"\n{str_output}")  # Print to log - will display twice if log level is DEBUG.
