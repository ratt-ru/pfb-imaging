"""Exceptions reach the log file, not just the terminal (#348)."""

import logging
import os
import sys

import pytest
import ray
from rich.logging import RichHandler

from pfb_imaging.utils import logging as pfb_logging


@pytest.fixture
def logfile(tmp_path):
    """A log file on the app logger, detached again afterwards."""
    root = logging.getLogger("pfb")
    before = list(root.handlers)
    path = tmp_path / "run.log"
    pfb_logging.log_to_file(path)
    yield path
    for handler in root.handlers[:]:
        if handler not in before:
            handler.close()
            root.removeHandler(handler)


def test_component_log_filters_siblings_and_closes(tmp_path) -> None:
    manager = pfb_logging.LoggingManager("component_test")
    path = tmp_path / "imager.log"
    manager.log_to_file(path, component_name="imager")
    try:
        manager.get_logger("imager.pass1").info("selected line")
        manager.get_logger("imager2").info("sibling line")
        assert manager.get_log_files() == {"imager": str(path)}
    finally:
        manager.close_log_files()
    manager.get_logger("imager").info("after close")
    assert manager.get_log_files() == {}
    text = path.read_text()
    assert "selected line" in text and "sibling line" not in text and "after close" not in text


@ray.remote
def _fails_remotely():
    raise ValueError("raised inside a ray task")


def test_uncaught_exception_is_written_to_the_log_file(logfile):
    @pfb_logging.log_exceptions
    def entry():
        raise KeyError("not raised through error_and_raise")

    with pytest.raises(KeyError):
        entry()

    text = logfile.read_text()
    assert "entry failed" in text
    assert "Traceback" in text
    assert "not raised through error_and_raise" in text


def test_ray_task_failure_carries_the_remote_traceback_into_the_file(logfile):
    @pfb_logging.log_exceptions
    def entry():
        ray.get(_fails_remotely.remote())

    with pytest.raises(ValueError):
        entry()

    text = logfile.read_text()
    assert "raised inside a ray task" in text
    assert "_fails_remotely" in text  # the remote frame, not just the driver's


def test_nested_entry_points_log_the_exception_once(logfile):
    @pfb_logging.log_exceptions
    def inner():
        raise RuntimeError("boom")

    @pfb_logging.log_exceptions
    def outer():
        inner()

    with pytest.raises(RuntimeError):
        outer()

    assert logfile.read_text().count("RuntimeError: boom") == 1


def test_exception_record_is_kept_off_the_console():
    # the interpreter prints the traceback when it propagates; a second copy
    # from the console handler would be noise
    console = [h for h in logging.getLogger("pfb").handlers if isinstance(h, RichHandler)]
    assert console
    record = logging.LogRecord("pfb", logging.ERROR, __file__, 0, "x", None, None)
    assert console[0].filter(record)
    setattr(record, pfb_logging.FILE_ONLY, True)
    assert not console[0].filter(record)


def test_progress_telemetry_survives_the_console_markup():
    # the console handler renders Rich markup; without NO_MARKUP the bracketed
    # telemetry is parsed as a style tag and vanishes from the terminal
    log = pfb_logging.get_logger("TEST")
    line = "Gridded: 2 / 4 [pid 7 rss 3.68 GB (anon 2.51 shm 0.85) peak 5.40 GB]"
    with pfb_logging.rich_console.capture() as plain:
        log.info(line)
    with pfb_logging.rich_console.capture() as verbatim:
        log.info(line, extra=pfb_logging.NO_MARKUP)
    assert "[pid 7" not in plain.get()  # the failure mode this guards against
    assert "[pid 7 rss 3.68 GB (anon 2.51 shm 0.85) peak 5.40 GB]" in " ".join(verbatim.get().split())


def test_ray_worker_hook_quiets_meerkat_beams():
    # Ray forwards worker stdout to the driver; meerkat-beams' INFO lines were
    # printed once per pass-1 task
    from meerkat_beams import utils as mb_utils

    from pfb_imaging import setup_ray_worker

    before = mb_utils.CONSOLE.level
    try:
        setup_ray_worker()
        assert mb_utils.CONSOLE.level == logging.WARNING
    finally:
        mb_utils.set_console_logging_level(before)


def test_ray_worker_hook_reports_a_missing_tbb(monkeypatch):
    # the hook's logger sat at ERROR, so this warning was never shown
    from meerkat_beams import utils as mb_utils

    import pfb_imaging

    monkeypatch.setattr(pfb_imaging, "_default_threading_layer", lambda: "tbb")
    monkeypatch.setattr(pfb_imaging, "_load_tbb", lambda *a, **kw: None)
    monkeypatch.delenv("PFB_NUMBA_THREADING_LAYER", raising=False)
    monkeypatch.setenv("NUMBA_THREADING_LAYER", "default")
    before = mb_utils.CONSOLE.level
    try:
        with pfb_logging.rich_console.capture() as out:
            pfb_imaging.setup_ray_worker()
    finally:
        mb_utils.set_console_logging_level(before)
    assert "Could not initialise the TBB threading layer" in " ".join(out.get().split())
    assert os.environ["NUMBA_THREADING_LAYER"] == "threadsafe"


@pytest.mark.skipif(sys.platform != "linux", reason="macOS caps the soft limit at OPEN_MAX")
def test_raise_open_file_limit_reaches_the_hard_limit():
    import resource

    from pfb_imaging import raise_open_file_limit

    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    try:
        resource.setrlimit(resource.RLIMIT_NOFILE, (min(256, hard), hard))
        want = 2**20 if hard == resource.RLIM_INFINITY else min(hard, 2**20)
        assert raise_open_file_limit() == want == resource.getrlimit(resource.RLIMIT_NOFILE)[0]
    finally:
        resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))
