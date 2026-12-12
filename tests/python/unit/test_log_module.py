from concurrent.futures import ThreadPoolExecutor
from threading import Event

from astra import log


def test_last_error_is_thread_local():
    first_logged = Event()
    second_logged = Event()
    first_consumed = Event()

    def first_worker():
        log.error("first worker")
        first_logged.set()
        assert second_logged.wait(timeout=10)
        error = str(log.AstraError("first", append_log=True))
        cleared = str(log.AstraError("first cleared", append_log=True))
        first_consumed.set()
        return error, cleared

    def second_worker():
        assert first_logged.wait(timeout=10)
        before = str(log.AstraError("second before", append_log=True))
        log.error("second worker")
        second_logged.set()
        assert first_consumed.wait(timeout=10)
        error = str(log.AstraError("second", append_log=True))
        cleared = str(log.AstraError("second cleared", append_log=True))
        return before, error, cleared

    # Order the writes and reads so shared error state fails deterministically.
    with ThreadPoolExecutor(max_workers=2) as executor:
        first = executor.submit(first_worker)
        second = executor.submit(second_worker)
        assert first.result() == ("first: first worker", "first cleared")
        assert second.result() == ("second before", "second: second worker", "second cleared")
