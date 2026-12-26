"""Accept guard for the asyncio proactor listener on Windows (fork addition).

Problem. On Windows the proactor event loop (CPython 3.12.9 and 3.13) starts a listener with
BaseProactorEventLoop._start_serving. Its accept closure catches OSError from the accept future,
reports "Accept failed on a socket" and closes the listening socket. A client that resets its
connection before AcceptEx completes makes the future fail with WinError 64 (ERROR_NETNAME_DELETED).
The stock code then closes the listener and the process keeps running with no listener:
a shared server that looks alive and answers nobody.

Fix.
- WinError 64, ConnectionResetError and ConnectionAbortedError are retried: accept is armed again on
  the same listener after RETRY_DELAY seconds, so the stock closure never sees them.
- Retries count as consecutive failures of one accept chain. Failures 1 to 199 are retried; the
  failure that reaches MAX_CONSECUTIVE_FAILURES (200) is handed to the stock closure. A chain ends
  at its first accepted connection, so every new accept starts counting from zero.
- Any other OSError is handed to the stock closure unchanged.
- In both cases where an OSError reaches the stock closure, the guard first writes one ERROR line to
  the logger 'vecgrep.accept_guard' that names the error and says the listener is closed. The stock
  closure closes the listener right after it. Non-OSError exceptions pass through without a line.

It changes nothing until install() runs; vecgrep.server calls it before it starts the shared
HTTP server. The selftest (python -m vecgrep.accept_guard --selftest) opens no listening socket and starts no process; the event loop's own self-pipe is the only socket
it uses.
"""

import asyncio
import logging
import sys

GUARD_VERSION = 'vecgrep-accept-guard-2'
RETRY_DELAY = 0.05
MAX_CONSECUTIVE_FAILURES = 200
RETRYABLE_WINERRORS = frozenset({64})  # ERROR_NETNAME_DELETED
LOG = logging.getLogger('vecgrep.accept_guard')


def is_retryable(exc):
    if isinstance(exc, (ConnectionResetError, ConnectionAbortedError)):
        return True
    return getattr(exc, 'winerror', None) in RETRYABLE_WINERRORS


def _describe(exc):
    winerror = getattr(exc, 'winerror', None)
    if winerror is not None:
        return 'WinError %s (%s: %s)' % (winerror, type(exc).__name__, exc)
    return '%s: %s' % (type(exc).__name__, exc)


def guard_accept(loop, issue, listener, retry_delay=RETRY_DELAY,
                 max_consecutive=MAX_CONSECUTIVE_FAILURES):
    """Return a future like issue(listener) that re-arms accept on retryable errors."""
    outer = loop.create_future()
    current = [None]
    failures = [0]  # consecutive retryable failures of this accept chain

    def arm():
        if outer.done():
            return
        if listener.fileno() == -1:
            outer.cancel()
            return
        try:
            inner = issue(listener)
        except Exception as exc:  # synchronous failure while arming
            fail(exc)
            return
        current[0] = inner
        inner.add_done_callback(on_inner)

    def hand_to_stock(exc, why):
        LOG.error('accept failed with %s; %s; the listener is closed by the asyncio stock path',
                  _describe(exc), why)
        outer.set_exception(exc)

    def fail(exc):
        if outer.done():
            return
        if not is_retryable(exc):
            if isinstance(exc, OSError):
                hand_to_stock(exc, 'not a retryable error')
            else:
                outer.set_exception(exc)
            return
        failures[0] += 1
        if failures[0] >= max_consecutive:
            hand_to_stock(exc, 'retry cap reached after %d consecutive failures' % failures[0])
            return
        loop.call_later(retry_delay, arm)

    def on_inner(inner):
        if outer.done():
            return
        if inner.cancelled():
            outer.cancel()
            return
        exc = inner.exception()
        if exc is None:
            failures[0] = 0  # an accepted connection resets the count
            outer.set_result(inner.result())
        else:
            fail(exc)

    def on_outer(fut):
        inner = current[0]
        if fut.cancelled() and inner is not None and not inner.done():
            inner.cancel()

    outer.add_done_callback(on_outer)
    arm()
    return outer


def _accept_method(orig_accept):
    def accept(self, listener):
        return guard_accept(self._loop, lambda sock: orig_accept(self, sock), listener)

    accept.vecgrep_accept_guard = GUARD_VERSION
    return accept


def install(proactor_cls=None):
    """Wrap IocpProactor.accept once. Returns a status string."""
    if proactor_cls is None:
        import asyncio.windows_events as windows_events
        proactor_cls = windows_events.IocpProactor
    current = proactor_cls.__dict__.get('accept')
    marker = getattr(current, 'vecgrep_accept_guard', None)
    if marker is not None:
        return 'already installed: ' + marker
    proactor_cls.accept = _accept_method(proactor_cls.accept)
    return 'installed: ' + GUARD_VERSION


def install_for_platform():
    if sys.platform != 'win32':
        return 'skipped: not win32'
    return install()


# ---------------------------------------------------------------- selftest

class _FakeListener:
    def __init__(self):
        self._fd = 7

    def fileno(self):
        return self._fd

    def close(self):
        self._fd = -1


class _WinError(OSError):
    """OSError carrying a winerror value, as the IOCP accept failure does."""

    def __init__(self, code):
        super().__init__(22, 'fake accept failure')
        self._code = code

    @property
    def winerror(self):
        return self._code


class _FakeIssue:
    """Each call returns a future; the next scripted outcome decides how it ends."""

    def __init__(self, loop, outcomes):
        self.loop = loop
        self.outcomes = list(outcomes)
        self.calls = 0
        self.futures = []

    def __call__(self, listener):
        self.calls += 1
        fut = self.loop.create_future()
        self.futures.append(fut)
        kind, value = self.outcomes.pop(0) if self.outcomes else ('pending', None)
        if kind == 'value':
            self.loop.call_soon(fut.set_result, value)
        elif kind == 'error':
            self.loop.call_soon(fut.set_exception, value)
        elif kind == 'cancel':
            self.loop.call_soon(fut.cancel)
        return fut


class _Capture(logging.Handler):
    """Collects the records of LOG during the selftest; the cases read the ERROR lines from it."""

    def __init__(self):
        super().__init__(level=logging.ERROR)
        self.records = []

    def emit(self, record):
        self.records.append(record)

    def error_lines(self):
        return [r.getMessage() for r in self.records if r.levelno == logging.ERROR]


CAPTURE = _Capture()


def _expect(cond, msg):
    if not cond:
        raise AssertionError(msg)


async def _case_winerror64_retried(loop):
    listener = _FakeListener()
    issue = _FakeIssue(loop, [('error', _WinError(64)), ('value', 'conn-2')])
    outer = guard_accept(loop, issue, listener, retry_delay=0.001)
    result = await asyncio.wait_for(outer, 2)
    _expect(result == 'conn-2', 'result %r' % (result,))
    _expect(issue.calls == 2, 'calls %d' % issue.calls)
    _expect(listener.fileno() != -1, 'listener closed')
    _expect(CAPTURE.error_lines() == [], 'unexpected ERROR lines %r' % (CAPTURE.error_lines(),))


async def _case_reset_and_abort_retried(loop):
    listener = _FakeListener()
    issue = _FakeIssue(loop, [('error', ConnectionResetError('reset')),
                              ('error', ConnectionAbortedError('abort')),
                              ('value', 'conn-3')])
    outer = guard_accept(loop, issue, listener, retry_delay=0.001)
    result = await asyncio.wait_for(outer, 2)
    _expect(result == 'conn-3', 'result %r' % (result,))
    _expect(issue.calls == 3, 'calls %d' % issue.calls)
    _expect(listener.fileno() != -1, 'listener closed')
    _expect(CAPTURE.error_lines() == [], 'unexpected ERROR lines %r' % (CAPTURE.error_lines(),))


async def _case_other_oserror_logs_once(loop):
    listener = _FakeListener()
    err = _WinError(10038)  # WSAENOTSOCK, not retryable
    issue = _FakeIssue(loop, [('error', err)])
    outer = guard_accept(loop, issue, listener, retry_delay=0.001)
    try:
        await asyncio.wait_for(outer, 2)
    except _WinError as caught:
        _expect(caught is err, 'different exception object')
    else:
        raise AssertionError('non-retryable error was swallowed')
    _expect(issue.calls == 1, 'retried a non-retryable error, calls %d' % issue.calls)
    lines = CAPTURE.error_lines()
    _expect(len(lines) == 1, 'ERROR lines %r' % (lines,))
    _expect('WinError 10038' in lines[0] and 'listener is closed' in lines[0],
            'ERROR line %r' % (lines[0],))
    _expect(listener.fileno() != -1, 'guard closed the listener itself')


async def _case_non_oserror_passes_silently(loop):
    listener = _FakeListener()
    err = RuntimeError('not an OSError')
    issue = _FakeIssue(loop, [('error', err)])
    outer = guard_accept(loop, issue, listener, retry_delay=0.001)
    try:
        await asyncio.wait_for(outer, 2)
    except RuntimeError as caught:
        _expect(caught is err, 'different exception object')
    else:
        raise AssertionError('RuntimeError was swallowed')
    _expect(issue.calls == 1, 'calls %d' % issue.calls)
    _expect(CAPTURE.error_lines() == [], 'unexpected ERROR lines %r' % (CAPTURE.error_lines(),))


async def _case_cap_closes_at_200(loop):
    listener = _FakeListener()
    outcomes = [('error', _WinError(64)) for _ in range(MAX_CONSECUTIVE_FAILURES)]
    outcomes.append(('value', 'never'))
    issue = _FakeIssue(loop, outcomes)
    outer = guard_accept(loop, issue, listener, retry_delay=0.0)
    try:
        await asyncio.wait_for(outer, 5)
    except _WinError:
        pass
    else:
        raise AssertionError('the cap did not stop the retries')
    _expect(issue.calls == MAX_CONSECUTIVE_FAILURES, 'calls %d' % issue.calls)
    lines = CAPTURE.error_lines()
    _expect(len(lines) == 1, 'ERROR lines %r' % (lines,))
    _expect('retry cap reached after 200 consecutive failures' in lines[0]
            and 'listener is closed' in lines[0], 'ERROR line %r' % (lines[0],))
    _expect(listener.fileno() != -1, 'guard closed the listener itself')


async def _case_below_cap_recovers(loop):
    listener = _FakeListener()
    outcomes = [('error', _WinError(64)) for _ in range(MAX_CONSECUTIVE_FAILURES - 1)]
    outcomes.append(('value', 'conn-5'))
    issue = _FakeIssue(loop, outcomes)
    outer = guard_accept(loop, issue, listener, retry_delay=0.0)
    result = await asyncio.wait_for(outer, 5)
    _expect(result == 'conn-5', 'result %r' % (result,))
    _expect(issue.calls == MAX_CONSECUTIVE_FAILURES, 'calls %d' % issue.calls)
    _expect(CAPTURE.error_lines() == [], 'unexpected ERROR lines %r' % (CAPTURE.error_lines(),))


async def _case_reset_after_accepted_connection(loop):
    # Two accept chains on one listener: 199 consecutive failures each, each ended by an accepted
    # connection. The second chain must not inherit the count of the first.
    listener = _FakeListener()
    for label in ('first', 'second'):
        outcomes = [('error', _WinError(64)) for _ in range(MAX_CONSECUTIVE_FAILURES - 1)]
        outcomes.append(('value', 'conn-' + label))
        issue = _FakeIssue(loop, outcomes)
        outer = guard_accept(loop, issue, listener, retry_delay=0.0)
        result = await asyncio.wait_for(outer, 5)
        _expect(result == 'conn-' + label, 'result %r' % (result,))
        _expect(issue.calls == MAX_CONSECUTIVE_FAILURES, '%s calls %d' % (label, issue.calls))
    _expect(CAPTURE.error_lines() == [], 'unexpected ERROR lines %r' % (CAPTURE.error_lines(),))


async def _case_outer_cancel_cancels_inner(loop):
    listener = _FakeListener()
    issue = _FakeIssue(loop, [])  # pending forever
    outer = guard_accept(loop, issue, listener, retry_delay=0.001)
    await asyncio.sleep(0.01)
    outer.cancel()
    await asyncio.sleep(0.01)
    _expect(issue.calls == 1, 'calls %d' % issue.calls)
    _expect(issue.futures[0].cancelled(), 'inner future not cancelled')


async def _case_inner_cancel_cancels_outer(loop):
    listener = _FakeListener()
    issue = _FakeIssue(loop, [('cancel', None)])
    outer = guard_accept(loop, issue, listener, retry_delay=0.001)
    await asyncio.sleep(0.01)
    _expect(outer.cancelled(), 'outer not cancelled')
    _expect(issue.calls == 1, 'calls %d' % issue.calls)


async def _case_listener_closed_during_retry(loop):
    listener = _FakeListener()
    issue = _FakeIssue(loop, [('error', _WinError(64))])
    outer = guard_accept(loop, issue, listener, retry_delay=0.05)
    await asyncio.sleep(0.01)  # first error seen, retry scheduled
    listener.close()
    await asyncio.sleep(0.1)
    _expect(outer.cancelled(), 'outer not cancelled after listener close')
    _expect(issue.calls == 1, 'accept re-armed on a closed listener, calls %d' % issue.calls)


async def _case_stock_closure_keeps_listener(loop):
    # Feeds the guarded future to a closure shaped like the stock _start_serving loop.
    listener = _FakeListener()
    issue = _FakeIssue(loop, [('error', _WinError(64)), ('value', 'conn-4')])
    seen = []

    def stock_loop(f):
        try:
            seen.append(f.result())
        except OSError:
            listener.close()  # the stock code closes the listener here
            seen.append('closed')

    outer = guard_accept(loop, issue, listener, retry_delay=0.001)
    outer.add_done_callback(stock_loop)
    await asyncio.sleep(0.05)
    _expect(seen == ['conn-4'], 'stock closure saw %r' % (seen,))
    _expect(listener.fileno() != -1, 'stock closure closed the listener')


async def _case_install_on_real_class(loop):
    if sys.platform != 'win32':
        return  # nothing to install on this platform; the case passes
    import asyncio.windows_events as windows_events
    proactor_cls = windows_events.IocpProactor
    status = install(proactor_cls)
    _expect(status == 'installed: ' + GUARD_VERSION, 'install status %r' % (status,))
    _expect(getattr(proactor_cls.accept, 'vecgrep_accept_guard', None) == GUARD_VERSION,
            'marker missing after install')
    again = install(proactor_cls)
    _expect(again == 'already installed: ' + GUARD_VERSION, 'second install status %r' % (again,))


SELFTEST_CASES = [
    ('winerror64_retried', _case_winerror64_retried),
    ('reset_and_abort_retried', _case_reset_and_abort_retried),
    ('other_oserror_logs_once', _case_other_oserror_logs_once),
    ('non_oserror_passes_silently', _case_non_oserror_passes_silently),
    ('cap_closes_at_200', _case_cap_closes_at_200),
    ('below_cap_recovers', _case_below_cap_recovers),
    ('reset_after_accepted_connection', _case_reset_after_accepted_connection),
    ('outer_cancel_cancels_inner', _case_outer_cancel_cancels_inner),
    ('inner_cancel_cancels_outer', _case_inner_cancel_cancels_outer),
    ('listener_closed_during_retry', _case_listener_closed_during_retry),
    ('stock_closure_keeps_listener', _case_stock_closure_keeps_listener),
    ('install_on_real_class', _case_install_on_real_class),
]


def selftest():
    passed = 0
    LOG.addHandler(CAPTURE)
    saved_propagate = LOG.propagate
    LOG.propagate = False
    try:
        for name, case in SELFTEST_CASES:
            CAPTURE.records.clear()
            loop = asyncio.new_event_loop()
            try:
                loop.run_until_complete(case(loop))
                passed += 1
                print('PASS %s' % name)
            except Exception as exc:
                print('FAIL %s: %r' % (name, exc))
            finally:
                loop.close()
    finally:
        LOG.removeHandler(CAPTURE)
        LOG.propagate = saved_propagate
    total = len(SELFTEST_CASES)
    print('SELFTEST %s: %d of %d passed (%s)' % (
        'PASS' if passed == total else 'FAIL', passed, total, GUARD_VERSION))
    return 0 if passed == total else 1


if __name__ == '__main__':
    if '--selftest' in sys.argv[1:]:
        sys.exit(selftest())
    print(install_for_platform())
