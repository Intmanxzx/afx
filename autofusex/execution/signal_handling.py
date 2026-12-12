"""Shared signal handlers for worker processes."""
import signal


def install_sigterm_keyboard_interrupt():
    """Install the worker SIGTERM policy and return the previous handler."""
    previous = signal.getsignal(signal.SIGTERM)

    def interrupt(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    return previous


def restore_sigterm_handler(previous):
    signal.signal(signal.SIGTERM, previous)
