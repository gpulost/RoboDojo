"""Optional fail-closed proof of allocator environment at process exec."""
import logging
import os

logger = logging.getLogger(__name__)


def verify_exec_allocator(role):
    expected = os.environ.get('ROBODOJO_EXPECT_MALLOC_ARENA_MAX')
    if expected is None:
        return
    if not expected.isascii() or not expected.isdecimal() or int(expected) <= 0:
        raise ValueError('ROBODOJO_EXPECT_MALLOC_ARENA_MAX must be a positive integer')
    if os.environ.get('MALLOC_ARENA_MAX') != expected:
        raise RuntimeError(f'{role} has a mismatched current allocator environment')
    # /proc/self/environ represents the environment supplied at exec, whereas
    # os.environ may have been modified too late for libc's initialization.
    with open('/proc/self/environ','rb') as stream:
        entries = [item.split(b'=',1)[1] for item in stream.read().split(b'\0')
                   if item.startswith(b'MALLOC_ARENA_MAX=')]
    if entries != [expected.encode('ascii')]:
        raise RuntimeError(f'{role} allocator setting was not present at exec')
    logger.warning('RoboDojo allocator exec verified role=%s pid=%s MALLOC_ARENA_MAX=%s',
                   role,os.getpid(),expected)
