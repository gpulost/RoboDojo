import os
import subprocess
import sys


def run(extra):
    env=os.environ.copy()
    env.pop('MALLOC_ARENA_MAX',None)
    env.pop('ROBODOJO_EXPECT_MALLOC_ARENA_MAX',None)
    env.update(extra)
    return subprocess.run([sys.executable,'-c',
        'from robodojo_runtime.arena_exec_audit import verify_exec_allocator; verify_exec_allocator("test")'],
        env=env,capture_output=True,text=True)


def test_default_and_exec_inheritance():
    assert run({}).returncode == 0
    assert run({'MALLOC_ARENA_MAX':'2','ROBODOJO_EXPECT_MALLOC_ARENA_MAX':'2'}).returncode == 0
    assert run({'MALLOC_ARENA_MAX':'3','ROBODOJO_EXPECT_MALLOC_ARENA_MAX':'2'}).returncode != 0


def test_late_set_is_rejected():
    env=os.environ.copy()
    env.pop('MALLOC_ARENA_MAX',None)
    env['ROBODOJO_EXPECT_MALLOC_ARENA_MAX']='2'
    command=('import os; os.environ["MALLOC_ARENA_MAX"]="2"; '
             'from robodojo_runtime.arena_exec_audit import verify_exec_allocator; verify_exec_allocator("test")')
    assert subprocess.run([sys.executable,'-c',command],env=env,capture_output=True).returncode != 0
