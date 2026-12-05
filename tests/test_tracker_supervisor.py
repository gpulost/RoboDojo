"""Isolated CPU contract tests; target runtime selected via PYTHONPATH."""
import os
from pathlib import Path
import subprocess
import sys
import pytest

HERE=Path(__file__).parent / "fixtures" / "tracker_supervisor"

def execute(name, *, scenario=None):
    env=os.environ.copy()
    env['OPENBLAS_NUM_THREADS']='1'
    if scenario is not None:env['POC_SCENARIO']=scenario
    result=subprocess.run([sys.executable,str(HERE/name)],env=env,capture_output=True,text=True,timeout=20)
    assert result.returncode==0, result.stdout+'\n'+result.stderr
    return result.stdout

def test_inherited_tracker_and_separate_supervisor_owner():
    output=execute('two_owners.py')
    assert 'peer_survived True' in output and 'both_close_success True' in output

def test_tracker_identity_mismatch_never_kills_or_closes():
    output=execute('identity.py')
    assert 'mismatch_rejected=' in output and 'exact_owned_tracker_reaped= True' in output

def test_tracker_dies_after_prewarm_and_is_recreated():
    output=execute('tracker_dies.py')
    assert 'close success' in output

@pytest.mark.parametrize('scenario', ['start_raises','start_after_spawn','gated_exit'])
def test_start_failure_does_not_leave_owned_tracker(scenario):
    output=execute('startup_failure.py',scenario=scenario)
    assert 'owned_tracker_reaped True' in output
    if scenario=='start_after_spawn':assert 'partially_launched_child_reaped True' in output

def test_escaped_holder_fails_closed_and_is_bounded():
    output=execute('escaped_holder.py')
    assert 'fail_closed' in output and 'escaped_child_alive_after_failure True' in output
    assert 'fixture_child_cleanup_completed True' in output
