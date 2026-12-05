import os,time
from multiprocessing import resource_tracker
from robodojo_runtime.worker_lifecycle import _owned_tracker_identity,_detach_owned_tracker,_finish_owned_tracker
resource_tracker.ensure_running();p,s,fd=_owned_tracker_identity();assert p==resource_tracker._resource_tracker._pid
try:_detach_owned_tracker((p,s+1,fd))
except RuntimeError as e:print('mismatch_rejected=',str(e))
else:raise AssertionError('mismatched identity accepted')
os.fstat(fd);os.kill(p,0)
pidfd=_detach_owned_tracker((p,s,fd))
_finish_owned_tracker((p,s,fd),pidfd)
print('exact_owned_tracker_reaped=',not os.path.exists(f"/proc/{p}"))
