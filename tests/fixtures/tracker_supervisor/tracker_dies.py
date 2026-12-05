import os,signal,tempfile
from multiprocessing import resource_tracker
import robodojo_runtime.worker_lifecycle as lifecycle
original_gate=lifecycle.WorldLogGate.__init__
original_identity=lifecycle._owned_tracker_identity
_count=0

def replace_inherited(self,*a,**kw):
 tr=resource_tracker._resource_tracker
 if tr._fd is not None and tr._pid is None:os.close(tr._fd);tr._fd=None
 original_gate(self,*a,**kw)

def kill_own_once():
 global _count
 value=original_identity();_count+=1
 if _count==1 and value:
  pid,start,fd=value
  assert int(open(f'/proc/{pid}/stat').read().rsplit(')',1)[1].split()[1])==os.getpid()
  os.kill(pid,signal.SIGKILL);os.waitpid(pid,0)
 return value
lifecycle.WorldLogGate.__init__=replace_inherited
lifecycle._owned_tracker_identity=kill_own_once

def worker(ch,cfg,n):
 ch.send((True,None))
 while True:
  method,*_=ch.recv();ch.send((True,method))
  if method=='close':return

if __name__=='__main__':
 with tempfile.TemporaryDirectory() as d:
  w=lifecycle.SharedWorker(worker,{'shared_world_log_monitor':{'directory':d},'shared_world_timeouts':{'startup':8,'call':8,'close':8}},1)
  print('step',w.call('step'))
  try:w.close(False);print('close success')
  except Exception as e:print('close failed',type(e).__name__,str(e),getattr(e,'robodojo_failure',None))
