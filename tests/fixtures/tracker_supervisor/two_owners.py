import multiprocessing as mp, os, tempfile, pathlib
from multiprocessing import resource_tracker
import robodojo_runtime.worker_lifecycle as lifecycle

original=lifecycle.WorldLogGate.__init__
def init_replace(self,directory,*args,**kwargs):
 if pathlib.Path(directory).name=='lost':
  tracker=resource_tracker._resource_tracker
  if tracker._fd is not None and tracker._pid is None:
   os.close(tracker._fd);tracker._fd=None
 return original(self,directory,*args,**kwargs)
lifecycle.WorldLogGate.__init__=init_replace

def worker(ch,cfg,n):
 ch.send((True,None))
 while True:
  method,*_=ch.recv(); ch.send((True,method))
  if method=='close':return

def cfg(path): return {'shared_world_log_monitor':{'directory':path},'shared_world_timeouts':{'startup':8,'call':8,'close':8}}

if __name__=='__main__':
 resource_tracker.ensure_running(); parent_pid=resource_tracker._resource_tracker._pid
 with tempfile.TemporaryDirectory() as d:
  p=pathlib.Path(d);(p/'normal').mkdir();(p/'lost').mkdir()
  a=lifecycle.SharedWorker(worker,cfg(str(p/'normal')),1)
  b=lifecycle.SharedWorker(worker,cfg(str(p/'lost')),1)
  assert a.call('step')=='step' and b.call('step')=='step'
  b.close(False)
  assert a.call('step')=='step'
  os.kill(parent_pid,0)
  sem=mp.get_context('spawn').Semaphore(1);sem.acquire();sem.release()
  a.close(False)
  os.kill(parent_pid,0)
  print('python',__import__('sys').version.split()[0],'parent_tracker_alive',parent_pid,'peer_survived',True,'both_close_success',True)
