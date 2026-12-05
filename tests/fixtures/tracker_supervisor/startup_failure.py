import multiprocessing as mp, os,sys,tempfile,time
from multiprocessing import resource_tracker
import robodojo_runtime.worker_lifecycle as lifecycle

old_gate=lifecycle.WorldLogGate.__init__
scenario=os.environ['POC_SCENARIO']

def marked_gate(self,directory,*args,**kwargs):
 tr=resource_tracker._resource_tracker
 if tr._fd is not None and tr._pid is None:os.close(tr._fd);tr._fd=None
 resource_tracker.ensure_running();pid=tr._pid
 with open(f'/proc/{pid}/stat') as f: fields=f.read().rsplit(')',1)[1].split()
 assert int(fields[1])==os.getpid()
 with open(os.environ['POC_TRACKER_MARKER'],'w') as f:f.write(f'{pid} {fields[19]}')
 old_gate(self,directory,*args,**kwargs)
 if scenario in ('start_raises','start_after_spawn'):
  ctx=mp.get_context('spawn'); original_process=ctx.Process
  class CannotStart:
   def __init__(self,*args,**kwargs):self.real=original_process(*args,**kwargs)
   def __getattr__(self,name):return getattr(self.real,name)
   def start(self):
    if scenario=='start_after_spawn':
     self.real.start()
     pid=self.real.pid
     with open(f'/proc/{pid}/stat') as f: fields=f.read().rsplit(')',1)[1].split()
     with open(os.environ['POC_WORLD_MARKER'],'w') as f:f.write(f'{pid} {fields[19]}')
    raise OSError('injected spawn failure')
  ctx.Process=CannotStart

lifecycle.WorldLogGate.__init__=marked_gate
if scenario=='gated_exit':
 def exit_gated(*args):os._exit(7)
 lifecycle._start_live=exit_gated

def worker(ch,cfg,n): ch.send((True,None))

def identity(pid):
 try:
  with open(f'/proc/{pid}/stat') as f:return int(f.read().rsplit(')',1)[1].split()[19])
 except FileNotFoundError:return None

if __name__=='__main__':
 with tempfile.TemporaryDirectory() as d:
  os.environ['POC_TRACKER_MARKER']=d+'/tracker'
  os.environ['POC_WORLD_MARKER']=d+'/world'
  try:
   lifecycle.SharedWorker(worker,{'shared_world_log_monitor':{'directory':d},'shared_world_timeouts':{'startup':8,'close':3}},1)
  except Exception as e:
   print('expected_startup_failure',type(e).__name__,str(e),getattr(e,'robodojo_failure',None),flush=True)
  else:raise AssertionError('expected startup failure')
  pid,start=map(int,open(os.environ['POC_TRACKER_MARKER']).read().split());deadline=time.monotonic()+3
  while identity(pid)==start and time.monotonic()<deadline:time.sleep(.05)
  assert identity(pid)!=start, 'owned tracker process still present'
  print('owned_tracker_reaped',True,flush=True)
  if scenario=='start_after_spawn':
   world_pid,world_start=map(int,open(os.environ['POC_WORLD_MARKER']).read().split())
   assert identity(world_pid)!=world_start, 'partially launched child still present'
   print('partially_launched_child_reaped',True,flush=True)
