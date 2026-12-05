import os,subprocess,sys,tempfile,time
from multiprocessing import resource_tracker
import robodojo_runtime.worker_lifecycle as lifecycle
original=lifecycle.WorldLogGate.__init__
def replace(self,*a,**kw):
 t=resource_tracker._resource_tracker
 if t._fd is not None and t._pid is None:os.close(t._fd);t._fd=None
 original(self,*a,**kw)
lifecycle.WorldLogGate.__init__=replace

def worker(ch,cfg,n):
 fd=resource_tracker.getfd()
 p=subprocess.Popen([sys.executable,'-c','import time; time.sleep(5)'],pass_fds=(fd,),start_new_session=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
 open(cfg['pidfile'],'w').write(str(p.pid))
 ch.send((True,None))
 while True:
  method,*_=ch.recv();ch.send((True,method))
  if method=='close':return

if __name__=='__main__':
 with tempfile.TemporaryDirectory() as d:
  w=lifecycle.SharedWorker(worker,{'pidfile':d+'/escaped.pid','shared_world_log_monitor':{'directory':d},'shared_world_timeouts':{'startup':8,'close':8}},1)
  pid=int(open(d+'/escaped.pid').read());start=time.monotonic()
  try:w.close(False);print('unexpected clean success')
  except Exception as e:print('fail_closed',type(e).__name__,str(e),'elapsed_s',round(time.monotonic()-start,2))
  status=None
  while time.monotonic()-start<8:
   try:status=open(f'/proc/{pid}/stat').read().rsplit(')',1)[1].split()[0]
   except FileNotFoundError:status=None;break
   if status=='Z':break
   time.sleep(.2)
  assert status in (None,'Z'),f'escaped fixture process still running: {status}'
  print('escaped_child_no_longer_running',True,'state',status)
