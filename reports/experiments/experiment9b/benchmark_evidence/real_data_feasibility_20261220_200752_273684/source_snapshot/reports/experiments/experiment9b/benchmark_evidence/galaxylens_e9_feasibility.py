import ctypes,ctypes.wintypes as wt,os,time,random,threading,subprocess,json,statistics
import numpy as np,torch
from PIL import Image
from torch.utils.data import Dataset,DataLoader
from galaxylens.transforms import build_transform
from galaxylens.model import ARCHITECTURES
OUT=os.path.join(os.environ['TEMP'],'galaxylens_e9_feasibility_results.json')
class Synth(Dataset):
 def __init__(self):
  self.image=np.random.default_rng(77).integers(0,256,(256,256,3),dtype=np.uint8)
  self.transform=build_transform(training=True,quality_augmentation=True)
 def __len__(self): return 4096
 def __getitem__(self,i): return self.transform(Image.fromarray(self.image.copy())),int(i%10)
class Mem(ctypes.Structure):
 _fields_=[('dwLength',wt.DWORD),('dwMemoryLoad',wt.DWORD),('ullTotalPhys',ctypes.c_ulonglong),('ullAvailPhys',ctypes.c_ulonglong),('ullTotalPageFile',ctypes.c_ulonglong),('ullAvailPageFile',ctypes.c_ulonglong),('ullTotalVirtual',ctypes.c_ulonglong),('ullAvailVirtual',ctypes.c_ulonglong),('ullAvailExtendedVirtual',ctypes.c_ulonglong)]
class PMC(ctypes.Structure):
 _fields_=[('cb',wt.DWORD),('PageFaultCount',wt.DWORD)]+[(n,ctypes.c_size_t) for n in ('PeakWorkingSetSize','WorkingSetSize','QuotaPeakPagedPoolUsage','QuotaPagedPoolUsage','QuotaPeakNonPagedPoolUsage','QuotaNonPagedPoolUsage','PagefileUsage','PeakPagefileUsage')]
k=ctypes.windll.kernel32; ps=ctypes.windll.psapi
k.OpenProcess.argtypes=[wt.DWORD,wt.BOOL,wt.DWORD];k.OpenProcess.restype=wt.HANDLE;k.CloseHandle.argtypes=[wt.HANDLE];ps.GetProcessMemoryInfo.argtypes=[wt.HANDLE,ctypes.POINTER(PMC),wt.DWORD]
def memory(pid):
 h=k.OpenProcess(0x1000|0x10,False,pid)
 if not h:return None
 c=PMC();c.cb=ctypes.sizeof(c)
 try:return c.WorkingSetSize if ps.GetProcessMemoryInfo(h,ctypes.byref(c),c.cb) else None
 finally:k.CloseHandle(h)
def system():
 m=Mem();m.dwLength=ctypes.sizeof(m);k.GlobalMemoryStatusEx(ctypes.byref(m))
 idle,ker,usr=wt.FILETIME(),wt.FILETIME(),wt.FILETIME();k.GetSystemTimes(ctypes.byref(idle),ctypes.byref(ker),ctypes.byref(usr))
 cv=lambda x:(x.dwHighDateTime<<32)|x.dwLowDateTime
 return int(m.ullTotalPhys-m.ullAvailPhys),(cv(idle),cv(ker),cv(usr))
class Sampler:
 def __init__(self):self.stop=False;self.pids=[os.getpid()];self.samples=[];self.last=None;self.t=threading.Thread(target=self.run,daemon=True)
 def run(self):
  while not self.stop:
   used,cpu=system();usage=None
   if self.last:
    d=[x-y for x,y in zip(cpu,self.last)]; total=d[1]+d[2]; usage=100*(1-d[0]/total) if total else None
   self.last=cpu;ws=[memory(pid) for pid in self.pids];gpu=None
   try:
    out=subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu,temperature.gpu','--format=csv,noheader,nounits'],text=True,stderr=subprocess.DEVNULL,timeout=3).strip().splitlines()[0].split(',');gpu=(float(out[0]),float(out[1]))
   except Exception: pass
   self.samples.append((used,sum(x for x in ws if x is not None),usage,gpu));time.sleep(.8)
 def start(self):self.t.start()
 def finish(self):self.stop=True;self.t.join(timeout=5)

def run(arch,workers,pin=True,sync_loss=True):
 random.seed(42);np.random.seed(42);torch.manual_seed(42);torch.cuda.manual_seed_all(42);torch.set_num_threads(4);torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
 opts=dict(batch_size=32,num_workers=workers,pin_memory=pin,shuffle=False,generator=torch.Generator().manual_seed(42))
 if workers:opts.update(persistent_workers=True,prefetch_factor=2)
 loader=DataLoader(Synth(),**opts);net=ARCHITECTURES[arch](num_classes=10,pretrained=False).cuda().train();opt=torch.optim.AdamW(net.parameters(),lr=.0003,weight_decay=.0001)
 sampler=Sampler();sampler.start();t=time.perf_counter();it=iter(loader);x,y=next(it);startup=time.perf_counter()-t
 if workers:sampler.pids=[os.getpid()]+[p.pid for p in it._workers]
 def step(x,y,events=None):
  x=x.to('cuda',non_blocking=pin);y=y.to('cuda',non_blocking=pin);opt.zero_grad(set_to_none=True)
  if events:events[0].record()
  loss=torch.nn.functional.cross_entropy(net(x),y);loss.backward();opt.step()
  if events:events[1].record()
  if sync_loss:loss.item()
 step(x,y)
 for _ in range(3):x,y=next(it);step(x,y)
 torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();runs=[]
 for rep in range(2):
  events=[];data_wait=0;t=time.perf_counter()
  for _ in range(16):
   t0=time.perf_counter();x,y=next(it);data_wait+=time.perf_counter()-t0
   pair=(torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True));step(x,y,pair);events.append(pair)
  torch.cuda.synchronize();wall=time.perf_counter()-t
  runs.append({'seconds':wall,'images_per_second':512/wall,'data_wait_seconds':data_wait,'gpu_compute_seconds':sum(a.elapsed_time(b) for a,b in events)/1000})
 sampler.finish(); samples=sampler.samples;cpus=[s[2] for s in samples if s[2] is not None];gpu=[s[3] for s in samples if s[3] is not None]
 result={'architecture':arch,'workers':workers,'persistent_workers':bool(workers),'prefetch_factor':2 if workers else None,'pin_memory':pin,'sync_loss_item':sync_loss,'startup_seconds_first_batch':startup,'runs':runs,'gpu_peak_allocated_bytes':torch.cuda.max_memory_allocated(),'gpu_peak_reserved_bytes':torch.cuda.max_memory_reserved(),'peak_system_used_bytes':max((s[0] for s in samples),default=None),'peak_sum_process_working_sets_bytes':max((s[1] for s in samples),default=None),'mean_system_cpu_pct':statistics.mean(cpus) if cpus else None,'gpu_utilization_pct_samples':[g[0] for g in gpu],'gpu_temperature_c_samples':[g[1] for g in gpu],'paging':'not measured during benchmark'}
 print(json.dumps(result),flush=True);del loader,it,net,opt;torch.cuda.empty_cache();return result
if __name__=='__main__':
 results=[]
 for a in ('torchvision_resnet18','spatial_region_resnet18'):
  for w in (0,2,4):results.append(run(a,w))
 for pin,sync in [(False,True),(True,False)]:results.append(run('torchvision_resnet18',2,pin,sync))
 with open(OUT,'w',encoding='utf-8') as f:json.dump(results,f,indent=2)
 print('RESULTS_FILE',OUT,flush=True)
