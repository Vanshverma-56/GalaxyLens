import sys,time,os,random,numpy as np,torch
from PIL import Image
from torch.utils.data import Dataset,DataLoader
from torchvision.models import resnet18
from galaxylens.transforms import build_transform
class Synthetic(Dataset):
 def __init__(self,quality):
  self.arr=np.random.default_rng(30).integers(0,256,size=(256,256,3),dtype=np.uint8)
  self.tf=build_transform(training=True,quality_augmentation=quality)
 def __len__(self):return 384
 def __getitem__(self,i):return self.tf(Image.fromarray(self.arr.copy())), i%10

def bench(quality,workers):
 random.seed(42);np.random.seed(42);torch.manual_seed(42)
 kw={'batch_size':32,'num_workers':workers,'pin_memory':True,'shuffle':False}
 if workers:kw.update(prefetch_factor=2,persistent_workers=True)
 loader=DataLoader(Synthetic(quality),**kw)
 for phase in range(2):
  t=time.perf_counter();n=0
  for x,y in loader:n+=len(y)
  print('LOADER',quality,workers,'pass',phase+1,'seconds',round(time.perf_counter()-t,3),'images_per_sec',round(n/(time.perf_counter()-t),2),flush=True)
 del loader

def gpu():
 torch.manual_seed(42);net=resnet18(weights=None).cuda().train();opt=torch.optim.AdamW(net.parameters(),lr=.0003,weight_decay=.0001);x=torch.randn(32,3,224,224,device='cuda');y=torch.randint(10,(32,),device='cuda'); torch.cuda.reset_peak_memory_stats()
 for i in range(3):opt.zero_grad(set_to_none=True);torch.nn.functional.cross_entropy(net(x),y).backward();opt.step()
 torch.cuda.synchronize();t=time.perf_counter()
 for i in range(20):opt.zero_grad(set_to_none=True);torch.nn.functional.cross_entropy(net(x),y).backward();opt.step()
 torch.cuda.synchronize(); elapsed=time.perf_counter()-t; print('GPU_PRELOADED',round(640/elapsed,2),'images_per_sec','peak_allocated',torch.cuda.max_memory_allocated(),flush=True)
if __name__=='__main__':
 torch.set_num_threads(4)
 for q,w in [(False,0),(True,0),(True,2),(True,4)]:bench(q,w)
 gpu()
