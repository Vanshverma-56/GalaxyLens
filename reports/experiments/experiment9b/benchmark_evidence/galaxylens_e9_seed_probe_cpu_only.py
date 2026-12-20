import hashlib,random,numpy as np,torch
from PIL import Image
from torch.utils.data import Dataset,DataLoader
from galaxylens.transforms import build_transform
class Synth(Dataset):
 def __init__(self,seeded):self.tf=build_transform(training=True,quality_augmentation=True);self.seeded=seeded
 def __len__(self):return 12
 def __getitem__(self,i):
  img=Image.fromarray(np.random.default_rng(i).integers(0,256,(256,256,3),dtype=np.uint8))
  if self.seeded:
   p=random.getstate();n=np.random.get_state();t=torch.get_rng_state()
   try:
    seed=int.from_bytes(hashlib.sha256(f'galaxylens:43:epoch=2:sample={i}'.encode()).digest()[:4],'little');random.seed(seed);np.random.seed(seed);torch.random.default_generator.manual_seed(seed); out=self.tf(img)
   finally:random.setstate(p);np.random.set_state(n);torch.set_rng_state(t)
  else:out=self.tf(img)
  return out

def evaluate(workers,seeded):
 random.seed(43);np.random.seed(43);torch.manual_seed(43)
 loader=DataLoader(Synth(seeded),batch_size=4,shuffle=False,num_workers=workers,generator=torch.Generator().manual_seed(43))
 return [hashlib.sha256(im.numpy().tobytes()).hexdigest() for batch in loader for im in batch]
if __name__=='__main__':
 ref=evaluate(0,True)
 for w in (0,2,4):
  x=evaluate(w,True);print('SAMPLE_SEEDED',w,'matches',sum(a==b for a,b in zip(ref,x)),'of',len(ref),flush=True)
 a=evaluate(0,False);b=evaluate(2,False);print('CURRENT_STREAMS_0_VS_2_MATCH',sum(x==y for x,y in zip(a,b)),'of',len(a),flush=True)

