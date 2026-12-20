import copy
import hashlib
import json
import random

import numpy as np
import pytest
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from scripts.experiment9b_data import EpochSampler, IndexedCacheImages, SeededImages
from scripts.experiment9b_train import accumulate_loss, config_for, inspect_cell
from scripts.experiment9b_sustained import throughput_change
from scripts.experiment9b import MODELS, paths
from galaxylens.transforms import QualityAugment, build_transform


class Images(Dataset):
    def __len__(self): return 8
    def __getitem__(self, index):
        rng=np.random.default_rng(index)
        return Image.fromarray(rng.integers(0,256,(32,32,3),dtype=np.uint8)),index%2


def test_indexed_cache_matches_existing_loader_for_selected_indices(tmp_path):
    from galaxylens.data import Galaxy10H5Dataset
    raw=tmp_path/'raw';cache=tmp_path/'cache';raw.mkdir();cache.mkdir()
    (raw/'synthetic.h5').write_bytes(b'placeholder')
    images=np.random.default_rng(4).integers(0,256,(4,12,12,3),dtype=np.uint8)
    labels=np.array([0,1,2,3],dtype=np.uint8)
    np.save(cache/'galaxy10_images.npy',images);np.save(cache/'galaxy10_labels.npy',labels)
    (cache/'cache_complete.json').write_text(json.dumps({'complete':True,'num_images':4}))
    ids=[2,0];old=Galaxy10H5Dataset(raw/'synthetic.h5',ids,None)
    new=IndexedCacheImages(ids,images=cache/'galaxy10_images.npy',labels=cache/'galaxy10_labels.npy')
    for i in range(len(ids)):
        image,label=old[i];other,other_label=new[i]
        assert label==other_label and np.array_equal(np.asarray(image),np.asarray(other))


def collect(workers, seed=42, epoch=1, quality=True):
    dataset=SeededImages(Images(),range(8),seed,quality);sampler=EpochSampler(8,seed,epoch)
    kwargs={'batch_size':4,'sampler':sampler,'num_workers':workers}
    if workers: kwargs.update(persistent_workers=True,prefetch_factor=2)
    loader=DataLoader(dataset,**kwargs)
    return [(int(y),hashlib.sha256(x.numpy().tobytes()).hexdigest()) for batch,ys in loader for x,y in zip(batch,ys)]


def test_worker_independent_augmentation_and_sampler():
    assert list(EpochSampler(8,42,1))==list(EpochSampler(8,42,1))
    assert list(EpochSampler(8,42,1))!=list(EpochSampler(8,42,2))
    assert collect(0)==collect(2)==collect(4)
    assert collect(0,epoch=1)!=collect(0,epoch=2)


def test_persistent_workers_receive_epoch():
    ds=SeededImages(Images(),range(8),42,True);sampler=EpochSampler(8,42,1)
    loader=DataLoader(ds,batch_size=4,sampler=sampler,num_workers=2,persistent_workers=True,prefetch_factor=2)
    def digest(): return [hashlib.sha256(x.numpy().tobytes()).hexdigest() for batch,_ in loader for x in batch]
    first=digest();sampler.epoch=2;second=digest();sampler.epoch=1
    assert first!=second and first==digest()


def test_quality_policy_training_only_and_probability(monkeypatch):
    assert any(isinstance(x,QualityAugment) for x in build_transform(training=True,quality_augmentation=True).transforms)
    assert not any(isinstance(x,QualityAugment) for x in build_transform(training=False,quality_augmentation=True).transforms)
    image=Image.new('RGB',(32,32),(100,100,100));calls=[]
    monkeypatch.setattr(random,'random',lambda:0.99)
    assert np.array_equal(np.asarray(QualityAugment()(image)),np.asarray(image))
    monkeypatch.setattr(random,'random',lambda:0.0)
    monkeypatch.setattr(random,'uniform',lambda a,b:(calls.append((a,b)) or (a+b)/2))
    monkeypatch.setattr(random,'choice',lambda seq: seq[0])
    QualityAugment()(image)
    assert calls==[(.3,1.5),(.75,1.25),(1.,7.)]
    calls.clear();gates=iter([.35,.35,.35,.30]);monkeypatch.setattr(random,'random',lambda:next(gates))
    QualityAugment()(image);assert not calls
    gates=iter([.349,.349,.349,.299]);monkeypatch.setattr(random,'random',lambda:next(gates))
    QualityAugment()(image);assert calls==[(.3,1.5),(.75,1.25),(1.,7.)]


def test_weighted_loss_aggregation():
    total=torch.zeros((),dtype=torch.float64)
    for value,size in [(0.4,32),(0.8,5)]:total=accumulate_loss(total,torch.tensor(value,dtype=torch.float64),size)
    assert total.item()/37 == pytest.approx((.4*32+.8*5)/37)


def test_sustained_interval_change_reporting():
    result=throughput_change([{'images_per_second':100.0},{'images_per_second':80.0}])
    assert result['last_minus_first_fraction']==pytest.approx(-0.2)
    assert result['minimum_images_per_second']==80.0


def test_four_worker_configuration_and_isolated_twelve_cells():
    configs=[];all_paths=[]
    for seed in (42,43,44):
        for name,architecture in MODELS.items():
            for quality in (False,True):
                cfg=config_for(architecture,seed,quality);configs.append(cfg);all_paths.extend(map(str,paths(seed,name,quality)))
    assert len(set(all_paths))==24
    assert all(x['workers']==4 and x['persistent_workers'] and x['prefetch_factor']==2 and x['pin_memory'] and x['non_blocking'] for x in configs)
    assert all('experiment9b' in p for p in all_paths)


def test_checkpoint_configuration_and_hash_validation(tmp_path):
    report=tmp_path/'r';ck=tmp_path/'c';report.mkdir();ck.mkdir()
    cfg=config_for('torchvision_resnet18',42,True);(report/'config.json').write_text(json.dumps(cfg))
    path=ck/'epoch_01.pt';path.write_bytes(b'synthetic');row={'epoch':1,'macro_f1':.7}
    (report/'epoch_01.json').write_text(json.dumps({'row':row,'checkpoint':str(path),'sha256':hashlib.sha256(b'synthetic').hexdigest()}))
    (report/'summary.json').write_text(json.dumps({'history':[row],'completed_epochs':1,'best_validation_macro_f1':.7,'best_checkpoint':str(path)}))
    assert inspect_cell(report,ck,cfg)['action']=='resume'
    bad=copy.deepcopy(cfg);bad['workers']=2
    with pytest.raises(ValueError,match='configuration'):inspect_cell(report,ck,bad)
    path.write_bytes(b'changed')
    with pytest.raises(ValueError,match='mismatch'):inspect_cell(report,ck,cfg)


def test_interrupted_vs_uninterrupted_synthetic_training(tmp_path):
    torch.set_num_threads(1)
    def model(): return torch.nn.Sequential(torch.nn.AdaptiveAvgPool2d(1),torch.nn.Flatten(),torch.nn.Linear(3,2))
    def run(net,opt,start,stop):
        data=SeededImages(Images(),range(8),43,True);sampler=EpochSampler(8,43)
        loader=DataLoader(data,batch_size=4,sampler=sampler,num_workers=2,persistent_workers=True,prefetch_factor=2,
                          generator=torch.Generator().manual_seed(43))
        for epoch in range(start,stop+1):
            sampler.epoch=epoch
            for x,y in loader:
                opt.zero_grad();loss=torch.nn.functional.cross_entropy(net(x),y);loss.backward();opt.step()
        return net
    torch.manual_seed(19);a=model();initial=copy.deepcopy(a.state_dict())
    opt=torch.optim.AdamW(a.parameters(),lr=.0003,weight_decay=.0001);run(a,opt,1,2)
    torch.manual_seed(19);b=model();b.load_state_dict(initial);opt2=torch.optim.AdamW(b.parameters(),lr=.0003,weight_decay=.0001);run(b,opt2,1,1)
    path=tmp_path/'resume.pt';torch.save({'model':b.state_dict(),'optimizer':opt2.state_dict()},path)
    state=torch.load(path,weights_only=True);c=model();c.load_state_dict(state['model']);opt3=torch.optim.AdamW(c.parameters(),lr=.0003,weight_decay=.0001);opt3.load_state_dict(state['optimizer']);run(c,opt3,2,2)
    for left,right in zip(a.parameters(),c.parameters()): assert torch.equal(left,right)


@pytest.mark.parametrize('architecture',['torchvision_resnet18','spatial_region_resnet18'])
def test_restricted_checkpoint_architecture_round_trip(tmp_path, architecture):
    from galaxylens.model import ARCHITECTURES, load_checkpoint
    from galaxylens.labels import CLASS_NAMES
    torch.set_num_threads(1);model=ARCHITECTURES[architecture](pretrained=False).eval()
    config=config_for(architecture,42,True)
    path=tmp_path/'checkpoint.pt'
    torch.save({'architecture':architecture,'class_names':list(CLASS_NAMES),'num_classes':10,
                'training_config':config,'sampler_protocol':config['sampler'],
                'model_state_dict':model.state_dict()},path)
    loaded,metadata=load_checkpoint(path,torch.device('cpu'));sample=torch.rand(1,3,64,64)
    with torch.no_grad(): assert torch.equal(model(sample),loaded(sample))
    assert metadata['training_config']==config
