import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from galaxylens.experiment10 import average_probabilities, infer_probabilities, views
from scripts import experiment10


def test_views_are_exact_unique_dihedral_and_include_identity():
    image=torch.arange(9).reshape(1,1,3,3)
    for mode,expected in [('identity',1),('rotations4',4),('dihedral8',8)]:
        values=list(views(image,mode));assert len(values)==expected
        assert torch.equal(values[0],image)
        assert len({tuple(x.flatten().tolist()) for x in values})==expected
    with pytest.raises(ValueError):list(views(image,'unknown'))
    with pytest.raises(ValueError):list(views(torch.zeros(1,1,2,3),'rotations4'))


def test_probability_average_not_logit_average_and_invalid_inputs():
    a=np.array([[.9,.1]+[0.0]*8]);b=np.array([[.2,.8]+[0.0]*8])
    assert np.allclose(average_probabilities([a,b]),[[.55,.45]+[0.0]*8])
    with pytest.raises(ValueError):average_probabilities([a,np.ones((2,10))/10])
    with pytest.raises(ValueError):average_probabilities([np.full((1,10),np.nan)])
    with pytest.raises(ValueError):average_probabilities([np.ones((1,10))])


def test_synthetic_inference_averages_all_views_and_preserves_order():
    class Model(torch.nn.Module):
        def forward(self,x):
            z=x[:,0,0,0];return torch.stack([z*(i+1)/20 for i in range(10)],dim=1)
    images=torch.arange(18,dtype=torch.float32).reshape(2,1,3,3);labels=torch.tensor([1,2])
    loader=DataLoader(TensorDataset(images,labels),batch_size=2,shuffle=False)
    model=Model();prob,got,elapsed=infer_probabilities(model,loader,torch.device('cpu'),'dihedral8')
    expected=torch.stack([model(v).softmax(1).double() for v in views(images,'dihedral8')]).mean(0).numpy()
    assert np.allclose(prob,expected) and got.tolist()==[1,2] and elapsed>=0


def test_all_results_and_ensemble_comparisons():
    members=experiment10.group_definitions();names=[name for name,group in members.items() if len(group)==1]
    probs={};times={}
    for mode in experiment10.MODES:
        for i,name in enumerate(names):
            arr=np.full((4,10),.01);arr[:,i%2]=.91;probs[mode,name]=arr;times[mode,name]=float(i+1)
    results=experiment10.evaluate_results(probs,np.array([0,1,0,1]),times,members)
    assert len(results)==27 and len(experiment10.comparisons(results))==36 and len(experiment10.view_comparisons(results))==18
    assert all(r['prediction_coverage']==1 and len(r['probabilities'])==4 for r in results)
    row=next(r for r in results if r['name']=='all_six_ensemble' and r['mode']=='identity')
    assert row['inference_seconds']>=sum(times['identity',n] for n in names)
    with pytest.raises(ValueError,match='count'):experiment10.evaluate_results(probs,np.array([0,1]),times,members)


def test_existing_output_stops_before_preflight(tmp_path,monkeypatch):
    monkeypatch.setattr(experiment10,'OUT',tmp_path)
    monkeypatch.setattr(sys,'argv',['experiment10.py','--plan-only'])
    monkeypatch.setattr(experiment10,'preflight',lambda:pytest.fail('must not preflight'))
    with pytest.raises(FileExistsError):experiment10.main()


def test_preflight_verifies_hash_and_metadata_without_inference(tmp_path,monkeypatch):
    root=tmp_path;split=root/'data/splits/split_seed42.json';split.parent.mkdir(parents=True)
    split.write_text(json.dumps({'indices':{'validation':list(range(1774))}}))
    cache=root/'data/cache';cache.mkdir(parents=True)
    (cache/'cache_complete.json').write_text(json.dumps({'complete':True,'num_images':17736,'source_sha256':experiment10.DATASET_SHA}))
    source=root/'reports/experiments/experiment9b/factorial_results.json';source.parent.mkdir(parents=True)
    data={'split':'validation','cells':{}}
    for seed in experiment10.SEEDS:
        data['cells'][str(seed)]={}
        for name,arch in experiment10.ARCHES.items():
            checkpoint=root/'artifacts/checkpoints/experiment9b'/str(seed)/name/'epoch_01.pt';checkpoint.parent.mkdir(parents=True);checkpoint.write_bytes(f'{seed}{name}'.encode())
            digest=hashlib.sha256(checkpoint.read_bytes()).hexdigest();rel=str(checkpoint.relative_to(root))
            data['cells'][str(seed)][name]={'on':{'checkpoint':rel,'sha256':digest,'epoch':1}}
            run=root/'reports/experiments/experiment9b'/f'seed_{seed}'/name/'quality_augmented';run.mkdir(parents=True)
            (run/'summary.json').write_text(json.dumps({'history':[{'epoch':1,'macro_f1':.8}], 'best_validation_macro_f1':.8,'best_checkpoint':rel}))
    source.write_text(json.dumps(data))
    class FakeArray:
        dtype=np.dtype('uint8')
        def __init__(self,shape):self.shape=shape
    def fake_load(path,**kwargs):return FakeArray((17736,256,256,3) if 'images' in str(path) else (17736,))
    def fake_checkpoint(path,device):
        name=Path(path).parent.name;seed=int(Path(path).parent.parent.name)
        return object(),{'architecture':experiment10.ARCHES[name],'epoch':1,'training_config':{'seed':seed,
          'quality_augmentation':True,'image_size':224,'normalization':{'mean':[.485,.456,.406],'std':[.229,.224,.225]}}}
    monkeypatch.setattr(experiment10,'ROOT',root);monkeypatch.setattr(experiment10,'SPLIT',split);monkeypatch.setattr(experiment10,'SOURCE',source)
    monkeypatch.setattr(experiment10,'SPLIT_SHA',hashlib.sha256(split.read_bytes()).hexdigest())
    monkeypatch.setattr(experiment10.torch.cuda,'is_available',lambda:True);monkeypatch.setattr(experiment10.np,'load',fake_load)
    monkeypatch.setattr(experiment10,'load_checkpoint',fake_checkpoint)
    ids,selected=experiment10.preflight();assert len(ids)==1774 and len(selected)==6
    Path(root/selected[0]['checkpoint']).write_bytes(b'tampered')
    with pytest.raises(ValueError,match='SHA-256'):experiment10.preflight()
