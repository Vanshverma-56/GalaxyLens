import hashlib
import json
from pathlib import Path

import pytest

from scripts import experiment8b as e8b


def test_paired_summary_uses_sample_standard_deviation():
    rows = {}
    for seed in e8b.SEEDS:
        rows[str(seed)] = {
            'baseline': {'clean_macro_f1': float(seed), 'mean_corrupted_macro_f1': float(seed-1)},
            'global_control': {'clean_macro_f1': float(seed+1), 'mean_corrupted_macro_f1': float(seed)},
            'spatial_region': {'clean_macro_f1': float(seed+2), 'mean_corrupted_macro_f1': float(seed+1)},
        }
    result = e8b.build_comparison(rows)
    assert result['models']['baseline']['clean_macro_f1']['mean'] == 43
    assert result['models']['baseline']['clean_macro_f1']['sample_stddev'] == 1
    paired = result['paired_differences']['spatial_region_minus_global_control']['clean_macro_f1']
    assert paired['per_seed'] == {'42':1, '43':1, '44':1}
    assert paired['mean'] == 1 and paired['sample_stddev'] == 0


def test_resume_rejects_modified_checkpoint(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    report, checkpoints = e8b.directories(43,'baseline')
    report.mkdir(parents=True); checkpoints.mkdir(parents=True)
    config={'architecture':'torchvision_resnet18','seed':43,'splits':'data/splits/split_seed42.json',
            'data':'data/raw/Galaxy10_DECals.h5','batch_size':32,'epochs':12,'patience':4,
            'lr':0.0003,'weight_decay':0.0001,'pretrained':True,'optimizer':'AdamW',
            'mixed_precision':False,'workers':0,'image_size':224,
            'normalization':{'mean':[0.485,0.456,0.406],'std':[0.229,0.224,0.225]},
            'augmentation':'random horizontal and vertical flips','selection':'validation macro F1'}
    (report/'config.json').write_text(json.dumps(config))
    path=checkpoints/'epoch_01.pt'; path.write_bytes(b'checkpoint')
    row={'epoch':1,'macro_f1':0.7}
    (report/'epoch_01.json').write_text(json.dumps({'row':row,'checkpoint':str(path),'sha256':hashlib.sha256(b'checkpoint').hexdigest()}))
    (report/'summary.json').write_text(json.dumps({'history':[row],'completed_epochs':1,'best_validation_macro_f1':0.7,'best_checkpoint':str(path)}))
    assert e8b.inspect_run(43,'baseline')['action']=='resume'
    path.write_bytes(b'tampered')
    with pytest.raises(ValueError,match='mismatch'): e8b.inspect_run(43,'baseline')


def test_outputs_are_never_overwritten(tmp_path):
    path=tmp_path/'report.json'
    e8b.write_once(path,'first')
    e8b.write_once(path,'first')
    with pytest.raises(FileExistsError): e8b.write_once(path,'different')
    assert path.read_text()=='first'


def test_robustness_requires_validation_and_complete_conditions(tmp_path):
    checkpoint=tmp_path/'model.pt'
    matrix=[[0]*10 for _ in range(10)]; matrix[0][0]=1774
    rows=[{'condition':kind,'severity':severity,'confusion_matrix':matrix,
           'accuracy':1.0,'macro_f1':0.1} for kind,severity in e8b.CONDITIONS]
    path=tmp_path/'robustness.json'
    data={'checkpoint':str(checkpoint),'split':'validation','seed':2026,'conditions':rows}
    path.write_text(json.dumps(data))
    assert len(e8b.validate_robustness(path,checkpoint)['conditions'])==13
    data['split']='test'; path.write_text(json.dumps(data))
    with pytest.raises(ValueError,match='metadata'): e8b.validate_robustness(path,checkpoint)
    data['split']='validation'; data['conditions']=rows[:-1]; path.write_text(json.dumps(data))
    with pytest.raises(ValueError,match='conditions'): e8b.validate_robustness(path,checkpoint)


def test_orphaned_checkpoint_stops_resume(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _, checkpoints=e8b.directories(44,'spatial_region')
    checkpoints.mkdir(parents=True)
    (checkpoints/'epoch_01.pt').write_bytes(b'partial')
    with pytest.raises(RuntimeError,match='Ambiguous partial run'):
        e8b.inspect_run(44,'spatial_region')
