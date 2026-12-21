"""Prepare or evaluate the fixed GZ2 reserve; no pilot or reserve replacement."""
import argparse,csv,json,time
from collections import Counter
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader
from galaxylens.experiment10 import average_probabilities,infer_probabilities
from galaxylens.model import load_checkpoint
from scripts import experiment10 as e10, gz2_pilot_evaluate as pilot, gz2_pilot_selection as selection

ROOT=selection.ROOT
OUT=Path('reports/experiments/gz2_reserve_v1')
PINNED_SELECTION='5dbcfcad94c11ee3bca84afa453b9a4e5b56f87c228ad6e4a3e19980026f54a2'
PINNED_PILOT='d81235a7255061598f58717e5bd501657ff65bce6b65002fad3ee0753b1a7a56'

def validate_rows(rows):
    counts=Counter((r['group'],r['label']) for r in rows)
    expected={('pilot','smooth'):20,('pilot','featured'):20,('reserve','smooth'):100,('reserve','featured'):100}
    if len(rows)!=240 or counts!=expected:raise ValueError('Unexpected pilot/reserve groups or label counts')
    if len({r['dr7objid'] for r in rows})!=240 or len({r['asset_id'] for r in rows})!=240:raise ValueError('Duplicate or overlapping IDs')
    if any(r['rank']!=selection.rank(r['dr7objid']) for r in rows):raise ValueError('Selection rank mismatch')
    return [r for r in rows if r['group']=='reserve']

def validate_manifest(rows,manifest,folder):
    entries=manifest.get('images',[])
    failures=[{'asset_id':x.get('asset_id'),'reason':x.get('error','unknown')} for x in entries if x.get('status')!='ok']
    found={x.get('asset_id'):x for x in entries}
    missing=sorted({r['asset_id'] for r in rows}-set(found))
    if not manifest.get('complete') or len(entries)!=len(rows) or len(found)!=len(rows) or failures or missing:
        raise ValueError('Incomplete reserve image manifest; failures='+json.dumps(failures)+' missing='+json.dumps(missing))
    for row in rows:
        item=found[row['asset_id']]; path=folder/(row['asset_id']+'.jpg')
        if item.get('dr7objid')!=row['dr7objid'] or item.get('label')!=row['label'] or not path.is_file() or path.stat().st_size!=item.get('bytes') or e10.sha(path)!=item.get('sha256'):
            raise ValueError('Image identity, size or SHA-256 mismatch: '+row['asset_id'])
        with Image.open(path) as image:image.verify()

def preflight():
    if e10.sha(ROOT/'selection.csv')!=PINNED_SELECTION:raise ValueError('Selection hash differs from pre-pilot protocol')
    if e10.sha(pilot.OUT/'results.json')!=PINNED_PILOT:raise ValueError('Pilot result hash mismatch')
    old=e10.read_json(pilot.OUT/'results.json'); audit=e10.read_json(pilot.OUT/'execution_audit.json')
    if old.get('selection_sha256')!=PINNED_SELECTION or audit.get('result_sha256')!=PINNED_PILOT:raise ValueError('Pilot provenance mismatch')
    with (ROOT/'selection.csv').open(encoding='utf-8',newline='') as f:rows=list(csv.DictReader(f))
    reserve=validate_rows(rows)
    _,checkpoints,meta=pilot.preflight()
    expected=[(x['seed'],x['sha256'],x['epoch']) for x in old['selected_checkpoints']]
    if [(x['seed'],x['sha256'],x['epoch']) for x in checkpoints]!=expected:raise ValueError('Pilot checkpoint identities differ')
    return reserve,checkpoints,meta

def main():
    ap=argparse.ArgumentParser();group=ap.add_mutually_exclusive_group();group.add_argument('--plan-only',action='store_true');group.add_argument('--download',action='store_true');args=ap.parse_args()
    if OUT.exists():raise FileExistsError(f'Refusing to overwrite {OUT}')
    rows,checkpoints,meta=preflight()
    print(json.dumps({'reserve':len(rows),'smooth':100,'featured':100,'selection_sha256':PINNED_SELECTION,'pilot_sha256':PINNED_PILOT,'checkpoints':checkpoints,'output':str(OUT)},indent=2),flush=True)
    if args.plan_only:print('PLAN ONLY: no reserve downloads or inference');return
    folder=ROOT/'images_reserve'
    if args.download:
        selection.download(group='reserve')
        validate_manifest(rows,e10.read_json(folder/'manifest.json'),folder)
        print('Reserve download verified; no inference performed.');return
    if not torch.cuda.is_available():raise RuntimeError('CUDA required')
    if not (folder/'manifest.json').is_file():raise FileNotFoundError('Run --download first; no images were replaced')
    manifest=e10.read_json(folder/'manifest.json');validate_manifest(rows,manifest,folder)
    OUT.mkdir(parents=True,exist_ok=False)
    started=datetime.now(timezone.utc).isoformat();timer=time.perf_counter()
    loader=DataLoader(pilot.Images(rows,folder),batch_size=32,shuffle=False,num_workers=0,pin_memory=True)
    probabilities=[];times=[];labels=None
    for entry in checkpoints:
        if e10.sha(Path(entry['checkpoint']))!=entry['sha256']:raise ValueError('Checkpoint changed')
        model,_=load_checkpoint(entry['checkpoint'],torch.device('cuda'))
        p,y,t=infer_probabilities(model,loader,torch.device('cuda'),'rotations4')
        if len(y)!=len(rows) or labels is not None and not np.array_equal(labels,y):raise ValueError('Prediction coverage or ordering mismatch')
        labels=y;probabilities.append(p);times.append(t);del model;torch.cuda.empty_cache()
    p=average_probabilities(probabilities);pred=p.argmax(axis=1)
    result={'description':'Exploratory GZ2 reserve, selected before pilot; not proof of independent objects or labels','started_utc':started,'completed_utc':datetime.now(timezone.utc).isoformat(),'wall_seconds':time.perf_counter()-timer,'selection_sha256':meta['selection_sha256'],'pilot_results_sha256':PINNED_PILOT,'image_manifest_sha256':e10.sha(folder/'manifest.json'),'selected_checkpoints':checkpoints,'rows':rows,'truth':labels.tolist(),'probabilities':p.tolist(),'individual_probabilities':[x.tolist() for x in probabilities],'predictions':pred.tolist(),'metrics':pilot.metrics(labels,pred),'member_inference_seconds':times,'prediction_coverage':len(pred)/len(rows),'exclusions_after_selection':0,'download_failures':0}
    with (OUT/'results.json').open('x',encoding='utf-8') as f:json.dump(result,f,indent=2,allow_nan=False)
    print('Completed',OUT,flush=True)

if __name__=='__main__':main()
