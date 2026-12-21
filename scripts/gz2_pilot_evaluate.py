"""Draft GZ2 pilot: three EfficientNet models, four rotations, sequential GPU evaluation."""
import argparse, csv, json, time
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from galaxylens.experiment10 import average_probabilities, infer_probabilities
from galaxylens.model import load_checkpoint
from galaxylens.transforms import build_transform
from scripts import experiment10 as e10
from scripts.gz2_pilot_selection import ROOT as COHORT

OUT=Path('reports/experiments/gz2_pilot_v1')
COMPARISON=Path('reports/experiments/experiment11_multiseed/comparison.json')
SEEDS=(42,43,44)

def metrics(truth,classes):
    if len(truth)!=len(classes) or not len(truth):raise ValueError('Empty or incomplete predictions')
    matrix=np.zeros((2,3),dtype=int)
    for y,c in zip(truth,classes):
        if y not in (0,1) or c not in range(10):raise ValueError('Invalid label')
        matrix[y,0 if 2<=c<=4 else 1 if 5<=c<=9 else 2]+=1
    result={}; f=[]
    for i,name in enumerate(('smooth','featured')):
        tp=int(matrix[i,i]); predicted=int(matrix[:,i].sum()); actual=int(matrix[i,:].sum())
        precision=tp/predicted if predicted else 0.; recall=tp/actual if actual else 0.
        f1=2*precision*recall/(precision+recall) if precision+recall else 0.; f.append(f1)
        result[name]={'precision':precision,'recall':recall,'f1':f1,'support':actual,'other_count':int(matrix[i,2]),'other_fraction':int(matrix[i,2])/actual if actual else 0.}
    n=int(matrix.sum());return {'confusion_matrix':matrix.tolist(),'accuracy':int(matrix[0,0]+matrix[1,1])/n,'macro_f1':sum(f)/2,'macro_precision':sum(v['precision'] for v in result.values())/2,'macro_recall':sum(v['recall'] for v in result.values())/2,'mapped_coverage':int(matrix[:,:2].sum())/n,'other_count':int(matrix[:,2].sum()),'other_fraction':int(matrix[:,2].sum())/n,'per_class':result,'zero_division':0}

def preflight():
    meta=e10.read_json(COHORT/'selection_metadata.json')
    if e10.sha(COHORT/'selection.csv')!=meta['selection_sha256']:raise ValueError('Selection hash mismatch')
    with (COHORT/'selection.csv').open(encoding='utf-8',newline='') as f: all_rows=list(csv.DictReader(f))
    rows=[r for r in all_rows if r['group']=='pilot']
    if len(rows)!=40 or len({r['dr7objid'] for r in all_rows})!=len(all_rows) or sum(r['label']=='smooth' for r in rows)!=20 or sum(r['label']=='featured' for r in rows)!=20:raise ValueError('Invalid selection')
    comp=e10.read_json(COMPARISON)
    if comp['split']!='validation':raise ValueError('Unexpected checkpoint source')
    selected=[]
    for seed in SEEDS:
        cell=comp['cells'][str(seed)]['efficientnet'];p=Path(cell['checkpoint']).resolve()
        if not p.is_relative_to(Path('artifacts/checkpoints/experiment11').resolve()) or e10.sha(p)!=cell['sha256']:raise ValueError('Checkpoint mismatch')
        summary=e10.read_json(Path(f'reports/experiments/experiment11/seed_{seed}/quality_augmented/summary.json'))
        best=max(summary['history'],key=lambda r:r['macro_f1'])
        if best['epoch']!=cell['epoch'] or best['macro_f1']!=summary['best_validation_macro_f1'] or Path(summary['best_checkpoint']).resolve()!=p:raise ValueError('Selected epoch mismatch')
        model,ck=load_checkpoint(str(p),torch.device('cpu')); cfg=ck.get('training_config',{})
        if ck.get('architecture')!='torchvision_efficientnet_b0' or cfg.get('seed')!=seed or ck.get('epoch')!=cell['epoch'] or cfg.get('quality_augmentation') is not True or cfg.get('image_size')!=224 or cfg.get('normalization')!={'mean':[.485,.456,.406],'std':[.229,.224,.225]}:raise ValueError('Checkpoint metadata mismatch')
        del model,ck
        selected.append({'seed':seed,'checkpoint':str(p),'sha256':cell['sha256'],'epoch':cell['epoch']})
    return rows,selected,meta

class Images(Dataset):
    def __init__(self,rows,folder):self.rows=rows;self.folder=folder;self.transform=build_transform(training=False)
    def __len__(self):return len(self.rows)
    def __getitem__(self,i):
        row=self.rows[i]
        with Image.open(self.folder/(row['asset_id']+'.jpg')) as im:image=self.transform(im.convert('RGB'))
        return image,0 if row['label']=='smooth' else 1

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--plan-only',action='store_true');args=parser.parse_args()
    if OUT.exists():raise FileExistsError(f'Refusing to overwrite {OUT}')
    rows,selected,meta=preflight()
    print(json.dumps({'pilot':len(rows),'reserve':200,'checkpoints':selected,'mode':'rotations4','draft':True},indent=2),flush=True)
    if args.plan_only:print('PLAN ONLY: no image inference.');return
    if not torch.cuda.is_available():raise RuntimeError('CUDA required')
    folder=COHORT/'images_pilot';manifest=e10.read_json(folder/'manifest.json')
    if not manifest['complete'] or len(manifest['images'])!=len(rows):raise ValueError('Pilot image download incomplete')
    by_id={r['asset_id']:r for r in manifest['images']}
    for row in rows:
        info=by_id.get(row['asset_id'])
        if not info or info['dr7objid']!=row['dr7objid'] or e10.sha(folder/(row['asset_id']+'.jpg'))!=info['sha256']:raise ValueError('Image identity or hash mismatch')
    OUT.mkdir(parents=True,exist_ok=False)
    loader=DataLoader(Images(rows,folder),batch_size=32,shuffle=False,num_workers=0,pin_memory=True)
    predictions=[];times=[];labels=None
    for entry in selected:
        if e10.sha(Path(entry['checkpoint']))!=entry['sha256']:raise ValueError('Checkpoint changed')
        model,_=load_checkpoint(entry['checkpoint'],torch.device('cuda'))
        p,y,t=infer_probabilities(model,loader,torch.device('cuda'),'rotations4')
        if labels is not None and not np.array_equal(labels,y):raise ValueError('Label order mismatch')
        labels=y;predictions.append(p);times.append(t);del model;torch.cuda.empty_cache()
    p=average_probabilities(predictions);pred=p.argmax(axis=1)
    result={'description':'Exploratory cross-survey draft pilot; not proof of independence','selection_sha256':meta['selection_sha256'],'image_manifest_sha256':e10.sha(folder/'manifest.json'),'selected_checkpoints':selected,'rows':rows,'truth':labels.tolist(),'probabilities':p.tolist(),'individual_probabilities':[x.tolist() for x in predictions],'predictions':pred.tolist(),'metrics':metrics(labels,pred),'member_inference_seconds':times,'prediction_coverage':len(pred)/len(rows)}
    with (OUT/'results.json').open('x',encoding='utf-8') as f:json.dump(result,f,indent=2,allow_nan=False)
    print('Completed',OUT,flush=True)

if __name__=='__main__':main()
