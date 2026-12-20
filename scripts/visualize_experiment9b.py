#!/usr/bin/env python
"""Render validation-only Experiment 9B figures from saved reports; no inference."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean, stdev

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parents[1]; REPORT=ROOT/'reports/experiments/experiment9b';DATA=REPORT/'consolidated'
CELLS=[('baseline','off'),('baseline','on'),('spatial_region','off'),('spatial_region','on')]
LABEL={('baseline','off'):'Baseline · off',('baseline','on'):'Baseline · on',('spatial_region','off'):'SRF · off',('spatial_region','on'):'SRF · on'}
COLORS={('baseline','off'):'#3067a3',('baseline','on'):'#28a6a1',('spatial_region','off'):'#ae5b25',('spatial_region','on'):'#8c409c'}
SEEDS=(42,43,44)


def read(path):
    with path.open(encoding='utf-8',newline='') as f:return list(csv.DictReader(f))


def pick(rows,**keys):
    matches=[r for r in rows if all(str(r[k])==str(v) for k,v in keys.items())]
    if len(matches)!=1:raise ValueError(f'Expected one row: {keys}, got {len(matches)}')
    return matches[0]


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output-dir',type=Path,default=REPORT/'figures');args=parser.parse_args();out=args.output_dir
    if out.exists() and any(out.iterdir()):raise FileExistsError(f'Refusing to overwrite existing figure directory: {out}')
    out.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none','svg.hashsalt':'galaxylens-experiment9b','figure.dpi':120})
    def save(fig,name):
        if name!='10_confusion_matrices':fig.tight_layout()
        for ext in ('png','svg'):
            path=out/f'{name}.{ext}'
            if path.exists():raise FileExistsError(path)
            fig.savefig(path,dpi=220,bbox_inches='tight',metadata={'Date':None} if ext=='svg' else None)
            if ext=='svg':
                text=path.read_text(encoding='utf-8')
                path.write_text('\n'.join(line.rstrip() for line in text.splitlines())+'\n',encoding='utf-8',newline='\n')
        plt.close(fig)
    epochs=read(REPORT/'epoch_metrics.csv');robust=read(REPORT/'robustness_metrics.csv');selected=read(DATA/'selected_checkpoint_metrics.csv')
    classes=read(DATA/'per_class_metrics.csv');matrix=read(DATA/'confusion_matrices.csv');gen=read(DATA/'generalization_metrics.csv')
    for metrics,name,title in [(['train_loss','val_loss'],'01_loss_curves','Training and validation loss'),
                               (['accuracy','macro_f1'],'02_validation_curves','Validation accuracy and macro F1')]:
        fig,axes=plt.subplots(2,4,figsize=(15,6),sharex=True)
        for i,metric in enumerate(metrics):
            for j,cell in enumerate(CELLS):
                ax=axes[i,j]
                for seed in SEEDS:
                    z=sorted([r for r in epochs if (r['model'],r['augmentation'])==cell and int(r['seed'])==seed],key=lambda r:int(r['epoch']))
                    ax.plot([int(r['epoch']) for r in z],[float(r[metric]) for r in z],marker='.',label=f'Seed {seed}')
                ax.set_title(LABEL[cell]);ax.set_xlabel('Epoch');ax.set_ylabel(metric.replace('_',' '));ax.grid(alpha=.2)
        axes[0,0].legend();fig.suptitle(title+' | validation split where applicable');save(fig,name)
    def categorical(ax,values,title,ylabel):
        for i,cell in enumerate(CELLS):
            vals=values(cell);ax.errorbar(i,mean(vals),yerr=stdev(vals),fmt='o',capsize=4,color=COLORS[cell]);ax.scatter([i-.12,i,i+.12],vals,marker='x',color=COLORS[cell],zorder=3)
        ax.set_xticks(range(4),[LABEL[c] for c in CELLS],rotation=20,ha='right');ax.set_title(title);ax.set_ylabel(ylabel);ax.grid(axis='y',alpha=.2)
    fig,axes=plt.subplots(1,3,figsize=(14,4.5))
    for ax,metric in zip(axes,('accuracy','macro_f1','weighted_f1')):
        categorical(ax,lambda c:[float(pick(selected,seed=s,model=c[0],augmentation=c[1])[metric]) for s in SEEDS],metric.replace('_',' ').title(),'Validation score')
    fig.suptitle('Clean validation: mean ± sample SD; crosses are seeds, n=3');save(fig,'03_clean_multiseed')
    fig,ax=plt.subplots(figsize=(8,4.5));categorical(ax,lambda c:[float(pick(selected,seed=s,model=c[0],augmentation=c[1])['mean_corrupted_macro_f1']) for s in SEEDS],
        'Mean across 12 corruptions','Validation macro F1');fig.suptitle('Mean ± sample SD; crosses are seeds, n=3');save(fig,'04_mean_corruption')
    fig,axes=plt.subplots(2,2,figsize=(12,8),sharey=True)
    for ax,kind in zip(axes.flat,('blur','resolution','noise','brightness')):
        for cell in CELLS:
            series=[]
            for seed in SEEDS:
                vals=[float(pick(robust,seed=seed,model=cell[0],augmentation=cell[1],condition='clean',severity=0)['macro_f1'])]+[float(pick(robust,seed=seed,model=cell[0],augmentation=cell[1],condition=kind,severity=i)['macro_f1']) for i in (1,2,3)]
                series.append(vals);ax.plot(range(4),vals,color=COLORS[cell],alpha=.22,linewidth=.8)
            ax.plot(range(4),np.mean(series,axis=0),color=COLORS[cell],marker='o',label=LABEL[cell])
        ax.set_title(kind.title());ax.set_xticks(range(4),['Clean','1','2','3']);ax.set_xlabel('Severity');ax.set_ylabel('Validation macro F1');ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=8);fig.suptitle('Corruptions: seed means (bold), individual seeds (faint)');save(fig,'05_severity_curves')
    fig,axes=plt.subplots(1,2,figsize=(10,4.5))
    for ax,metric in zip(axes,('macro_f1','mean_corrupted_macro_f1')):
        for i,model in enumerate(('baseline','spatial_region')):
            vals=[float(pick(selected,seed=s,model=model,augmentation='on')[metric])-float(pick(selected,seed=s,model=model,augmentation='off')[metric]) for s in SEEDS]
            ax.scatter([i-.12,i,i+.12],vals,c=[COLORS[(model,'on')]]*3,marker='x');ax.errorbar(i,mean(vals),yerr=stdev(vals),fmt='o',capsize=4,color=COLORS[(model,'on')])
        ax.axhline(0,color='black',linewidth=.8);ax.set_xticks((0,1),('Baseline','SRF'));ax.set_title(metric.replace('_',' '));ax.set_ylabel('On minus off · validation');ax.grid(alpha=.2)
    fig.suptitle('Paired augmentation differences: seeds and mean ± sample SD');save(fig,'06_paired_augmentation')
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for ax,metric in zip(axes,('macro_f1','mean_corrupted_macro_f1')):
        vals=[]
        for seed in SEEDS:
            b=float(pick(selected,seed=seed,model='baseline',augmentation='on')[metric])-float(pick(selected,seed=seed,model='baseline',augmentation='off')[metric])
            s=float(pick(selected,seed=seed,model='spatial_region',augmentation='on')[metric])-float(pick(selected,seed=seed,model='spatial_region',augmentation='off')[metric]);vals.append(s-b)
        ax.bar(range(3),vals,color=['#5577a5','#72a691','#a171a0']);ax.axhline(0,color='black',linewidth=.8);ax.set_xticks(range(3),[str(s) for s in SEEDS]);ax.set_xlabel('Training seed');ax.set_ylabel('SRF augmentation effect − baseline effect');ax.set_title(metric.replace('_',' '));ax.grid(axis='y',alpha=.2)
    fig.suptitle('Descriptive factorial interaction | validation');save(fig,'07_interaction')
    fig,axes=plt.subplots(1,2,figsize=(11,4.5))
    for ax,kind in zip(axes,('jpeg_quality','gamma')):
        categorical(ax,lambda c:[float(pick(gen,seed=s,model=c[0],augmentation=c[1],condition=kind)['macro_f1']) for s in SEEDS],kind.replace('_',' ').title(),'Validation macro F1')
    fig.suptitle('Held-out synthetic operators: mean ± sample SD; crosses are seeds');save(fig,'08_jpeg_gamma')
    names=[r['class_or_average'] for r in classes if r['scope']=='epoch_validation' and r['seed']=='42' and r['model']=='baseline' and r['augmentation']=='off' and r['epoch']=='1' and r['class_or_average'] not in ('macro avg','weighted avg')]
    short=['Disturbed','Merging','Round smooth','In-between smooth','Cigar smooth','Barred spiral','Tight spiral','Loose spiral','Edge-on no bulge','Edge-on bulge']
    if len(names)!=10:raise ValueError('Expected ten classes')
    values=[]
    for name in names:
        line=[]
        for cell in CELLS:
            vals=[]
            for seed in SEEDS:
                epoch=pick(selected,seed=seed,model=cell[0],augmentation=cell[1])['selected_epoch']
                vals.append(float(pick(classes,seed=seed,model=cell[0],augmentation=cell[1],scope='epoch_validation',epoch=epoch,class_or_average=name)['f1']))
            line.append(mean(vals))
        values.append(line)
    fig,ax=plt.subplots(figsize=(8,6));im=ax.imshow(values,vmin=0,vmax=1,cmap='viridis',aspect='auto');ax.set_xticks(range(4),[LABEL[c] for c in CELLS],rotation=20,ha='right');ax.set_yticks(range(10),short)
    for i in range(10):
        for j in range(4):ax.text(j,i,f'{values[i][j]:.3f}',ha='center',va='center',color='white' if values[i][j]<.55 else 'black',fontsize=8)
    fig.colorbar(im,ax=ax,label='Mean class F1');ax.set_title('Per-class selected-checkpoint F1 | validation, n=3');save(fig,'09_per_class_f1')
    fig,axes=plt.subplots(2,2,figsize=(11,9),layout='constrained');pooled={}
    for ax,cell in zip(axes.flat,CELLS):
        counts=np.zeros((10,10))
        for seed in SEEDS:
            epoch=pick(selected,seed=seed,model=cell[0],augmentation=cell[1])['selected_epoch']
            for r in matrix:
                if r['scope']=='epoch_validation' and r['seed']==str(seed) and (r['model'],r['augmentation'])==cell and r['epoch']==epoch:
                    counts[int(r['true_class_id']),int(r['predicted_class_id'])]+=int(r['count'])
        pooled[cell]=counts
        normalized=counts/counts.sum(axis=1,keepdims=True);im=ax.imshow(normalized,vmin=0,vmax=1,cmap='Blues');ax.set_title(LABEL[cell]);ax.set_xticks(range(10),range(10));ax.set_yticks(range(10),short,fontsize=7);ax.set_xlabel('Predicted class ID');ax.set_ylabel('True class')
    fig.colorbar(im,ax=axes.ravel().tolist(),label='Row-normalized fraction',shrink=.7);fig.suptitle('Selected validation confusion matrices pooled over seeds');save(fig,'10_confusion_matrices')
    fig,ax=plt.subplots(figsize=(10,4.8));pairs=[(7,6),(6,7),(0,7),(7,0)];x=np.arange(len(pairs));width=.19
    for i,cell in enumerate(CELLS):
        ax.bar(x+(i-1.5)*width,[pooled[cell][a,b] for a,b in pairs],width=width,color=COLORS[cell],label=LABEL[cell])
    ax.set_xticks(x,['Loose → tight','Tight → loose','Disturbed → loose','Loose → disturbed'],rotation=12,ha='right')
    ax.set_ylabel('Errors summed over 3 seed runs');ax.set_title('Recurring validation confusions · same images repeated');ax.legend(ncol=2);ax.grid(axis='y',alpha=.2);save(fig,'15_recurring_confusions')
    fig,axes=plt.subplots(2,4,figsize=(15,6),sharex=True)
    for i,metric in enumerate(('train_images_per_second','train_seconds')):
        for j,cell in enumerate(CELLS):
            for seed in SEEDS:
                z=sorted([r for r in epochs if (r['model'],r['augmentation'])==cell and int(r['seed'])==seed],key=lambda r:int(r['epoch']))
                axes[i,j].plot([int(r['epoch']) for r in z],[float(r[metric]) for r in z],marker='.',label=f'Seed {seed}')
            axes[i,j].set_title(LABEL[cell]);axes[i,j].set_xlabel('Epoch');axes[i,j].set_ylabel('Images/s' if i==0 else 'Training seconds');axes[i,j].grid(alpha=.2)
    axes[0,0].legend();fig.suptitle('Recorded training-loop throughput and duration');save(fig,'11_computational_curves')
    timeline=json.loads((DATA/'production_timeline.json').read_text());train=sum(float(r['train_seconds']) for r in epochs);val=sum(float(r['val_seconds']) for r in epochs);other=timeline['wall_seconds']-train-val
    fig,ax=plt.subplots(figsize=(8,4));parts=[train,val,other];labels=['Training loops','Validation loops','Other: evaluation, I/O, startup']
    ax.barh(labels,[x/60 for x in parts],color=['#3067a3','#28a6a1','#9b82ae']);ax.set_xlabel('Minutes');ax.set_title('Production wall time; other components not separately timed');
    for i,v in enumerate(parts):ax.text(v/60+.4,i,f'{v/60:.1f} min',va='center')
    save(fig,'12_runtime_breakdown')
    hist=ROOT/'reports/experiments';baseline=json.loads((hist/'residual_multiscale/validation_comparison.json').read_text(encoding='utf-8'))['Baseline ResNet-18']['macro_f1']
    historic=[baseline]+[json.loads((hist/m/'training_summary.json').read_text(encoding='utf-8'))['best_validation_macro_f1'] for m in ('quality_aug','multiscale','attention_fusion','residual_multiscale')]
    prior=json.loads((hist/'experiment8b/comparison.json').read_text(encoding='utf-8'))
    historic += [prior['models'][m]['clean_macro_f1']['mean'] for m in ('baseline','spatial_region')]
    labels=['Historical\nbaseline','Historical\nquality aug.','Historical\nmulti-scale','Historical\nattention','Historical\nresidual MS','8B baseline\nmean','8B SRF\nmean']
    values=historic+[mean(float(pick(selected,seed=s,model=c[0],augmentation=c[1])['macro_f1']) for s in SEEDS) for c in CELLS]
    fig,ax=plt.subplots(figsize=(14,5));ax.bar(range(len(values)),values,color=['#93a7bb']*7+[COLORS[c] for c in CELLS]);ax.set_xticks(range(len(values)),labels+[LABEL[c] for c in CELLS],rotation=25,ha='right');ax.set_ylim(0,1);ax.set_ylabel('Validation macro F1');ax.set_title('Historical context and 9B means — unmatched experiments');ax.grid(axis='y',alpha=.2);save(fig,'13_historical_context')
    fig,ax=plt.subplots(figsize=(7,5))
    for cell in CELLS:
        xs=[];ys=[]
        for seed in SEEDS:
            r=pick(selected,seed=seed,model=cell[0],augmentation=cell[1]);x=float(r['macro_f1']);y=float(r['mean_corrupted_macro_f1']);xs.append(x);ys.append(y);ax.scatter(x,y,color=COLORS[cell],alpha=.6,marker='x');ax.annotate(str(seed),(x,y),xytext=(3,3),textcoords='offset points',fontsize=7)
        ax.scatter(mean(xs),mean(ys),s=60,color=COLORS[cell],label=LABEL[cell])
    ax.set_xlabel('Clean validation macro F1');ax.set_ylabel('Mean macro F1 over 12 corruptions');ax.set_title('Clean / corruption trade-off · crosses are seeds');ax.legend();ax.grid(alpha=.2);save(fig,'14_clean_robust_tradeoff')
    print(f'Wrote 15 PNG and 15 SVG figures to {out}')


if __name__=='__main__':main()
