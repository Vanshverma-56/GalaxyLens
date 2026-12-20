#!/usr/bin/env python
"""Opt-in, training-only real-cache feasibility; no checkpoints or validation."""
import importlib.util
import json
import os
import subprocess
import time
from datetime import datetime
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from galaxylens.data import Galaxy10H5Dataset
from galaxylens.model import ARCHITECTURES
try:
    from scripts import experiment8b as common
    from scripts.experiment9b_data import EpochSampler, SeededImages
except ModuleNotFoundError:
    import experiment8b as common
    from experiment9b_data import EpochSampler, SeededImages


def main():
    common.preflight()
    out=Path('data/cache/verification/experiment9b_feasibility')/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True,exist_ok=False)
    spec=importlib.util.spec_from_file_location('e9b_evidence',Path('reports/experiments/experiment9b/benchmark_evidence/galaxylens_e9_feasibility.py'))
    evidence=importlib.util.module_from_spec(spec);spec.loader.exec_module(evidence)
    indices=common.read_json('data/splits/split_seed42.json')['indices']['train']
    for architecture in ('torchvision_resnet18','spatial_region_resnet18'):
        for workers in (2,4):
            torch.manual_seed(42);torch.cuda.manual_seed_all(42);torch.set_num_threads(4)
            torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
            ds=SeededImages(Galaxy10H5Dataset('data/raw/Galaxy10_DECals.h5',indices,None),indices,42,True)
            loader=DataLoader(ds,batch_size=32,sampler=EpochSampler(len(ds),42),num_workers=workers,
                              persistent_workers=True,prefetch_factor=2,pin_memory=True,
                              generator=torch.Generator().manual_seed(42))
            model=ARCHITECTURES[architecture](pretrained=True).cuda().train()
            optim=torch.optim.AdamW(model.parameters(),lr=.0003,weight_decay=.0001)
            sampler=evidence.Sampler();sampler.start(); monitor_path=out/f'{architecture}_{workers}_counters.csv'
            # System-wide Windows counters; the OS flushes the output on normal termination.
            monitor=subprocess.Popen(['typeperf',r'\Memory\Pages Input/sec',r'\Memory\Available MBytes',
                       r'\PhysicalDisk(_Total)\Disk Read Bytes/sec',r'\PhysicalDisk(_Total)\Avg. Disk sec/Read',
                       '-si','1','-sc','30','-o',str(monitor_path)],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
            it=None
            try:
                start=time.perf_counter();it=iter(loader);x,y=next(it);startup=time.perf_counter()-start
                sampler.pids=[os.getpid()]+[w.pid for w in it._workers]
                def step(x,y):
                    x=x.cuda(non_blocking=True);y=y.cuda(non_blocking=True);optim.zero_grad(set_to_none=True)
                    loss=torch.nn.functional.cross_entropy(model(x),y);loss.backward();optim.step();return loss.detach()
                step(x,y)
                for _ in range(3):x,y=next(it);step(x,y)
                torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats(); waits=[];events=[];total=torch.zeros((),device='cuda',dtype=torch.float64)
                start=time.perf_counter()
                for _ in range(24):
                    t=time.perf_counter();x,y=next(it);waits.append(time.perf_counter()-t)
                    a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True);a.record();loss=step(x,y);b.record();events.append((a,b));total+=loss.to(torch.float64)*len(y)
                loss_mean=total.item()/(24*32);seconds=time.perf_counter()-start
                sampler.finish()
                try: counter_exit=monitor.wait(timeout=35)
                except subprocess.TimeoutExpired:
                    monitor.terminate();monitor.wait(timeout=10);counter_exit=None
                result={'architecture':architecture,'workers':workers,'split':'train','training_batches':28,
                    'measured_batches':24,'startup_seconds':startup,'seconds':seconds,'images_per_second':24*32/seconds,
                    'data_wait_seconds':sum(waits),'gpu_seconds':sum(a.elapsed_time(b) for a,b in events)/1000,
                    'mean_loss':loss_mean,'gpu_peak_allocated_bytes':torch.cuda.max_memory_allocated(),
                    'gpu_peak_reserved_bytes':torch.cuda.max_memory_reserved(),'resource_samples':sampler.samples,
                    'resource_sample_format':['system_used_bytes','summed_process_working_sets_bytes','system_cpu_percent','gpu_utilization_percent_and_temperature_c'],
                    'counter_file':str(monitor_path),'counter_exit_code':counter_exit,
                    'counter_note':'System-wide 30-second capture includes startup/idle; absent data or nonzero/empty exit means unavailable.'}
                with (out/f'{architecture}_{workers}.json').open('x',encoding='utf-8') as f:json.dump(result,f,indent=2)
                print(json.dumps(result),flush=True)
            finally:
                sampler.finish()
                if monitor.poll() is None: monitor.terminate();monitor.wait(timeout=10)
                del loader,it,model,optim;torch.cuda.empty_cache()
    print('FEASIBILITY COMPLETE:',out,flush=True)


if __name__=='__main__':main()
