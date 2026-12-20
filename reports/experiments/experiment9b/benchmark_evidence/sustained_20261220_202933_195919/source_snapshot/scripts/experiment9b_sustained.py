#!/usr/bin/env python
"""Opt-in 512-batch/architecture, four-worker, train-split-only feasibility."""
import csv
import importlib.util
import json
import os
import subprocess
import threading
import time
from datetime import datetime
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from galaxylens.model import ARCHITECTURES
try:
    from scripts import experiment8b as common
    from scripts.experiment9b_data import EpochSampler, IndexedCacheImages, SeededImages
except ModuleNotFoundError:
    import experiment8b as common
    from experiment9b_data import EpochSampler, IndexedCacheImages, SeededImages


class Counters:
    """Capture system-wide paging and disk counters in bounded typeperf calls."""
    def __init__(self,path):
        self.path=path;self.stop=threading.Event();self.errors=[];self.thread=threading.Thread(target=self.run,daemon=True)

    def run(self):
        cmd=['typeperf',r'\Memory\Pages Input/sec',r'\Memory\Available MBytes',
             r'\PhysicalDisk(_Total)\Disk Read Bytes/sec',r'\PhysicalDisk(_Total)\Avg. Disk sec/Read','-si','1','-sc','2']
        try:
            with self.path.open('x',newline='',encoding='utf-8') as f:
                writer=csv.writer(f);writer.writerow(['timestamp','pages_input_per_sec','available_mib','disk_read_bytes_per_sec','avg_disk_read_seconds'])
                while not self.stop.is_set():
                    result=subprocess.run(cmd,capture_output=True,text=True,timeout=10,check=True)
                    rows=list(csv.reader(result.stdout.splitlines()))
                    for row in rows:
                        if len(row)==5 and row[0] and not row[0].startswith('(PDH-CSV'):
                            writer.writerow(row);f.flush()
        except (OSError,subprocess.SubprocessError) as exc:
            self.errors.append(str(exc))

    def start(self):self.thread.start()
    def finish(self):self.stop.set();self.thread.join(timeout=12)


def throughput_change(intervals):
    first=intervals[0]['images_per_second'];last=intervals[-1]['images_per_second']
    return {'first_images_per_second':first,'last_images_per_second':last,
            'last_minus_first_fraction':(last-first)/first,
            'minimum_images_per_second':min(x['images_per_second'] for x in intervals),
            'note':'Descriptive change only; workload and contention can also affect intervals.'}


def main():
    common.preflight()
    out=Path('data/cache/verification/experiment9b_sustained')/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True,exist_ok=False)
    spec=importlib.util.spec_from_file_location('e9b_evidence',Path('reports/experiments/experiment9b/benchmark_evidence/galaxylens_e9_feasibility.py'))
    evidence=importlib.util.module_from_spec(spec);spec.loader.exec_module(evidence)
    class TimestampSampler(evidence.Sampler):
        def run(self):
            while not self.stop:
                used,cpu=evidence.system();usage=None
                if self.last:
                    delta=[x-y for x,y in zip(cpu,self.last)];total=delta[1]+delta[2]
                    usage=100*(1-delta[0]/total) if total else None
                self.last=cpu;working=[evidence.memory(pid) for pid in self.pids];gpu=None
                try:
                    values=subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu,temperature.gpu',
                           '--format=csv,noheader,nounits'],text=True,stderr=subprocess.DEVNULL,timeout=3).strip().splitlines()[0].split(',')
                    gpu=[float(values[0]),float(values[1])]
                except (OSError,subprocess.SubprocessError,ValueError,IndexError):pass
                self.samples.append({'timestamp_local':datetime.now().isoformat(),'system_used_bytes':used,
                    'summed_process_working_sets_bytes':sum(x for x in working if x is not None),
                    'system_cpu_percent':usage,'gpu_utilization_percent_and_temperature_c':gpu})
                time.sleep(.8)
    indices=common.read_json('data/splits/split_seed42.json')['indices']['train']
    for architecture in ('torchvision_resnet18','spatial_region_resnet18'):
        torch.manual_seed(42);torch.cuda.manual_seed_all(42);torch.set_num_threads(4)
        torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
        dataset=SeededImages(IndexedCacheImages(indices),indices,42,True)
        sampler=EpochSampler(len(dataset),42)
        loader=DataLoader(dataset,batch_size=32,sampler=sampler,num_workers=4,persistent_workers=True,prefetch_factor=2,
                          pin_memory=True,generator=torch.Generator().manual_seed(42))
        model=ARCHITECTURES[architecture](pretrained=True).cuda().train()
        optimizer=torch.optim.AdamW(model.parameters(),lr=.0003,weight_decay=.0001)
        resources=TimestampSampler(); counters=Counters(out/f'{architecture}_counters.csv');resources.start();counters.start();iterator=None
        try:
            started=datetime.now().isoformat();t=time.perf_counter();iterator=iter(loader);first=next(iterator);startup=time.perf_counter()-t
            resources.pids=[os.getpid()]+[w.pid for w in iterator._workers]
            def step(batch):
                x,y=batch;x=x.cuda(non_blocking=True);y=y.cuda(non_blocking=True);optimizer.zero_grad(set_to_none=True)
                loss=torch.nn.functional.cross_entropy(model(x),y);loss.backward();optimizer.step();return loss.detach(),len(y)
            step(first)
            for _ in range(3):step(next(iterator))
            torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();intervals=[]
            for interval in range(8):
                interval_start=datetime.now().isoformat();t=time.perf_counter();waiting=0.;images=0;loss_sum=torch.zeros((),device='cuda',dtype=torch.float64)
                for _ in range(64):
                    t0=time.perf_counter()
                    try:batch=next(iterator)
                    except StopIteration:
                        sampler.epoch+=1;iterator=iter(loader);batch=next(iterator)
                    waiting+=time.perf_counter()-t0;loss,n=step(batch);loss_sum+=loss.to(torch.float64)*n;images+=n
                mean_loss=loss_sum.item()/images;seconds=time.perf_counter()-t
                row={'interval':interval+1,'batches':64,'images':images,'seconds':seconds,
                     'images_per_second':images/seconds,'data_wait_seconds':waiting,'mean_loss':mean_loss,
                     'ending_sampler_epoch':sampler.epoch,'started_local':interval_start,'ended_local':datetime.now().isoformat()}
                intervals.append(row);print(architecture,json.dumps(row),flush=True)
            resources.finish();counters.finish()
            result={'architecture':architecture,'split':'train','workers':4,'prefetch_factor':2,'warmup_batches':4,
                    'measured_batches':512,'started_local':started,'ended_local':datetime.now().isoformat(),
                    'startup_seconds':startup,'intervals':intervals,'throughput_change':throughput_change(intervals),
                    'peak_gpu_allocated_bytes':torch.cuda.max_memory_allocated(),
                    'peak_gpu_reserved_bytes':torch.cuda.max_memory_reserved(),'resource_samples':resources.samples,
                    'resource_sample_note':'Samples are timestamped; summed working sets may count shared pages more than once.',
                    'counter_file':str(counters.path),'counter_errors':counters.errors,
                    'note':'Temporary model state only; system-wide counters and 64-batch interval timings.'}
            with (out/f'{architecture}.json').open('x',encoding='utf-8') as f:json.dump(result,f,indent=2)
        finally:
            resources.finish();counters.finish();del loader,iterator,model,optimizer;torch.cuda.empty_cache()
    print('SUSTAINED FEASIBILITY COMPLETE:',out,flush=True)


if __name__=='__main__':main()
