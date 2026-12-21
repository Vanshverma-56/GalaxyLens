#!/usr/bin/env python
"""Summarize Task 1 conflicts without interpreting their cause or evaluating a model."""
import csv
import gzip
import json
from collections import Counter
from datetime import datetime, timezone
try:
    from scripts import gz2_filter_audit as f
except ModuleNotFoundError:
    import gz2_filter_audit as f


def main():
    prior=json.loads(f.MATCH_SUMMARY.read_text(encoding='utf-8'))
    if f.sha(f.CAT)!=prior['catalog_sha256']:raise ValueError('Catalogue hash differs from prior audit')
    sw=f.PREFIX+'a01_smooth_weighted_fraction';fw=f.PREFIX+'a02_features_or_disk_weighted_fraction'
    sf=f.PREFIX+'a01_smooth_flag';ff=f.PREFIX+'a02_features_or_disk_flag'
    stats=Counter();examples=[]
    with gzip.open(f.CAT,'rt',encoding='utf-8-sig',newline='') as stream:
        for row in csv.DictReader(stream):
            if row['sample']!='original':continue
            stats['original_rows']+=1
            if f.classify(row)!='conflicting_high_consensus':continue
            stats['conflict_rows']+=1
            smooth=float(row[f.SMOOTH]);featured=float(row[f.FEATURED]);a=float(row[sw]);b=float(row[fw])
            stats['smooth_debiased_equals_weighted_1e-6']+=abs(smooth-a)<=1e-6
            stats['featured_debiased_equals_weighted_1e-6']+=abs(featured-b)<=1e-6
            stats['weighted_smooth_at_least_0_8']+=a>=.8;stats['weighted_featured_at_least_0_8']+=b>=.8
            stats['weighted_both_at_least_0_8']+=a>=.8 and b>=.8
            stats[f'clean_flags_smooth_{row[sf]}_featured_{row[ff]}']+=1
            if len(examples)<3:examples.append({'dr7objid':row['dr7objid'],'task1_counts':[int(row[k]) for k in f.COUNT],
                'smooth_weighted':a,'featured_weighted':b,'smooth_debiased':smooth,'featured_debiased':featured,
                'smooth_flag':row[sf],'featured_flag':row[ff]})
    result={'created_utc':datetime.now(timezone.utc).isoformat(),'catalog_sha256':f.sha(f.CAT),'counts':dict(stats),
            'examples':examples,'note':'Observed column relationships only; the cause of conflicting debiased values is not established.'}
    out=f.ROOT/('debias_investigation_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'));out.mkdir(parents=True,exist_ok=False)
    with (out/'summary.json').open('x',encoding='utf-8') as stream:json.dump(result,stream,indent=2)
    print(json.dumps(result,indent=2));print('OUTPUT',out)


if __name__=='__main__':main()
