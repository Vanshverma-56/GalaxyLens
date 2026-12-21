#!/usr/bin/env python
"""Count draft GZ2 label and positional filters; no model evaluation."""
import csv
import gzip
import hashlib
import json
import math
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import h5py
import numpy as np
from galaxylens.sky_match import match_coordinates

ROOT=Path('data/cache/gz2_metadata')
CAT=ROOT/'gz2_hart16.csv.gz'
MATCH=ROOT/'audit_20261221_164716_763588/candidate_matches.csv'
MATCH_SUMMARY=MATCH.parent/'summary.json'
MAPPING=ROOT/'gz2_filename_mapping.csv'
REF=Path('data/raw/Galaxy10_DECals.h5')
PREFIX='t01_smooth_or_features_'
COUNT=[PREFIX+x+'_count' for x in ('a01_smooth','a02_features_or_disk','a03_star_or_artifact')]
SMOOTH=PREFIX+'a01_smooth_debiased'
FEATURED=PREFIX+'a02_features_or_disk_debiased'
ARTIFACT=PREFIX+'a03_star_or_artifact_fraction'


def classify(row):
    try:
        votes=[int(row[k]) for k in COUNT]
        values=[float(row[k]) for k in (SMOOTH,FEATURED,ARTIFACT)]
    except (ValueError,TypeError,KeyError):return 'missing_or_unparseable'
    if any(v<0 for v in votes) or any(not math.isfinite(v) or v<0 or v>1 for v in values):return 'invalid_or_missing'
    if sum(votes)<20:return 'fewer_than_20_votes'
    smooth,featured,artifact=values
    if artifact>0.2:return 'artifact_fraction_above_0.2'
    a=smooth>=0.8;b=featured>=0.8
    if a and b:return 'conflicting_high_consensus'
    if a:return 'smooth'
    if b:return 'featured'
    return 'low_consensus'


def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def main():
    prior=json.loads(MATCH_SUMMARY.read_text(encoding='utf-8'))
    if sha(CAT)!=prior['catalog_sha256'] or sha(MAPPING)!=prior['mapping_sha256']:
        raise ValueError('Metadata differs from the recorded cross-match inputs')
    with MATCH.open(encoding='utf-8',newline='') as f:matches=list(csv.DictReader(f))
    records=[]; fields={k:Counter() for k in COUNT+[SMOOTH,FEATURED,ARTIFACT]}
    with gzip.open(CAT,'rt',encoding='utf-8-sig',newline='') as f:
        for row in csv.DictReader(f):
            if row['sample']!='original':continue
            i=len(records)
            if i>=len(matches) or row['dr7objid']!=matches[i]['dr7objid']:raise ValueError('Catalogue/match ordering or join differs')
            for key in fields:
                try:
                    v=float(row[key]);bucket='finite_in_range' if math.isfinite(v) and (key in COUNT and v>=0 or key not in COUNT and 0<=v<=1) else 'nonfinite_or_out_of_range'
                except (ValueError,TypeError):bucket='empty_or_unparseable'
                fields[key][bucket]+=1
                if bucket!='finite_in_range':fields[key]['example:'+str(row[key])]+=1
            records.append((row['dr7objid'],float(row['ra']),float(row['dec']),classify(row)))
    if len(records)!=len(matches):raise ValueError('Catalogue/match count differs')
    with h5py.File(REF,'r') as f:ra=f['ra'][:];dec=f['dec'][:]
    if len(ra)!=17736 or len(dec)!=17736:raise ValueError('Unexpected Galaxy10 coordinate count')
    if hashlib.sha256(np.asarray(ra,dtype='<f8').tobytes()).hexdigest()!=prior['galaxy10_ra_float64_le_sha256'] or hashlib.sha256(np.asarray(dec,dtype='<f8').tobytes()).hexdigest()!=prior['galaxy10_dec_float64_le_sha256']:
        raise ValueError('Reference coordinates differ from the recorded cross-match inputs')
    five,radii=match_coordinates(ra,dec,[x[1] for x in records],[x[2] for x in records],primary=5)
    labels=Counter(r[3] for r in records)
    counts={};
    for radius in (1,2,3,5):
        matched_count=radii[str(radius)]['candidate_rows_with_match']
        counts[str(radius)]={'excluded_within_radius':matched_count,'no_match_within_radius':len(records)-matched_count}
    accepted=Counter();overlap=Counter();ambiguity=Counter(); stages=Counter()
    label_sensitivity={str(radius):Counter() for radius in (1,2,3,5)}
    for r,near,old in zip(records,five,matches):
        label=r[3]; n2=int(old['reference_count_within_2arcsec']); n5=len(near['matches'])
        if n2 != sum(distance<=2 for _,distance in near['matches']):raise ValueError('Prior 2-arcsecond match differs from recomputation')
        stages[label]+=1
        if label in ('smooth','featured'):
            for radius in (1,2,3,5):
                if not any(distance<=radius for _,distance in near['matches']):label_sensitivity[str(radius)][label]+=1
            overlap['eligible_before_overlap']+=1;overlap['eligible_within_2arcsec']+=bool(n2);overlap['eligible_within_5arcsec']+=bool(n5)
            ambiguity['eligible_ambiguous_2arcsec']+=old['ambiguous_2arcsec']=='True'
            ambiguity['eligible_ambiguous_5arcsec']+=near['ambiguous']
            if not n5:accepted[label]+=1
    report={'created_utc':datetime.now(timezone.utc).isoformat(),'catalog_sha256':sha(CAT),'prior_matches_sha256':sha(MATCH),
            'reference_coordinate_count':len(ra),'candidate_rows':len(records),'field_audit':{k:dict(v) for k,v in fields.items()},
            'all_candidate_ambiguous_2arcsec':sum(x['ambiguous_2arcsec']=='True' for x in matches),
            'all_candidate_ambiguous_5arcsec':sum(x['ambiguous'] for x in five),
            'label_filter_reasons':dict(labels),'overlap_radius_counts':counts,'high_consensus_overlap_counts':dict(overlap),
            'high_consensus_ambiguity_counts':dict(ambiguity),'draft_retained_by_label_after_5arcsec':dict(accepted),
            'draft_retained_by_label_by_radius':{k:dict(v) for k,v in label_sensitivity.items()},
            'note':'Preliminary metadata only: JPEG existence, source rights, mapping correctness, blends and object independence are not verified.'}
    output=ROOT/('filter_audit_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'));output.mkdir(parents=True,exist_ok=False)
    with (output/'summary.json').open('x',encoding='utf-8') as f:json.dump(report,f,indent=2,allow_nan=False)
    print(json.dumps(report,indent=2));print('OUTPUT',output)


if __name__=='__main__':main()
