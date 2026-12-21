#!/usr/bin/env python
"""Audit official GZ2 metadata and match catalogue positions to all Galaxy10 coordinates."""
import csv
import gzip
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import h5py
import numpy as np
from galaxylens.sky_match import match_coordinates

MAPPING=Path('data/cache/gz2_metadata/gz2_filename_mapping.csv')
CATALOG=Path('data/cache/gz2_metadata/gz2_hart16.csv.gz')
GALAXY10=Path('data/raw/Galaxy10_DECals.h5')
ROOT=Path('data/cache/gz2_metadata')


def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def audit():
    mapping={}; objids=Counter();samples=Counter();assets=Counter()
    with MAPPING.open(encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f);mapping_columns=reader.fieldnames
        for row in reader:
            key=(row['objid'],row['sample'])
            if key in mapping: raise ValueError(f'Duplicate filename mapping key: {key}')
            mapping[key]=row['asset_id'];objids[row['objid']]+=1;samples[row['sample']]+=1;assets[row['asset_id']]+=1
    rows=[];catalog_samples=Counter();catalog_keys=Counter();missing=0
    with gzip.open(CATALOG,'rt',encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f);catalog_columns=reader.fieldnames
        for row in reader:
            sample=row['sample'];catalog_samples[sample]+=1;key=(row['dr7objid'],sample);catalog_keys[key]+=1
            if sample!='original':continue
            if key not in mapping:missing+=1;continue
            try:ra=float(row['ra']);dec=float(row['dec'])
            except ValueError:ra=dec=float('nan')
            rows.append((row['dr7objid'],mapping[key],ra,dec))
    with h5py.File(GALAXY10,'r') as f:
        ra=np.asarray(f['ra'][:],dtype='<f8');dec=np.asarray(f['dec'][:],dtype='<f8')
    if ra.shape!=(17736,) or dec.shape!=(17736,):raise ValueError('Galaxy10 coordinate count differs from 17736')
    matches,radii=match_coordinates(ra,dec,[r[2] for r in rows],[r[3] for r in rows])
    out=ROOT/('audit_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'));out.mkdir(parents=True,exist_ok=False)
    with (out/'candidate_matches.csv').open('x',encoding='utf-8',newline='') as f:
        w=csv.writer(f);w.writerow(['dr7objid','sample','asset_id','candidate_ra_deg','candidate_dec_deg','coordinate_valid','reference_count_within_2arcsec','reference_indices_and_separations_arcsec','ambiguous_2arcsec'])
        for row,result in zip(rows,matches):w.writerow([row[0],'original',row[1],row[2],row[3],result['valid'],len(result['matches']),json.dumps(result['matches']),result['ambiguous']])
    report={'created_utc':datetime.now(timezone.utc).isoformat(),'mapping_sha256':sha(MAPPING),'catalog_sha256':sha(CATALOG),
      'galaxy10_coordinate_count':len(ra),'galaxy10_ra_float64_le_sha256':hashlib.sha256(ra.tobytes()).hexdigest(),
      'galaxy10_dec_float64_le_sha256':hashlib.sha256(dec.tobytes()).hexdigest(),
      'mapping_columns':mapping_columns,'catalog_columns':catalog_columns,'mapping_rows':len(mapping),
      'mapping_samples':dict(samples),'mapping_duplicate_object_ids':sum(v>1 for v in objids.values()),
      'mapping_duplicate_asset_ids':sum(v>1 for v in assets.values()),'catalog_rows':sum(catalog_samples.values()),
      'catalog_samples':dict(catalog_samples),'catalog_duplicate_object_sample_keys':sum(v>1 for v in catalog_keys.values()),
      'original_catalog_rows_missing_mapping':missing,'original_joined_candidate_rows':len(rows),
      'invalid_candidate_coordinates':sum(not x['valid'] for x in matches),
      'ambiguous_candidate_rows_2arcsec':sum(x['ambiguous'] for x in matches),'radii_arcsec':radii,
      'notes':'Original-sample catalogue rows with filename mapping only. Filename availability within image ZIP was not checked. Positions alone cannot exclude blends, extended cutout overlap, or unseen duplicate identities. 2 arcsec is provisional; ambiguous rows require review.'}
    with (out/'summary.json').open('x',encoding='utf-8') as f:json.dump(report,f,indent=2,allow_nan=False)
    print(json.dumps({k:v for k,v in report.items() if k!='catalog_columns'},indent=2));print('OUTPUT',out)


if __name__=='__main__':audit()
