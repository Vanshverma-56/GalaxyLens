#!/usr/bin/env python
"""Metadata-only conservative screen around approximate Galaxy10 cutout footprints."""
import csv
import gzip
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import h5py
import numpy as np
from scipy.spatial import cKDTree
from galaxylens.sky_match import unit_vectors
try:
    from scripts import gz2_filter_audit as filt
except ModuleNotFoundError:
    import gz2_filter_audit as filt


def covered_candidates(ref_ra,ref_dec,pxscale,candidate_ra,candidate_dec,margin_arcsec=5.0):
    """Candidates inside circumscribed Galaxy10 cutout circles, including margin."""
    reference,valid_ref=unit_vectors(ref_ra,ref_dec);candidate,valid_candidate=unit_vectors(candidate_ra,candidate_dec)
    px=np.asarray(pxscale,dtype=np.float64)
    if not valid_ref.all() or not valid_candidate.all() or px.shape!=(len(reference),) or not np.isfinite(px).all() or (px<=0).any():
        raise ValueError('Invalid coordinates or pixel scales')
    if not np.isfinite(margin_arcsec) or margin_arcsec<0:raise ValueError('Invalid margin')
    radius=np.sqrt(2)*128*px+margin_arcsec
    if (radius>=180*3600).any():raise ValueError('Implausible footprint radius')
    chord=2*np.sin(np.deg2rad(radius/3600)/2)
    neighbors=cKDTree(candidate).query_ball_point(reference,chord)
    covered=np.zeros(len(candidate),dtype=bool)
    for group in neighbors:covered[group]=True
    return covered,radius


def main():
    prior=json.loads(filt.MATCH_SUMMARY.read_text(encoding='utf-8'))
    if filt.sha(filt.CAT)!=prior['catalog_sha256'] or filt.sha(filt.MAPPING)!=prior['mapping_sha256']:
        raise ValueError('Catalogue or mapping differs from prior audit')
    with filt.MATCH.open(encoding='utf-8',newline='') as f:matches=list(csv.DictReader(f))
    ids=[];labels=[]
    with gzip.open(filt.CAT,'rt',encoding='utf-8-sig',newline='') as f:
        for row in csv.DictReader(f):
            if row['sample']!='original':continue
            i=len(ids)
            if i>=len(matches) or row['dr7objid']!=matches[i]['dr7objid']:raise ValueError('Candidate order mismatch')
            ids.append(row['dr7objid']);labels.append(filt.classify(row))
    if len(ids)!=len(matches):raise ValueError('Candidate count mismatch')
    with h5py.File(filt.REF,'r') as f:
        ra=np.asarray(f['ra'][:],dtype='<f8');dec=np.asarray(f['dec'][:],dtype='<f8');px=np.asarray(f['pxscale'][:],dtype='<f8')
    if len(ra)!=17736 or hashlib.sha256(ra.tobytes()).hexdigest()!=prior['galaxy10_ra_float64_le_sha256'] or hashlib.sha256(dec.tobytes()).hexdigest()!=prior['galaxy10_dec_float64_le_sha256']:
        raise ValueError('Reference coordinates mismatch')
    candidate_ra=[float(row['candidate_ra_deg']) for row in matches];candidate_dec=[float(row['candidate_dec_deg']) for row in matches]
    covered,radii=covered_candidates(ra,dec,px,candidate_ra,candidate_dec)
    kept=Counter(label for label,hit in zip(labels,covered) if label in ('smooth','featured') and not hit)
    removed=Counter(label for label,hit in zip(labels,covered) if label in ('smooth','featured') and hit)
    result={'created_utc':datetime.now(timezone.utc).isoformat(),'reference_pxscale_sha256':hashlib.sha256(px.tobytes()).hexdigest(),
      'catalog_sha256':filt.sha(filt.CAT),'prior_matches_sha256':filt.sha(filt.MATCH),'reference_rows':len(ra),'candidate_rows':len(ids),
      'radius_rule':'128 * sqrt(2) * Galaxy10 pxscale arcsec + 5 arcsec margin',
      'radius_arcsec_min':float(radii.min()),'radius_arcsec_max':float(radii.max()),
      'candidate_centres_in_any_reference_circle':int(covered.sum()),'high_consensus_removed_by_label':dict(removed),
      'high_consensus_retained_by_label':dict(kept),
      'limitation':'Approximate Galaxy10 square circumscribed by a circle; candidate footprint and exact WCS unknown, so not a complete footprint-overlap test.'}
    out=filt.ROOT/('footprint_audit_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'));out.mkdir(parents=True,exist_ok=False)
    with (out/'summary.json').open('x',encoding='utf-8') as f:json.dump(result,f,indent=2,allow_nan=False)
    print(json.dumps(result,indent=2));print('OUTPUT',out)


if __name__=='__main__':main()
