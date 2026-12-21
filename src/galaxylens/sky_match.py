"""Spherical coordinate matching; no images or model inference are involved."""
import numpy as np
from scipy.spatial import cKDTree


def unit_vectors(ra, dec):
    ra=np.asarray(ra,dtype=np.float64);dec=np.asarray(dec,dtype=np.float64)
    if ra.shape!=dec.shape or ra.ndim!=1: raise ValueError('Expected one-dimensional matching coordinate arrays')
    valid=np.isfinite(ra)&np.isfinite(dec)&(ra>=0)&(ra<360)&(dec>=-90)&(dec<=90)
    r=np.deg2rad(ra[valid]);d=np.deg2rad(dec[valid]);c=np.cos(d)
    return np.column_stack((c*np.cos(r),c*np.sin(r),np.sin(d))),valid


def match_coordinates(reference_ra,reference_dec,candidate_ra,candidate_dec,radii=(1,2,3,5),primary=2):
    """Return all nearby reference indices, including ambiguity at the primary radius."""
    reference,ref_valid=unit_vectors(reference_ra,reference_dec)
    candidate,cand_valid=unit_vectors(candidate_ra,candidate_dec)
    if not ref_valid.all():raise ValueError('Reference contains invalid coordinates')
    if primary not in radii or any(not np.isfinite(r) or r<=0 or r>=180*3600 for r in radii):raise ValueError('Invalid radii')
    tree=cKDTree(reference);candidate_indices=np.flatnonzero(cand_valid)
    neighborhoods={r:tree.query_ball_point(candidate,2*np.sin(np.deg2rad(r/3600)/2)) for r in radii}
    reverse=np.zeros(len(reference),dtype=np.int64)
    for refs in neighborhoods[primary]:
        for ref in refs:reverse[ref]+=1
    result=[{'valid':False,'matches':[],'ambiguous':False} for _ in range(len(cand_valid))]
    for j,index in enumerate(candidate_indices):
        refs=neighborhoods[primary][j]
        ordered=sorted(((int(k),float(2*np.arcsin(min(1.0,np.linalg.norm(candidate[j]-reference[k])/2))*180/np.pi*3600)) for k in refs),key=lambda x:(x[1],x[0]))
        result[index]={'valid':True,'matches':ordered,'ambiguous':len(refs)>1 or any(reverse[k]>1 for k in refs)}
    summary={str(r):{'candidate_rows_with_match':sum(bool(v) for v in neighborhoods[r]),
                     'pair_count':sum(len(v) for v in neighborhoods[r]),
                     'reference_objects_with_match':len({k for v in neighborhoods[r] for k in v})} for r in radii}
    return result,summary
