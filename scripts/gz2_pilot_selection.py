"""Reproducible GZ2 pilot selection and archived JPEG retrieval; no model inference."""
import csv, gzip, hashlib, json, zipfile
from pathlib import Path
import h5py
import numpy as np
from scripts import gz2_filter_audit as filt, gz2_footprint_audit as footprint
from scripts.gz2_image_spotcheck import RangeReader, URL, SIZE

ROOT=Path('data/cache/gz2_metadata/pilot_v1')
SALT='galaxylens-gz2-pilot-v1-20261221'

def rank(objid):
    return hashlib.sha256((SALT+':'+str(objid)).encode()).hexdigest()

def select(rows, n_pilot=20, n_reserve=100):
    output=[]
    for label in ('smooth','featured'):
        ordered=sorted((r for r in rows if r['label']==label),key=lambda r:(rank(r['dr7objid']),r['dr7objid']))
        if len(ordered)<n_pilot+n_reserve: raise ValueError('Insufficient eligible rows')
        for i,row in enumerate(ordered[:n_pilot+n_reserve]):
            output.append(dict(row,group='pilot' if i<n_pilot else 'reserve',rank=rank(row['dr7objid'])))
    if len({r['dr7objid'] for r in output})!=len(output): raise ValueError('Duplicate object ID')
    return output

def generate():
    prior=json.loads(filt.MATCH_SUMMARY.read_text(encoding='utf-8'))
    if filt.sha(filt.CAT)!=prior['catalog_sha256'] or filt.sha(filt.MAPPING)!=prior['mapping_sha256']: raise ValueError('Metadata hash mismatch')
    with filt.MATCH.open(encoding='utf-8',newline='') as f: matches=list(csv.DictReader(f))
    rows=[]
    with gzip.open(filt.CAT,'rt',encoding='utf-8-sig',newline='') as f:
        for row in csv.DictReader(f):
            if row['sample']!='original':continue
            i=len(rows)
            if i>=len(matches) or row['dr7objid']!=matches[i]['dr7objid']:raise ValueError('Catalogue join/order mismatch')
            m=matches[i];rows.append({'dr7objid':row['dr7objid'],'asset_id':m['asset_id'],'ra':row['ra'],'dec':row['dec'],'label':filt.classify(row)})
    if len(rows)!=len(matches):raise ValueError('Candidate count mismatch')
    with h5py.File(filt.REF,'r') as f:
        ra=np.asarray(f['ra'][:],dtype='<f8');dec=np.asarray(f['dec'][:],dtype='<f8');px=np.asarray(f['pxscale'][:],dtype='<f8')
    if len(ra)!=17736 or hashlib.sha256(ra.tobytes()).hexdigest()!=prior['galaxy10_ra_float64_le_sha256'] or hashlib.sha256(dec.tobytes()).hexdigest()!=prior['galaxy10_dec_float64_le_sha256'] or hashlib.sha256(px.tobytes()).hexdigest()!='23348299f18a68a0d9f045bc9851f72b918b46107efae732d8fb388cc12ada63': raise ValueError('Reference metadata mismatch')
    covered,_=footprint.covered_candidates(ra,dec,px,[float(r['ra']) for r in rows],[float(r['dec']) for r in rows])
    chosen=select([r for r,c in zip(rows,covered) if not c])
    ROOT.mkdir(parents=True,exist_ok=False)
    with (ROOT/'selection.csv').open('x',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(chosen[0]));w.writeheader();w.writerows(chosen)
    meta={'salt':SALT,'pilot_per_class':20,'reserve_per_class':100,'selection_sha256':filt.sha(ROOT/'selection.csv'),'catalog_sha256':filt.sha(filt.CAT),'mapping_sha256':filt.sha(filt.MAPPING),'matches_sha256':filt.sha(filt.MATCH),'note':'Draft metadata selection, not frozen; conflicts excluded and overlap independence unproven.'}
    (ROOT/'selection_metadata.json').write_text(json.dumps(meta,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(meta,indent=2))

def download(group='pilot',limit=None):
    meta=json.loads((ROOT/'selection_metadata.json').read_text(encoding='utf-8'))
    if filt.sha(ROOT/'selection.csv')!=meta['selection_sha256']:raise ValueError('Selection hash mismatch')
    with (ROOT/'selection.csv').open(encoding='utf-8',newline='') as f: rows=[r for r in csv.DictReader(f) if r['group']==group]
    if limit is not None:
        if limit != 10: raise ValueError('Sample must contain five objects per class')
        rows=[r for label in ('smooth','featured') for r in [x for x in rows if x['label']==label][:5]]
    wanted={r['asset_id']:r for r in rows}; reader=RangeReader(); found={};results=[]
    folder=ROOT/('images_'+group+('_sample' if limit is not None else ''))
    folder.mkdir(parents=True,exist_ok=False)
    try:
        with zipfile.ZipFile(reader) as z:
            for info in z.infolist():
                name=info.filename.replace('\\','/'); stem=name.rsplit('/',1)[-1]
                if stem.endswith('.jpg') and stem[:-4] in wanted:
                    asset=stem[:-4]
                    if asset in found:raise ValueError('Duplicate archive asset')
                    found[asset]=info
            for asset,row in wanted.items():
                try:
                    if asset not in found:raise FileNotFoundError('Missing archive member')
                    info=found[asset]
                    if info.file_size>5*1024*1024:raise ValueError('Image too large')
                    data=z.read(info); target=folder/(asset+'.jpg');target.write_bytes(data)
                    results.append(dict(row,status='ok',archive_path=info.filename,bytes=len(data),sha256=hashlib.sha256(data).hexdigest(),crc32=f'{info.CRC:08x}'))
                except Exception as exc:results.append(dict(row,status='error',error=str(exc)))
    finally:
        report={'url':URL,'archive_size':SIZE,'range_bytes':reader.transferred,'ranges':reader.requests,'images':results,'complete':len(results)==len(rows) and all(r['status']=='ok' for r in results),'note':'ZIP CRC checks establish archive member integrity, not object identity.'}
        (folder/'manifest.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'requested':len(rows),'success':sum(r['status']=='ok' for r in results),'transferred':reader.transferred,'output':str(folder)},indent=2))

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('action',choices=('select','sample','download'))
    a=p.parse_args()
    if a.action=='select':generate()
    else:download(limit=10 if a.action=='sample' else None)
