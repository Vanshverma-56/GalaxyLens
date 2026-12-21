#!/usr/bin/env python
"""Retrieve only two published-example JPEGs via ZIP byte ranges, never the full archive."""
import csv
import hashlib
import io
import json
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

URL='https://zenodo.org/records/3565489/files/images_gz2.zip?download=1'
SIZE=3353409422
LIMIT=64*1024*1024
ASSETS=('3','16')


class RangeReader(io.RawIOBase):
    def __init__(self):self.position=0;self.transferred=0;self.requests=[]
    def readable(self):return True
    def seekable(self):return True
    def tell(self):return self.position
    def seek(self,offset,whence=0):
        self.position=offset if whence==0 else self.position+offset if whence==1 else SIZE+offset
        if self.position<0:raise ValueError('Negative seek')
        return self.position
    def read(self,n=-1):
        if n<0:n=SIZE-self.position
        n=min(n,SIZE-self.position)
        if n<=0:return b''
        if self.transferred+n>LIMIT:raise ValueError('Range limit exceeded; refusing full download')
        start=self.position;end=start+n-1
        req=urllib.request.Request(URL,headers={'Range':f'bytes={start}-{end}','Accept-Encoding':'identity'})
        with urllib.request.urlopen(req,timeout=90) as response:
            if response.status!=206 or response.headers.get('Content-Range')!=f'bytes {start}-{end}/{SIZE}':
                raise ValueError('Server ignored or changed byte range; refusing download')
            data=response.read(n+1)
        if len(data)!=n:raise ValueError('Truncated range')
        self.position+=n;self.transferred+=n;self.requests.append({'start':start,'end':end,'bytes':n})
        return data


def main():
    mapping={}
    with open('data/cache/gz2_metadata/gz2_filename_mapping.csv',encoding='utf-8-sig',newline='') as f:
        for row in csv.DictReader(f):
            if row['asset_id'] in ASSETS:
                if row['sample']!='original' or row['asset_id'] in mapping:raise ValueError('Unexpected mapping')
                mapping[row['asset_id']]=row['objid']
    if set(mapping)!=set(ASSETS):raise ValueError('Missing mapping records')
    reader=RangeReader();found={}
    with zipfile.ZipFile(reader) as archive:
        for info in archive.infolist():
            for asset in ASSETS:
                if info.filename.replace('\\','/').rsplit('/',1)[-1]==asset+'.jpg':
                    if asset in found:raise ValueError('Duplicate ZIP basename')
                    if info.file_size>5*1024*1024:raise ValueError('Unexpected image size')
                    found[asset]=info
        if set(found)!=set(ASSETS):raise ValueError('Missing requested JPEG in archive')
        # zipfile validates each member's CRC while reading.
        images={asset:archive.read(found[asset]) for asset in ASSETS}
    out=Path('data/cache/gz2_metadata')/('image_spotcheck_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir(parents=True,exist_ok=False);rows=[]
    for asset in ASSETS:
        info=found[asset];data=images[asset];target=out/(asset+'.jpg')
        with target.open('xb') as f:f.write(data)
        rows.append({'asset_id':asset,'dr7objid':mapping[asset],'sample':'original','archive_path':info.filename,
                     'image_bytes':len(data),'sha256':hashlib.sha256(data).hexdigest(),'zip_crc32':f'{info.CRC:08x}'})
    report={'created_utc':datetime.now(timezone.utc).isoformat(),'url':URL,'archive_size':SIZE,'archive_md5_published':'bc647032d31e50c798770cf4430525c7',
            'download_limit_bytes':LIMIT,'total_range_bytes':reader.transferred,'ranges':reader.requests,'images':rows,
            'note':'Example assets only; ZIP member CRC checked. This does not verify archive-wide completeness or independently establish sky-object identity.'}
    with (out/'manifest.json').open('x',encoding='utf-8') as f:json.dump(report,f,indent=2)
    print(json.dumps(report,indent=2));print('OUTPUT',out)


if __name__=='__main__':main()
