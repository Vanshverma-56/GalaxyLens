import pytest
from scripts.gz2_pilot_selection import rank
from scripts.gz2_reserve_evaluate import validate_rows,validate_manifest

def rows():
    out=[]
    for group,label,n in [('pilot','smooth',20),('pilot','featured',20),('reserve','smooth',100),('reserve','featured',100)]:
        for _ in range(n):
            i=str(len(out));out.append({'group':group,'label':label,'dr7objid':i,'asset_id':i,'rank':rank(i)})
    return out

def test_reserve_balanced_and_disjoint():
    data=rows();assert len(validate_rows(data))==200
    data[-1]['dr7objid']=data[0]['dr7objid'];data[-1]['rank']=rank(data[-1]['dr7objid'])
    with pytest.raises(ValueError,match='overlapping'):validate_rows(data)

def test_incomplete_manifest_fails_with_missing_ids(tmp_path):
    data=validate_rows(rows())
    with pytest.raises(ValueError,match='missing='):validate_manifest(data,{'complete':False,'images':[]},tmp_path)
