import numpy as np
import pytest
from scripts.gz2_pilot_selection import select
from scripts.gz2_pilot_evaluate import metrics

def test_deterministic_disjoint_selection():
    rows=[{'dr7objid':str(i),'label':'smooth' if i<10 else 'featured'} for i in range(20)]
    chosen=select(rows,2,3)
    assert chosen==select(list(reversed(rows)),2,3)
    assert len(chosen)==10 and len({r['dr7objid'] for r in chosen})==10
    assert sum(r['group']=='pilot' for r in chosen)==4
    with pytest.raises(ValueError):select(rows,20,1)

def test_other_predictions_remain_in_denominator():
    m=metrics([0,0,1,1],[2,0,6,1])
    assert m['confusion_matrix']==[[1,0,1],[0,1,1]]
    assert m['accuracy']==0.5 and m['mapped_coverage']==0.5 and m['other_count']==2
    assert np.isclose(m['macro_f1'],2/3)
    with pytest.raises(ValueError):metrics([0],[10])
