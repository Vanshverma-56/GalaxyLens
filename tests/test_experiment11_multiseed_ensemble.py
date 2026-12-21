import numpy as np
import pytest
from scripts import experiment10 as e10
from scripts import experiment11_multiseed_ensemble as e


def test_six_groups_and_equal_weight_probabilities():
    p=np.full((3,10),0.1)
    names={name for group in e.GROUPS.values() for name in group}
    values={(mode,name):p for mode in e10.MODES for name in names}
    results=e10.evaluate_results(values,np.array([0,1,2]),{k:1.0 for k in values},e.GROUPS)
    assert len(results)==18
    assert all(r['prediction_coverage']==1 and np.allclose(r['probabilities'],p) for r in results)
    assert len(e.GROUPS['efficientnet_srf_six'])==6


def test_saved_predictions_must_match_probabilities():
    p=np.full((2,10),0.1)
    record={'members':['x'],'view_count':1,'prediction_coverage':1.0,'n_predictions':2,
            'probabilities':p.tolist(),'predictions':[0,1]}
    with pytest.raises(ValueError,match='predictions'):
        e.saved_result(record,2,'x','identity')


def test_output_conflict_stops_before_preflight(tmp_path,monkeypatch):
    monkeypatch.setattr(e,'OUT',tmp_path)
    monkeypatch.setattr(e,'preflight',lambda:pytest.fail('preflight should not run'))
    monkeypatch.setattr('sys.argv',['runner'])
    with pytest.raises(FileExistsError):e.main()
