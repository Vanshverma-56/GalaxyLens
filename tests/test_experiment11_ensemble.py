import numpy as np
import pytest
from scripts import experiment11_ensemble as e
from scripts import experiment10 as e10


def test_ensemble_probabilities_and_coverage():
    p=np.full((3,10),0.1)
    probs={(m,n):p for m in e10.MODES for n in ('efficientnet','baseline_42','spatial_region_42')}
    times={(m,n):1.0 for m,n in probs}
    results=e10.evaluate_results(probs,np.array([0,1,2]),times,e.GROUPS)
    assert len(results)==12 and all(r['prediction_coverage']==1 for r in results)
    assert all(np.allclose(r['probabilities'],p) for r in results)


def test_incompatible_saved_split_rejected():
    with pytest.raises(ValueError,match='split'):
        e.validate_source({'split':'test'},[1,2])


def test_output_is_separate():
    assert e.OUT != e10.OUT and e.OUT.name == 'experiment11_ensemble'
