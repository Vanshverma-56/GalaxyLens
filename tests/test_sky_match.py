import numpy as np
import pytest
from galaxylens.sky_match import match_coordinates


def test_ra_wrap_and_polar_distance():
    result,summary=match_coordinates([359.9999,45],[0,89.9999],[0.0001,225],[0,89.9999])
    assert result[0]['matches'][0][0]==0 and result[0]['matches'][0][1]==pytest.approx(.72,abs=1e-6)
    assert result[1]['matches'][0][0]==1 and summary['2']['candidate_rows_with_match']==2


def test_ambiguity_in_both_directions_and_invalid_candidates():
    result,summary=match_coordinates([10,10.0002],[0,0],[10.0001,10.00001,np.nan],[0,0,0])
    assert result[0]['ambiguous'] and result[1]['ambiguous'] and not result[2]['valid']
    assert summary['2']['candidate_rows_with_match']==2 and summary['2']['pair_count']==4


def test_invalid_reference_or_radius_fails():
    with pytest.raises(ValueError,match='Reference'):match_coordinates([np.nan],[0],[0],[0])
    with pytest.raises(ValueError,match='radii'):match_coordinates([0],[0],[0],[0],radii=(1,))
