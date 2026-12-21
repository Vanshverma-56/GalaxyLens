import pytest
from scripts.gz2_footprint_audit import covered_candidates


def test_variable_footprints_and_ra_wrap():
    covered,radii=covered_candidates([359.9999],[0],[.262],[0.0001,.1],[0,0])
    assert covered.tolist()==[True,False]
    assert radii[0]==pytest.approx(128*2**.5*.262+5)


def test_invalid_pixel_scale_fails():
    with pytest.raises(ValueError):covered_candidates([0],[0],[0],[0],[0])
