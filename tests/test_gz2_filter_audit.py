from scripts.gz2_filter_audit import COUNT, SMOOTH, FEATURED, ARTIFACT, classify


def row(a='0.9',b='0.1',artifact='0',counts=('18','2','0')):
    return {**dict(zip(COUNT,counts)),SMOOTH:a,FEATURED:b,ARTIFACT:artifact}


def test_draft_boundaries_and_ambiguous_labels():
    assert classify(row())=='smooth'
    assert classify(row(a='0.2',b='0.8',artifact='0.2'))=='featured'
    assert classify(row(a='0.8',b='0.8'))=='conflicting_high_consensus'
    assert classify(row(counts=('17','2','0')))=='fewer_than_20_votes'
    assert classify(row(artifact='0.20001'))=='artifact_fraction_above_0.2'
    assert classify(row(a='nan'))=='invalid_or_missing'
    assert classify(row(a='-999'))=='invalid_or_missing'
