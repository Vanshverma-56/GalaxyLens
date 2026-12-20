from decimal import Decimal

import pytest

from scripts import consolidate_experiment8b as consolidate


def test_numeric_leaves_preserve_decimal_precision_and_json_pointers():
    source={'a/b': [Decimal('0.123456789012345678901'), {'x~y': 7}], 'flag': True}
    assert list(consolidate.numeric_leaves(source)) == [
        ('/a~1b/0', Decimal('0.123456789012345678901')), ('/a~1b/1/x~0y', 7)
    ]


def test_csv_preserves_precision_and_refuses_overwrite(tmp_path, monkeypatch):
    monkeypatch.setattr(consolidate, 'ROOT', tmp_path)
    rows=[{'value': Decimal('0.123456789012345678901'), 'missing': None}]
    consolidate.write_csv('values.csv', rows)
    assert '0.123456789012345678901' in (tmp_path/'values.csv').read_text()
    with pytest.raises(FileExistsError): consolidate.write_csv('values.csv', rows)
