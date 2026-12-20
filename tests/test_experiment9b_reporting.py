import csv
from decimal import Decimal

import pytest

from scripts import consolidate_experiment9b as consolidate
from scripts import visualize_experiment9b as visualize


def test_csv_preserves_decimal_precision_and_refuses_overwrite(tmp_path, monkeypatch):
    monkeypatch.setattr(consolidate,'OUT',tmp_path)
    value=Decimal('0.12345678901234567890123456789')
    consolidate.write_csv('record.csv',[{'metric':value,'missing':None}])
    with (tmp_path/'record.csv').open(encoding='utf-8',newline='') as f:rows=list(csv.DictReader(f))
    assert rows==[{'metric':'0.12345678901234567890123456789','missing':''}]
    with pytest.raises(FileExistsError):consolidate.write_csv('record.csv',[{'metric':value,'missing':None}])


def test_figure_lookup_rejects_missing_and_duplicate_records():
    rows=[{'seed':'42','model':'baseline'}]
    assert visualize.pick(rows,seed=42,model='baseline')==rows[0]
    with pytest.raises(ValueError):visualize.pick(rows,seed=43)
    with pytest.raises(ValueError):visualize.pick(rows+rows,seed=42)
