import pytest
from scripts import experiment11_multiseed as m


def test_configs_match_except_seed_and_are_isolated():
    configs=m.configurations()
    assert [configs[s]['seed'] for s in m.SEEDS]==list(m.SEEDS)
    assert len({str(m.paths(s)) for s in m.SEEDS})==3
    assert all(configs[s]['quality_augmentation'] for s in m.SEEDS)


def test_comparison_uses_sample_deviation_and_paired_differences():
    cells={}
    for s in m.SEEDS:
        cells[str(s)]={}
        for name,offset in [('efficientnet',1),('baseline',0),('spatial_region',.5)]:
            value=s-42+offset
            cells[str(s)][name]={'accuracy':value,'macro_f1':value,'weighted_f1':value,
                                 'per_class':{'class':{'precision':value,'recall':value,'f1-score':value,'support':10}}}
    out=m.compare(cells)
    assert out['summary']['efficientnet']['macro_f1']['sample_stddev']==1
    assert out['efficientnet_minus_control']['baseline']['macro_f1']['mean']==1
    assert out['per_class_efficientnet_minus_control']['class']['spatial_region']['f1-score']['mean']==.5
