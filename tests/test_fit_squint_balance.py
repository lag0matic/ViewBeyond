import pytest
from viewbeyond.social import SocialOutputs


def setup(bias):
    model=SocialOutputs()
    model.set_squint_fit({'left':{'squint':.50+bias},'right':{'squint':.50}})
    return model


def run(model,pair,t,openings):
    readings={'eyes':{e:dict(fully_closed_score=q,continuous_lid=True) for e,q in zip(('left','right'),pair)}}
    eyes={e:dict(opening=q,squint=(1-q)/2) for e,q in zip(('left','right'),openings)}
    model.balance_partial_lids(eyes,readings,t,.015)
    return tuple(eyes[e]['opening'] for e in ('left','right'))


@pytest.mark.parametrize('direction',[-1,1])
def test_balances_only_after_a_bilateral_hold(direction):
    flip=lambda p:p if direction==1 else p[::-1]
    m=setup(.12*direction)
    raw=flip((.55,.40));before=flip((.7,.9))
    assert run(m,raw,0,before)==before
    after=run(m,raw,.4,before)
    assert abs(after[0]-after[1])<abs(before[0]-before[1])
    assert sum(after)==pytest.approx(sum(before))
    for pair,lids in [((1.,1.),(0.,0.)),((.98,.23),(0.,.9)),((.22,.99),(.9,0.))]:
        assert run(m,pair,.41,lids)==lids
    assert run(m,raw,.45,before)==before


def test_rejected_ref_and_reseating_clear_balance():
    m=setup(.15)
    m.set_squint_fit({'left':{'squint':.45},'right':None})
    for t in (0.,.5,1.):assert run(m,(.55,.40),t,(.6,.9))==(.6,.9)
    assert setup(0.).squint_bias==0.
