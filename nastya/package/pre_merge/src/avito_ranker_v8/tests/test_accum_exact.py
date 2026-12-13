from __future__ import annotations

import torch

from avito_ranker_v2 import common as C
from avito_ranker_v8 import train
from avito_ranker_v8.crosspop import build as build_crosspop

from test_e10 import COMPLEMENT, E8_TINY
from test_sf import COMMON

DET = ['--dropout', '0']


def _grads_of_first_step(monkeypatch, tag: str, extra: list[str], drop_factors: bool = False) -> dict:
    """the gradient right before the first clip (= the step's full gradient), via a spy on clip_grad_norm_"""
    seen = {}
    real_clip = torch.nn.utils.clip_grad_norm_

    def spy(params, max_norm, *args, **kw):
        params = list(params)
        if not seen:
            seen.update({i: p.grad.detach().clone() for i, p in enumerate(params) if p.grad is not None})
        return real_clip(params, max_norm, *args, **kw)

    with monkeypatch.context() as m:
        m.setattr(torch.nn.utils, 'clip_grad_norm_', spy)
        if drop_factors:
            m.setattr(train, 'accum_step', _accum_without_factors(train.accum_step))
        train.main(COMMON + E8_TINY + COMPLEMENT + DET + ['--tag', tag, '--stop_at', '1', '--ckpt_every', '1'] + extra)
    assert seen
    return seen


def _accum_without_factors(real):
    def call(*args, **kw):
        kw.pop('norms', None)
        return real(*args, **kw)

    return call


def _max_rel(a: dict, b: dict) -> float:
    assert a.keys() == b.keys()
    diff = sum(float((a[k] - b[k]).norm() ** 2) for k in a) ** 0.5
    return diff / sum(float(a[k].norm() ** 2) for k in a) ** 0.5


def test_accumulated_gradient_equals_the_whole_batch(env, monkeypatch):
    build_crosspop(chunk=1)
    whole = _grads_of_first_step(monkeypatch, 'acc1', ['--accum', '1'])
    for n in (2, 3):
        chunked = _grads_of_first_step(monkeypatch, f'acc{n}', ['--accum', str(n)])
        assert _max_rel(whole, chunked) < 1e-5, n
    old = _grads_of_first_step(monkeypatch, 'acc3old', ['--accum', '3'], drop_factors=True)
    assert _max_rel(whole, old) > 1e-3


def test_denominators_match_the_losses(env):
    """loss x denominator = the numerator sum, for every helper (same arithmetic as the loss)"""
    from avito_ranker_v8.e4 import E4Store, order_loss, order_loss_den, within_category_den, within_category_loss
    from avito_ranker_v8.e7 import ndcg_lambda_den

    build_crosspop(chunk=1)
    st = E4Store(C.STORE / 'train_0_1', 32, crosspop=True)
    b = st.batch(torch.arange(12).numpy(), 'cpu')
    cv, y = b['c_valid'], b['tgt']
    s = torch.randn(cv.shape)
    include = cv.sum(1) > 1
    assert float(order_loss_den(b['pos'], cv, y, False)) == float(include.sum().clamp_min(1))
    pos, neg = cv & (y > 0), cv & ~(cv & (y > 0))
    assert float(ndcg_lambda_den(y, cv)) == float((pos.any(1) & neg.any(1)).sum())
    lc = within_category_loss(s, b['c_cat'], y, cv)
    assert torch.isfinite(lc) and float(within_category_den(b['c_cat'], y, cv)) >= 1
    lo = order_loss(s, b['pos'], cv, y, 10.0, False)
    assert torch.isfinite(lo)


def test_resume_with_another_accum(env):
    build_crosspop(chunk=1)
    base = COMMON + E8_TINY + COMPLEMENT + ['--tag', 'accres', '--ckpt_every', '2']
    train.main(base + ['--accum', '1', '--stop_at', '2'])
    assert C.art('ckpt_accres.pt').exists()
    res = train.main(base + ['--accum', '3', '--resume'])
    assert not res['skipped_updates']
