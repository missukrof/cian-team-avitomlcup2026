import math

import numpy as np
import pytest
import torch
from click.testing import CliRunner

from avito_ranker.nn.ranker import load_ranker_checkpoint, within_category_loss
from tests.test_numeric import _cli_setup


def _lse(*xs):
    return math.log(sum(math.exp(x) for x in xs))


def test_within_category_loss_matches_a_hand_computation():
    s = torch.tensor([[0.5, 1.5, -0.2, 0.3, 2.0, 9.0], [1.0, 0.0, 3.0, 0.0, 0.0, 0.0]])
    cat = torch.tensor([[1, 1, 2, 2, 2, 1], [4, 5, 6, 0, 0, 0]])
    valid = torch.tensor([[True, True, True, True, True, False], [True, True, True, False, False, False]])
    target = torch.tensor([[1, 0, 0, 1, 0, 1], [1, 0, 0, 0, 0, 0]])

    want = ((_lse(0.5, 1.5) - 0.5) + (_lse(-0.2, 0.3, 2.0) - 0.3)) / 2
    got = within_category_loss(s, target, valid, cat)
    assert got.item() == pytest.approx(want, rel=1e-6)


def test_other_categories_do_not_matter_and_an_empty_batch_adds_zero():
    rng = np.random.default_rng(0)
    s = torch.tensor(rng.normal(size=(1, 4)), dtype=torch.float32, requires_grad=True)
    cat, valid, target = torch.tensor([[3, 3, 7, 7]]), torch.ones(1, 4, dtype=torch.bool), torch.tensor([[1, 0, 0, 0]])
    a = within_category_loss(s, target, valid, cat)
    s2 = s.detach().clone()
    s2[0, 2:] += 50.0
    assert within_category_loss(s2, target, valid, cat).item() == pytest.approx(a.item(), rel=1e-6)
    a.backward()
    assert s.grad[0, 0] < 0 < s.grad[0, 1] and torch.all(s.grad[0, 2:] == 0)
    z = torch.zeros(2, 3, requires_grad=True)
    out = within_category_loss(
        z, torch.zeros(2, 3, dtype=torch.long), torch.ones(2, 3, dtype=torch.bool), torch.zeros(2, 3, dtype=torch.long)
    )
    assert out.item() == 0.0
    out.backward()
    assert torch.all(z.grad == 0)


def test_nn_train_cat_weight_is_tagged_recorded_and_off_by_default(tmp_path):
    from avito_ranker.cli import main

    out, cfg = _cli_setup(tmp_path)
    r = CliRunner().invoke(
        main, ['--config', str(cfg), 'nn-train', '--label', 'T', '--history', '--epochs', '1', '--cat-weight', '0.3']
    )
    assert r.exit_code == 0, r.output
    hp, _ = load_ranker_checkpoint(out / 'T_b_hist_cat0.3_s0.pt')
    assert hp['cat_weight'] == 0.3
    assert (out / 'T_b_hist_cat0.3_s0_val.parquet').exists()
    r = CliRunner().invoke(main, ['--config', str(cfg), 'nn-train', '--label', 'T', '--history', '--epochs', '1'])
    assert r.exit_code == 0, r.output
    hp0, _ = load_ranker_checkpoint(out / 'T_b_hist_s0.pt')
    assert 'cat_weight' not in hp0
    r = CliRunner().invoke(
        main, ['--config', str(cfg), 'nn-train', '--label', 'T', '--history', '--epochs', '1', '--cat-weight', '-1']
    )
    assert r.exit_code != 0 and 'cat-weight' in r.output
