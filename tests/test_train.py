import numpy as np

from lab08_core import ShopParams, greedy_policy, run_q_learning
from shoplearn.learners import epsilon_greedy, q_update
from shoplearn.trainer import (GAMMA, load_checkpoint, new_run, run_from_checkpoint,
                               save_checkpoint, train_days)


def make_settings(fee, seed):
    return {"fee": fee, "seed": seed, "alpha": 0.5, "half_life": 50.0,
            "epsilon": 0.2, "gamma": GAMMA}


def test_training_matches_core():
    settings = make_settings(100, 3)
    run = new_run(settings)
    train_days(run, 5000, settings)
    mine = greedy_policy(run.q, run.mask)
    reference = run_q_learning(ShopParams(order_fixed_cost=100), GAMMA, 5000, 3,
                               epsilon_greedy, q_update)
    assert np.array_equal(mine.probs, reference.policy.probs)


def test_resume_equals_one_go(tmp_path):
    settings = make_settings(100, 1)
    one = new_run(settings)
    train_days(one, 3000, settings)
    first = new_run(settings)
    train_days(first, 1200, settings)
    path = str(tmp_path / "part.ckpt")
    save_checkpoint(path, first, settings)
    second, saved = run_from_checkpoint(load_checkpoint(path))
    train_days(second, 1800, settings)
    assert np.array_equal(one.q, second.q)
    assert np.array_equal(one.visits, second.visits)
    assert second.days == 3000