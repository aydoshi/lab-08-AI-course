import json
import operator
import os
import tempfile

import numpy as np

from lab08_core import InventoryEnv, ShopParams, legal_mask
from shoplearn.learners import epsilon_greedy, q_update

GAMMA = 0.95
FORMAT_VERSION = 1
SETTING_KEYS = ("fee", "seed", "alpha", "half_life", "epsilon", "gamma")
DEFAULTS = {"alpha": 0.5, "half_life": 50.0, "epsilon": 0.2}


class CheckpointError(Exception):
    pass


class Run:
    def __init__(self, params, env, agent_rng, mask, q, visits, state, days):
        self.params = params
        self.env = env
        self.agent_rng = agent_rng
        self.mask = mask
        self.q = q
        self.visits = visits
        self.state = state
        self.days = days


def validate_settings(settings):
    if settings["fee"] < 0:
        raise ValueError("fee must not be negative")
    if settings["seed"] < 0:
        raise ValueError("seed must not be negative")
    if not 0 < settings["alpha"] <= 1:
        raise ValueError("alpha must be in (0, 1]")
    if not settings["half_life"] > 0:
        raise ValueError("half-life must be positive")
    if not 0.0 <= settings["epsilon"] <= 1.0:
        raise ValueError("epsilon must be between 0 and 1")


def new_run(settings):
    params = ShopParams(order_fixed_cost=settings["fee"])
    env_seed, agent_seed = np.random.SeedSequence(settings["seed"]).spawn(2)
    agent_rng = np.random.default_rng(agent_seed)
    env = InventoryEnv(params)
    mask = legal_mask(params)
    q = np.zeros(mask.shape)
    q[~mask] = -np.inf
    visits = np.zeros(mask.shape)
    state, _ = env.reset(seed=env_seed)
    return Run(params, env, agent_rng, mask, q, visits, state, 0)


def train_days(run, n_days, settings):
    state = run.state
    for _ in range(n_days):
        action = int(epsilon_greedy(run.q, state, settings["epsilon"], run.mask, run.agent_rng))
        next_state, reward, terminated, truncated, _ = run.env.step(action)
        step = settings["alpha"] / (1.0 + run.visits[state, action] / settings["half_life"])
        run.visits[state, action] += 1
        q_update(run.q, state, action, reward, next_state, step, settings["gamma"], run.mask)
        state = next_state
        if terminated or truncated:
            state, _ = run.env.reset()
    run.state = state
    run.days += n_days


def to_checkpoint(run, settings):
    q_rows = [[float(v) if ok else None for v, ok in zip(q_row, mask_row)]
              for q_row, mask_row in zip(run.q, run.mask)]
    return {
        "format_version": FORMAT_VERSION,
        "settings": {key: settings[key] for key in SETTING_KEYS},
        "days_trained": run.days,
        "state": int(run.state),
        "q": q_rows,
        "visits": run.visits.astype(int).tolist(),
        "env": run.env.get_state(),
        "agent_rng": run.agent_rng.bit_generator.state,
    }


def save_checkpoint(path, run, settings):
    data = to_checkpoint(run, settings)
    directory = os.path.dirname(os.path.abspath(path))
    fd, tmp_path = tempfile.mkstemp(dir=directory, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh)
        os.replace(tmp_path, path)
    except BaseException:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise


def load_checkpoint(path):
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
    except FileNotFoundError:
        raise CheckpointError(f"checkpoint not found: {path}") from None
    except (OSError, ValueError) as exc:
        raise CheckpointError(f"cannot read checkpoint {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise CheckpointError("checkpoint is damaged: not a JSON object")
    return data


def run_from_checkpoint(data):
    try:
        if data["format_version"] != FORMAT_VERSION:
            raise CheckpointError("unsupported checkpoint format version")
        saved = {key: data["settings"][key] for key in SETTING_KEYS}
        params = ShopParams(order_fixed_cost=saved["fee"])
        mask = legal_mask(params)
        q = np.array([[-np.inf if v is None else v for v in row] for row in data["q"]], dtype=float)
        visits = np.array(data["visits"], dtype=float)
        if q.shape != mask.shape or visits.shape != mask.shape:
            raise ValueError("table shape does not match the shop")
        if not np.array_equal(np.isneginf(q), ~mask) or not np.isfinite(q[mask]).all():
            raise ValueError("q table does not match the legal orders")
        env = InventoryEnv(params)
        env.set_state(data["env"])
        agent_rng = np.random.default_rng(0)
        agent_rng.bit_generator.state = data["agent_rng"]
        state = operator.index(data["state"])
        days = operator.index(data["days_trained"])
        if days < 0 or state != env.get_state()["stock"]:
            raise ValueError("saved state is inconsistent")
    except CheckpointError:
        raise
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise CheckpointError(f"checkpoint is damaged: {exc}") from exc
    return Run(params, env, agent_rng, mask, q, visits, state, days), saved


def check_settings(saved, wanted):
    for key in SETTING_KEYS:
        if saved[key] != wanted[key]:
            raise CheckpointError(
                f"setting {key} differs: checkpoint has {saved[key]!r}, you gave {wanted[key]!r}")