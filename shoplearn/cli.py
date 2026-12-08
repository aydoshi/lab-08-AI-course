import argparse
import hashlib
import json
import sys

import numpy as np

from lab08_core import (ShopParams, compare_strategies, greedy_policy, run_value_iteration,
                        score_policy)
from shoplearn.learners import bellman_backup, epsilon_greedy, q_update
from shoplearn.trainer import (DEFAULTS, GAMMA, CheckpointError, check_settings, load_checkpoint,
                               new_run, run_from_checkpoint, save_checkpoint, train_days,
                               validate_settings)


def build_parser():
    parser = argparse.ArgumentParser(prog="shoplearn")
    commands = parser.add_subparsers(dest="command", required=True)

    train = commands.add_parser("train")
    train.add_argument("--fee", type=int, required=True)
    train.add_argument("--days", type=int, required=True)
    train.add_argument("--seed", type=int, required=True)
    train.add_argument("--out", required=True)
    train.add_argument("--resume")
    train.add_argument("--alpha", type=float)
    train.add_argument("--half-life", dest="half_life", type=float)
    train.add_argument("--epsilon", type=float)

    evaluate = commands.add_parser("evaluate")
    evaluate.add_argument("file")

    compare = commands.add_parser("compare")
    compare.add_argument("--fee", type=int, required=True)
    compare.add_argument("--days", type=int, required=True)
    compare.add_argument("--n-seeds", dest="n_seeds", type=int, required=True)
    return parser


def to_plain(value):
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"cannot write {type(value).__name__} as JSON")


def command_train(args):
    if args.days < 1:
        raise ValueError("days must be at least 1")
    wanted = {"fee": args.fee, "seed": args.seed, "gamma": GAMMA}
    optional = {"alpha": args.alpha, "half_life": args.half_life, "epsilon": args.epsilon}
    if args.resume:
        run, saved = run_from_checkpoint(load_checkpoint(args.resume))
        for key, value in optional.items():
            wanted[key] = saved[key] if value is None else value
        validate_settings(wanted)
        check_settings(saved, wanted)
    else:
        for key, value in optional.items():
            wanted[key] = DEFAULTS[key] if value is None else value
        validate_settings(wanted)
        run = new_run(wanted)
    train_days(run, args.days, wanted)
    save_checkpoint(args.out, run, wanted)
    print(json.dumps({"days_trained": run.days, "out": args.out}))
    return 0


def command_evaluate(args):
    run, saved = run_from_checkpoint(load_checkpoint(args.file))
    policy = greedy_policy(run.q, run.mask)
    score = float(score_policy(run.params, policy, GAMMA))
    optimum = float(run_value_iteration(run.params, GAMMA, bellman_backup).score)
    digest = hashlib.sha256(np.ascontiguousarray(run.q, dtype="<f8").tobytes()).hexdigest()
    result = {
        "days_trained": run.days,
        "fee": saved["fee"],
        "seed": saved["seed"],
        "score": score,
        "optimum": optimum,
        "regret": optimum - score,
        "policy": [int(order) for order in policy.probs.argmax(axis=1)],
        "q_sha256": digest,
    }
    print(json.dumps(result, default=to_plain))
    return 0


def command_compare(args):
    if args.fee < 0:
        raise ValueError("fee must not be negative")
    if args.days < 1:
        raise ValueError("days must be at least 1")
    if args.n_seeds < 2:
        raise ValueError("n-seeds must be at least 2")
    params = ShopParams(order_fixed_cost=args.fee)
    comparison = compare_strategies(params, GAMMA, backup=bellman_backup,
                                    choose_action=epsilon_greedy, update=q_update,
                                    q_steps=args.days, seeds=tuple(range(args.n_seeds)))
    result = {
        "fee": args.fee,
        "days": args.days,
        "n_seeds": args.n_seeds,
        "optimum": float(comparison.optimum),
        "routes": comparison.rows(),
    }
    print(json.dumps(result, default=to_plain))
    return 0


COMMANDS = {"train": command_train, "evaluate": command_evaluate, "compare": command_compare}


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        return COMMANDS[args.command](args)
    except (CheckpointError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1