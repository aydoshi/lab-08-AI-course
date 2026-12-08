import argparse
import json
import sys

from shoplearn.trainer import (GAMMA, CheckpointError, check_settings, load_checkpoint,
                               new_run, run_from_checkpoint, save_checkpoint, train_days,
                               validate_settings)


def build_parser():
    parser = argparse.ArgumentParser(prog="shoplearn")
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train")
    train.add_argument("--fee", type=int, default=0)
    train.add_argument("--days", type=int, required=True)
    train.add_argument("--seed", type=int, default=0)
    train.add_argument("--out", required=True)
    train.add_argument("--resume")
    train.add_argument("--alpha", type=float, default=0.5)
    train.add_argument("--half-life", dest="half_life", type=float, default=50.0)
    train.add_argument("--epsilon", type=float, default=0.2)
    return parser


def command_train(args):
    if args.days < 1:
        raise ValueError("days must be at least 1")
    settings = {"fee": args.fee, "seed": args.seed, "alpha": args.alpha,
                "half_life": args.half_life, "epsilon": args.epsilon, "gamma": GAMMA}
    validate_settings(settings)
    if args.resume:
        run, saved = run_from_checkpoint(load_checkpoint(args.resume))
        check_settings(saved, settings)
    else:
        run = new_run(settings)
    train_days(run, args.days, settings)
    save_checkpoint(args.out, run, settings)
    print(json.dumps({"days_trained": run.days, "out": args.out}))
    return 0


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        if args.command == "train":
            return command_train(args)
    except (CheckpointError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0