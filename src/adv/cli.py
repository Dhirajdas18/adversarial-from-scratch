"""Command line: `adv train <kind> --seed S` and `adv report <topic>`."""

import argparse
from pathlib import Path


def main() -> None:
    from adv import train

    parser = argparse.ArgumentParser(prog="adv")
    sub = parser.add_subparsers(dest="cmd", required=True)
    tr = sub.add_parser("train", help="train one network (resumes from its checkpoint)")
    tr.add_argument("kind", choices=train.KINDS)
    tr.add_argument("--seed", type=int, default=0)
    tr.add_argument("--epochs", type=int, default=30)
    tr.add_argument("--device", default="mps")
    tr.add_argument("--limit", type=int, default=None, help="first N photos only (quick checks)")
    tr.add_argument("--out", type=Path, default=Path("runs"))
    rep = sub.add_parser("report", help="rebuild one topic's charts and numbers")
    rep.add_argument("topic", choices=["1", "2", "3", "4", "5", "6"])
    rep.add_argument("--out", type=Path, default=Path("docs"))
    rep.add_argument("--no-gif", action="store_true", help="PNG only (faster)")
    args = parser.parse_args()
    if args.cmd == "train":
        train.train(args.kind, args.seed, args.epochs, args.device, args.limit, args.out)
    else:
        from adv import report

        getattr(report, f"topic{args.topic}")(args.out, animate=not args.no_gif)
        print(f"wrote {args.out}/img and {args.out}/data for topic {args.topic}")
