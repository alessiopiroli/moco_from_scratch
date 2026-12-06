import argparse

from moco.evaluator.evaluator import Evaluator
from moco.utils.misc import load_config


def main(args):
    cfg = load_config(args.cfg)
    evaluator = Evaluator(cfg)
    evaluator.evaluate()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cfg", type=str, default="moco/config/moco_config.yaml", help="cfg path")
    args = parser.parse_args()
    main(args)
