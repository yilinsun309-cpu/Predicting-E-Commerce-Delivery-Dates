"""Run preprocessing, model experiments, and archived-result checks."""
import argparse
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(PROJECT))

from threadpoolctl import threadpool_limits


def execute(args):
    if args.action == "prepare":
        from src.preprocessing.prepare_orders import prepare
        prepare(args.raw, args.source, args.results / "preprocessing")
    elif args.action == "classify":
        from src.classification.run_eta_classification_profiles import evaluate
        evaluate(args.source, args.raw, args.results / "classification")
    elif args.action == "cluster":
        from src.clustering.run_eta_segment_trees import evaluate
        evaluate(args.source, args.raw, args.results / "clustering")
    elif args.action == "routing":
        from src.clustering.run_eta_soft_routing import evaluate
        evaluate(args.source, args.raw, args.results / "clustering", args.results / "routing")
    elif args.action == "final":
        from src.prediction.run_final_eta import evaluate
        evaluate(args.source, args.raw, args.results / "prediction")
    elif args.action == "evaluate":
        from src.evaluation.final_evaluation import verify_archive
        verify_archive()
    else:
        from src.prediction.weight_search import search
        import json
        print(json.dumps(search(PROJECT / "results/experiments/prediction"), indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "classify", "cluster", "routing", "final", "evaluate", "weights"))
    parser.add_argument("--raw", type=Path, default=PROJECT / "data/raw", help="Directory containing the nine Olist CSVs")
    parser.add_argument("--source", type=Path, default=PROJECT, help="Parent of data/processed and data/metadata")
    parser.add_argument("--results", type=Path, default=PROJECT / "results/runs", help="Separate output directory for new experiments")
    with threadpool_limits(limits=4):
        execute(parser.parse_args())


if __name__ == "__main__":
    main()
