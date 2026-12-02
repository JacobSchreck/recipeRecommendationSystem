"""Run the complete model comparison and offline recommendation evaluation."""

from __future__ import annotations

import argparse
import gc
from pathlib import Path

from foodrec import compare_regression_models, load_data, run_offline_ranking_evaluation


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default=".", help="Folder containing both raw CSV files")
    parser.add_argument(
        "--sample-size", type=int, default=30_000, help="Rows used for regression"
    )
    parser.add_argument(
        "--evaluation-users", type=int, default=50, help="Users in ranking evaluation"
    )
    parser.add_argument(
        "--negative-candidates",
        type=int,
        default=99,
        help="Sampled unseen dishes per held-out relevant dish",
    )
    parser.add_argument(
        "--max-features", type=int, default=15_000, help="Maximum TF-IDF vocabulary size"
    )
    parser.add_argument("--skip-regression", action="store_true")
    parser.add_argument("--skip-ranking", action="store_true")
    parser.add_argument(
        "--output-dir", default="artifacts", help="Folder for result tables"
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    recipes, interactions = load_data(args.data_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not args.skip_regression:
        print("\nRegression model comparison")
        regression = compare_regression_models(
            recipes, interactions, sample_size=args.sample_size
        )
        print(regression.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
        regression.to_csv(output_dir / "regression_results.csv", index=False)
        del regression
        gc.collect()

    if not args.skip_ranking:
        print("\nOffline recommendation evaluation")
        ranking = run_offline_ranking_evaluation(
            recipes,
            interactions,
            evaluation_users=args.evaluation_users,
            negative_candidates=args.negative_candidates,
            max_features=args.max_features,
        )
        print(ranking.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
        ranking.to_csv(output_dir / "ranking_results.csv", index=False)


if __name__ == "__main__":
    main()
