"""Run the whole engine: python main.py  (use --quick for a faster, smaller run)."""

import argparse

from config.settings import PROCESSED_DIR
from src.pipeline import run


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true",
                        help="1,000 simulations and 25 trials; report goes to data/processed/")
    args = parser.parse_args()
    if args.quick:  # keep the committed full-run report untouched
        run(simulations=1000, trials=25, report_dir=PROCESSED_DIR / "quick_report")
    else:
        run()


if __name__ == "__main__":
    main()
