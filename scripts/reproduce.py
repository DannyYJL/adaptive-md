"""One command to regenerate data, evaluate, plot, and verify the project."""
import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-animation", action="store_true", help="Skip the slower GIF encoding stage")
    args = parser.parse_args()
    commands = [["-m", "unittest", "discover", "-s", "tests", "-v"], ["scripts/generate_data.py"],
        ["scripts/run_benchmark.py"], ["scripts/make_figures.py"] + (["--skip-animation"] if args.skip_animation else []),
        ["scripts/validate_results.py"]]
    for command in commands:
        print("Running:", sys.executable, *command, flush=True)
        subprocess.run([sys.executable, *command], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
