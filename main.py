# main.py: Centralized script runner for all phase and utility scripts
#
# CLI Arguments:
#   --list: List available scripts in phase directories
#   --script <path>: Run the specified script
#   -- <extra_args>: Pass additional CLI arguments to the script
#
# Static Parameters (modify here):
#   PHASE_DIRS (list of phase directories to search for scripts)

import argparse
import os
import subprocess
from pathlib import Path

from tqdm import tqdm

PHASE_DIRS = ["phase1", "phase2"]


def find_scripts():
    """Find all .py scripts in phase directories."""
    scripts = []
    for phase in PHASE_DIRS:
        phase_path = Path(phase)
        if phase_path.exists() and phase_path.is_dir():
            for pyfile in phase_path.rglob("*.py"):
                scripts.append(str(pyfile))
    return scripts


def list_scripts():
    scripts = find_scripts()
    if not scripts:
        tqdm.write("[Error] No scripts found in phase directories.")
    else:
        tqdm.write("[Info] Available scripts:")
        for s in scripts:
            tqdm.write(f"  {s}")


def run_script(script_path, extra_args):
    if not os.path.isfile(script_path):
        tqdm.write(f"[Error] Script not found: {script_path}")
        return
    cmd = ["python", script_path] + extra_args
    tqdm.write(f"[Info] Running: {' '.join(cmd)}")
    subprocess.run(cmd)


def main():
    parser = argparse.ArgumentParser(
        description="Run phase scripts for the Constitutional AI project."
    )
    parser.add_argument("--list", action="store_true", help="List available scripts.")
    parser.add_argument(
        "--script", type=str, help="Path to the script to run (as listed by --list)."
    )
    parser.add_argument(
        "--",
        dest="extra_args",
        nargs=argparse.REMAINDER,
        help="Arguments to pass to the script.",
    )
    args = parser.parse_args()

    if args.list:
        list_scripts()
        return

    if args.script:
        extra_args = args.extra_args if args.extra_args else []
        run_script(args.script, extra_args)
        return

    tqdm.write("[Info] Showing help for main.py CLI usage.")
    parser.print_help()


if __name__ == "__main__":
    main()
