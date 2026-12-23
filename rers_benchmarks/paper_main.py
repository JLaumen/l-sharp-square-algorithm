"""Run the experiments of the paper on automata models for bug description with the fast Java runner.

This script replaces ``main.py`` of the paper's repository and needs the packages in its ``requirements.txt``. It takes
the same setups: 1 (UNR), 2 (FDR) and 3 (ADR).
"""

import argparse

import main_single
from paper_system import FastRERSSULST


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("-B", "--benchmark", default="m164")
    parser.add_argument("-T", "--t_type", default="1", choices=["1", "2", "3"])
    arguments = parser.parse_args()
    systems = []

    def make_system(*args, **options):
        systems.append(FastRERSSULST(*args, **options))
        return systems[-1]

    main_single.RERSSULST = make_system
    try:
        results = main_single.main_single(arguments.benchmark, arguments.t_type, "rpni", None, None)
    finally:
        for system in systems:
            system.close()
    for name, value in results.items():
        print(f"{name}: {value}")


if __name__ == "__main__":
    main()
