"""Populate the local model cache without starting an inference worker."""
import argparse

from .engine import ENGINES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=sorted(ENGINES))
    args = parser.parse_args()
    ENGINES[args.model].download()
    print(f"{args.model} is cached.")


if __name__ == "__main__":
    main()
