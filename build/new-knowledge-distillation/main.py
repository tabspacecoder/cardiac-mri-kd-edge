"""Main entry point for the CineMA knowledge distillation pipeline."""


from src.args import parse_args
from src.pipeline import run


def main() -> None:
    """Parse arguments, download data if needed, and run distillation."""
    args = parse_args()
    run(args)


if __name__ == "__main__":
    main()
