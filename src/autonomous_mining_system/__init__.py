"""Autonomous mining system package."""

def main() -> int:
    from .run_simulation import main as run_main

    return run_main()

__all__ = ["main"]
