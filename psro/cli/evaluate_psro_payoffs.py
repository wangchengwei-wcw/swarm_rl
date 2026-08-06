from __future__ import annotations

import argparse
from pathlib import Path

from psro.core.config import load_yaml
from psro.core.psro_state import PSROState
from psro.orchestration.psro_manager import VanillaPSROManager


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate missing PSRO payoffs.")
    parser.add_argument("--run_dir", required=True)
    parser.add_argument("--only_missing", action="store_true", default=False)
    args = parser.parse_args()
    run_dir = Path(args.run_dir).expanduser().resolve()
    state = PSROState.load(run_dir / "state.json")
    config = load_yaml(state.config_path)
    manager = VanillaPSROManager.resume(run_dir, config)
    if not args.only_missing:
        print("Payoff storage is incremental; existing finite cells are always reused.")
    manager.evaluate_missing_payoffs()
    manager.print_summary()


if __name__ == "__main__":
    main()
