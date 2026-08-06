from __future__ import annotations

import argparse
from pathlib import Path

from psro.core.config import load_yaml
from psro.core.psro_state import PSROState
from psro.orchestration.psro_manager import VanillaPSROManager


def main() -> None:
    parser = argparse.ArgumentParser(description="Solve a saved PSRO meta-game.")
    parser.add_argument("--run_dir", required=True)
    args = parser.parse_args()
    run_dir = Path(args.run_dir).expanduser().resolve()
    state = PSROState.load(run_dir / "state.json")
    config = load_yaml(state.config_path)
    manager = VanillaPSROManager.resume(run_dir, config)
    manager.solve_meta_game()
    manager.print_summary()


if __name__ == "__main__":
    main()
