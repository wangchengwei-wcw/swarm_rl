from datetime import datetime
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import yaml

from psro.cli import run_vanilla_psro as cli

from psro.cli.run_vanilla_psro import (
    dated_run_name,
)


def test_new_run_name_contains_local_date_and_user_label():
    now = datetime(2026, 7, 31, 14, 30, 5)

    assert (
        dated_run_name("vanilla_psro_formal", now)
        == "2026-07-31_14-30-05_vanilla_psro_formal"
    )


@pytest.mark.parametrize("supply_config", [True, False])
def test_resume_uses_entire_selected_config(tmp_path, monkeypatch, supply_config):
    saved_path = tmp_path / "saved.yaml"
    current_path = tmp_path / "current.yaml"
    saved = {
        "psro": {"num_rounds": 1},
        "environment": {"task": "PSRO-Swarm-Interception"},
        "oracle": {"evader": {"num_envs": 3000, "ppo": {"learning_rate": 5e-5}}},
        "old_only": True,
    }
    current = {
        "psro": {"num_rounds": 3},
        "oracle": {"evader": {"num_envs": 6000, "ppo": {"learning_rate": 1e-4}}},
        "environment": {"new_setting": True},
    }
    # A supplied config must also work when the original config is unavailable.
    if not supply_config:
        saved_path.write_text(yaml.safe_dump(saved))
    current_path.write_text(yaml.safe_dump(current))
    state = SimpleNamespace(
        config_path=str(saved_path), current_round=1, phase="ready", game_value=0.0
    )
    manager = Mock(state=state, pursuer_pool=[], evader_pool=[])
    resume = Mock(return_value=manager)
    monkeypatch.setattr(cli.PSROState, "load", Mock(return_value=state))
    monkeypatch.setattr(cli.VanillaPSROManager, "resume", resume)
    monkeypatch.setattr(cli, "prepare_config", lambda config: config)
    argv = ["run_vanilla_psro", "--resume", str(tmp_path)]
    if supply_config:
        argv += ["--config", str(current_path)]
    monkeypatch.setattr("sys.argv", argv)

    cli.main()

    effective = resume.call_args.args[1]
    expected = current if supply_config else saved
    assert {k: v for k, v in effective.items() if k != "_config_path"} == expected
    snapshot = tmp_path / "resume_effective_config.yaml"
    if supply_config:
        assert yaml.safe_load(snapshot.read_text()) == current
        assert state.config_path == effective["_config_path"] == str(snapshot)
        manager.save_state.assert_called_once()
        assert [call.args[0] for call in manager.run_round.call_args_list] == [1, 2]
    else:
        assert not snapshot.exists()
        manager.save_state.assert_not_called()
        manager.run_round.assert_not_called()
