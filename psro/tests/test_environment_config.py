import yaml

from psro.core.config import load_environment_defaults, load_yaml, validate_vanilla_psro_config
from pathlib import Path


def test_defaults_are_loaded_without_simulator():
    env = load_environment_defaults()
    assert env["task"] == "PSRO-Swarm-Interception"
    assert "num_envs_train" not in env
    overrides = env["payoff_overrides"]
    assert overrides["friendly_model"] == "axis"
    assert overrides["friendly_size"] == overrides["enemy_size"] == 3
    assert not overrides["pursuer_hover_after_overshoot"]
    assert not overrides["pursuer_hover_on_abnormal_height"]
    assert not overrides["baseline_apf_kinematic_dynamics"]
    assert "enemy_policy_mode" not in overrides
    assert "psro_training_role" not in overrides
    assert "enemy_policy_seed" not in overrides


def test_new_yaml_loads_and_validates():
    path = Path(__file__).parents[1] / "configs" / "vanilla_psro.yaml"
    assert "environment" not in yaml.safe_load(path.read_text())
    cfg = load_yaml(path)
    validate_vanilla_psro_config(cfg)
    assert not {"solver_tolerance", "meta_solver", "zero_sum"} & cfg["psro"].keys()
    assert cfg["environment"]["payoff_overrides"] == load_environment_defaults()["payoff_overrides"]
    assert cfg["environment"]["num_envs_eval"] == cfg["payoff"]["num_envs"] == 256
    assert cfg["environment"]["disable_aeg_during_payoff_eval"] is True
    assert cfg["environment"]["enable_aeg_during_oracle_training"] is True
    assert "runtime" not in cfg
    assert "definition" not in cfg["payoff"]
    assert "initial_log_std" not in cfg["oracle"]["evader"]
    assert cfg["oracle"]["evader"]["ppo"]["initial_log_std"] == 0.0


def test_explicit_environment_survives_and_seed_files_are_untouched(tmp_path):
    path = tmp_path / "config.yaml"
    old = {"psro": {}, "environment": {"task": "saved", "oracle_overrides": {}}}
    path.write_text(yaml.safe_dump(old))
    assert load_yaml(path)["environment"] == old["environment"]
    path.write_text("seeds: [1, 2]\n")
    assert "environment" not in load_yaml(path)


def test_phase_settings_override_legacy_values(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump({
        "psro": {},
        "environment": {"num_envs_eval": 256, "disable_aeg_during_payoff_eval": True},
        "payoff": {"num_envs": 12, "disable_aeg": False},
        "oracle": {"enable_aeg": False},
    }))
    env = load_yaml(path)["environment"]
    assert env["num_envs_eval"] == 12
    assert env["disable_aeg_during_payoff_eval"] is False
    assert env["enable_aeg_during_oracle_training"] is False
