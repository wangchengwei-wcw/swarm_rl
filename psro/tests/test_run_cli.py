from datetime import datetime

from psro.cli.run_vanilla_psro import (
    apply_resume_budget_overrides,
    dated_run_name,
)


def test_new_run_name_contains_local_date_and_user_label():
    now = datetime(2026, 7, 31, 14, 30, 5)

    assert (
        dated_run_name("vanilla_psro_formal", now)
        == "2026-07-31_14-30-05_vanilla_psro_formal"
    )


def test_resume_override_changes_only_training_step_budgets():
    saved = {
        "bootstrap_pursuer": {
            "training_steps": 300000,
            "num_envs": 1000,
            "min_success_rate": 0.8,
        },
        "oracle": {
            "pursuer": {"training_steps": 300000, "num_envs": 1000},
            "evader": {
                "training_steps": 300000,
                "num_envs": 3000,
                "ppo": {"learning_rate": 5e-5},
            },
        },
    }
    override = {
        "bootstrap_pursuer": {
            "training_steps": 100000,
            "num_envs": 5000,
            "min_success_rate": 0.6,
        },
        "oracle": {
            "pursuer": {"training_steps": 400000, "num_envs": 5000},
            "evader": {
                "training_steps": 500000,
                "num_envs": 6000,
                "ppo": {"learning_rate": 1e-4},
            },
        },
    }

    merged, changes = apply_resume_budget_overrides(saved, override)

    assert merged["bootstrap_pursuer"]["training_steps"] == 100000
    assert merged["bootstrap_pursuer"]["min_success_rate"] == 0.6
    assert merged["oracle"]["pursuer"]["training_steps"] == 400000
    assert merged["oracle"]["evader"]["training_steps"] == 500000
    assert merged["oracle"]["evader"]["num_envs"] == 3000
    assert merged["oracle"]["evader"]["ppo"]["learning_rate"] == 5e-5
    assert [item[0] for item in changes] == [
        "bootstrap_pursuer.training_steps",
        "bootstrap_pursuer.min_success_rate",
        "oracle.pursuer.training_steps",
        "oracle.evader.training_steps",
    ]
