from psro.training.bootstrap_early_stop import SuccessRateEarlyStop


def test_success_rate_stop_requires_threshold_and_minimum_steps():
    monitor = SuccessRateEarlyStop(
        threshold=0.8,
        min_training_steps=10000,
    )

    assert not monitor.observe(9000, 0.90)
    assert monitor.observe(10000, 0.81)
    assert monitor.observe(10250, 0.82)
    assert not monitor.observe(10500, 0.79)


def test_success_rate_stop_rejects_missing_and_non_finite_values():
    monitor = SuccessRateEarlyStop(threshold=0.8)

    assert not monitor.observe(10000, None)
    assert not monitor.observe(10000, float("nan"))
    assert monitor.observe(10000, 0.8)
