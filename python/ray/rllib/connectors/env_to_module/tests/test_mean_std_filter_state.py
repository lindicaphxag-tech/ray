import gymnasium as gym
import numpy as np

from ray.rllib.connectors.env_to_module.mean_std_filter import MeanStdFilter
from ray.rllib.utils.filter import RunningStat


def _make_filter():
    connector = MeanStdFilter()
    connector.input_observation_space = gym.spaces.Box(
        low=-100.0, high=100.0, shape=(1,), dtype=np.float32
    )
    connector.get_state()
    return connector


def _push(connector, value):
    connector._filters[None](np.asarray([value], dtype=np.float32))


def _count(connector):
    return connector._filters[None].running_stats.num_pushes


def _mean(connector):
    return float(connector._filters[None].running_stats.mean_array[0])


def test_state_keeps_cumulative_checkpoint_and_unsynchronized_delta():
    connector = _make_filter()
    _push(connector, 2.0)

    state = connector.get_state()[None]

    assert state["running_stats"][0]["num_pushes"] == 1
    assert state["running_stats_delta"][0]["num_pushes"] == 1

    restored = _make_filter()
    restored.set_state({None: state})

    assert _count(restored) == 1
    assert _mean(restored) == 2.0
    assert restored._filters[None].buffer.num_pushes == 0


def test_repeated_env_runner_merges_do_not_double_count_old_observations():
    worker_a = _make_filter()
    worker_b = _make_filter()
    aggregator = _make_filter()

    _push(worker_a, 1.0)
    _push(worker_b, 3.0)
    merged = aggregator.merge_states([worker_a.get_state(), worker_b.get_state()])

    assert merged[None]["running_stats"][0]["num_pushes"] == 2
    assert merged[None]["running_stats"][0]["mean_array"][0] == 2.0

    # EnvRunnerGroup broadcasts the merged cumulative state to every worker.
    worker_a.set_state(merged)
    worker_b.set_state(merged)
    aggregator.set_state(merged)

    assert worker_a._filters[None].buffer.num_pushes == 0
    assert worker_b._filters[None].buffer.num_pushes == 0

    # A second synchronization must merge only these new observations, not the
    # first round again. The population is exactly [1, 3, 5, 7].
    _push(worker_a, 5.0)
    _push(worker_b, 7.0)
    merged_again = aggregator.merge_states([worker_a.get_state(), worker_b.get_state()])

    stats = RunningStat.from_state(merged_again[None]["running_stats"][0])
    assert stats.num_pushes == 4
    np.testing.assert_allclose(stats.mean_array, [4.0])
