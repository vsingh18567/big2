import random

import pytest

from big2.benchmarks.env_adapter import RustVecEnvAdapter
from big2.benchmarks.evaluate import evaluate, fixed_opponent


@pytest.fixture(scope="module")
def env():
    return RustVecEnvAdapter(num_envs=3, seed=123, max_candidates=2048)


def test_env_adapter_shapes_and_metadata(env):
    import big2_rust

    batch = env.reset()
    assert batch.obs.shape == (3, big2_rust.OBS_DIM)
    assert batch.candidate_ids.shape == batch.candidate_mask.shape == (3, 2048)
    assert batch.current_player.shape == (3,)
    assert batch.done.tolist() == [False, False, False]
    assert env.metadata.get(0).is_pass
    assert env.metadata.features_np.shape[0] == env.num_actions


@pytest.mark.parametrize("opponent", ["random", "greedy", "smart"])
def test_heuristics_choose_legal_moves(env, opponent):
    batch = env.reset()
    selector = fixed_opponent(opponent, random.Random(42))
    for row in range(batch.num_envs):
        move = selector(batch, row, env.metadata)
        assert move in batch.candidate_ids[row, batch.candidate_mask[row]]


def test_evaluation_rotates_seats_and_is_reproducible():
    def run():
        return evaluate(fixed_opponent("smart", random.Random(2)), opponent="random", games=4, seed=3)

    result = run()
    assert result == run()
    assert result.games_by_seat == (1, 1, 1, 1)
    assert 0 <= result.win_rate <= 1
    assert result.wins == sum(result.wins_by_seat)
    assert result.win_rate_ci95_low <= result.win_rate <= result.win_rate_ci95_high


def test_evaluation_rejects_illegal_moves():
    with pytest.raises(ValueError, match="illegal move"):
        evaluate(lambda *_: -1, opponent="greedy", games=1, seed=1)
