from __future__ import annotations

import argparse
import shlex
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))

from big2.training.big2_v2.recipes import (  # noqa: E402
    DEFAULT_BATCHES,
    DEFAULT_RUN_NAME,
    DEFAULT_SEED,
    best_recipe_args,
    resolve_recipe,
)

EXPECTED_PARAM_COUNTS = {
    "history_resume": 4_119_297,
    "card_attn": 4_253_185,
    "action_attn": 4_646_401,
    "card_action_attn": 4_780_289,
    "history_attn": 3_982_977,
}


def _parse_recipe(recipe: str):
    from big2.training.big2_v2.run import parse_args

    run_name, batches, seed, resume, extra_args = resolve_recipe(
        recipe=recipe,
        run_name=DEFAULT_RUN_NAME,
        batches=DEFAULT_BATCHES,
        seed=DEFAULT_SEED,
        resume=False,
        extra_args="",
    )
    argv = best_recipe_args(
        run_name=run_name,
        batches=batches,
        seed=seed,
        resume=resume,
        runs_big2_v2="runs/big2_v2",
        device="cpu",
    )
    argv.extend(shlex.split(extra_args))

    old_argv = sys.argv
    try:
        sys.argv = ["big2.training.big2_v2.run", *argv]
        parsed = parse_args()
    finally:
        sys.argv = old_argv
    return run_name, parsed


def _config_from_parsed(parsed):
    from big2.training.big2_v2.config import Big2V2Config
    from big2.training.big2_v2.run import _opponent_mix_from_args

    return Big2V2Config(
        num_envs=1,
        batches=parsed.batches,
        rollout_steps=parsed.rollout_steps,
        max_candidates=parsed.max_candidates,
        ppo_epochs=parsed.ppo_epochs,
        mini_batch_size=parsed.mini_batch_size,
        lr=parsed.lr,
        candidate_set_context=parsed.candidate_set_context,
        candidate_set_encoder=parsed.candidate_set_encoder,
        candidate_attention_heads=parsed.candidate_attention_heads,
        dynamic_action_features=parsed.dynamic_action_features,
        public_history_context=parsed.public_history_context,
        public_history_encoder=parsed.public_history_encoder,
        history_hidden=parsed.history_hidden,
        card_set_context=parsed.card_set_context,
        card_set_encoder=parsed.card_set_encoder,
        card_emb_dim=parsed.card_emb_dim,
        card_attention_heads=parsed.card_attention_heads,
        entropy_coef=parsed.entropy_coef,
        entropy_schedule=parsed.entropy_schedule,
        entropy_start_coef=parsed.entropy_start_coef,
        entropy_end_coef=parsed.entropy_end_coef,
        entropy_schedule_batches=parsed.entropy_schedule_batches,
        terminal_reward_mode=parsed.terminal_reward_mode.replace("-", "_"),
        device="cpu",
        update_device=parsed.update_device,
        seed=parsed.seed,
        checkpoint_dir=parsed.checkpoint_dir,
        init_checkpoint=parsed.init_checkpoint,
        checkpoint_interval=parsed.checkpoint_interval,
        checkpoint_opponent_dir=parsed.checkpoint_opponent_dir,
        checkpoint_opponent_limit=parsed.checkpoint_opponent_limit,
        checkpoint_opponent_stride=parsed.checkpoint_opponent_stride,
        checkpoint_opponent_refresh=parsed.checkpoint_opponent_refresh,
        metrics_path=parsed.metrics_path,
        eval_interval=parsed.eval_interval,
        eval_games=parsed.eval_games,
        eval_num_envs=parsed.eval_num_envs,
        eval_policy_seat=parsed.eval_policy_seat,
        eval_all_seats=parsed.eval_all_seats,
        logging_mode=parsed.logging_mode,
        curriculum=parsed.curriculum.replace("-", "_"),
        controller_assignment=parsed.controller_assignment.replace("-", "_"),
        opponent_mix=_opponent_mix_from_args(parsed),
    )


def _param_count(config) -> int:
    from big2.training.big2_v2.env_adapter import RustVecEnvAdapter
    from big2.training.big2_v2.run import build_policy

    env = RustVecEnvAdapter(
        num_envs=1,
        seed=config.seed,
        max_candidates=config.max_candidates,
        device=config.device,
    )
    batch = env.reset()
    policy = build_policy(env, config, obs_dim=batch.obs_dim)
    return sum(param.numel() for param in policy.parameters() if param.requires_grad)


def _recipe_rows():
    for recipe in EXPECTED_PARAM_COUNTS:
        run_name, parsed = _parse_recipe(recipe)
        config = _config_from_parsed(parsed)
        params = _param_count(config)
        expected = EXPECTED_PARAM_COUNTS[recipe]
        yield {
            "recipe": recipe,
            "run_name": run_name,
            "batches": parsed.batches,
            "seed": parsed.seed,
            "resume": parsed.resume,
            "history": f"{parsed.public_history_context}/{parsed.public_history_encoder}",
            "card": f"{parsed.card_set_context}/{parsed.card_set_encoder}",
            "action": parsed.candidate_set_encoder,
            "params": params,
            "expected": expected,
            "ok": params == expected,
        }


def _print_markdown(rows: list[dict[str, object]]) -> None:
    print("| recipe | run | batches | seed | resume | history | card | action | params | ok |")
    print("| --- | --- | ---: | ---: | --- | --- | --- | --- | ---: | --- |")
    for row in rows:
        print(
            " | ".join(
                [
                    f"| `{row['recipe']}`",
                    f"`{row['run_name']}`",
                    str(row["batches"]),
                    str(row["seed"]),
                    str(row["resume"]).lower(),
                    str(row["history"]),
                    str(row["card"]),
                    str(row["action"]),
                    str(row["params"]),
                    "yes" if row["ok"] else f"no, expected {row['expected']}",
                ],
            )
            + " |",
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--markdown", action="store_true", help="Print a compact Markdown table.")
    args = parser.parse_args()

    rows = list(_recipe_rows())
    if args.markdown:
        _print_markdown(rows)
    else:
        for row in rows:
            print(
                f"{row['recipe']}: run={row['run_name']} params={row['params']} "
                f"expected={row['expected']} ok={row['ok']}"
            )

    bad = [row for row in rows if not row["ok"]]
    if bad:
        names = ", ".join(str(row["recipe"]) for row in bad)
        raise SystemExit(f"Recipe validation failed for: {names}")


if __name__ == "__main__":
    main()
