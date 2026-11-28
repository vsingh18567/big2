from __future__ import annotations

import argparse
import shlex
import sys

import torch

from big2.training.big2_v2.config import Big2V2Config
from big2.training.big2_v2.recipes import (
    DEFAULT_BATCHES,
    DEFAULT_RUN_NAME,
    DEFAULT_SEED,
    best_recipe_args,
    resolve_recipe,
)
from big2.training.big2_v2.run import _opponent_mix_from_args, parse_args, run_training


def _normalize_device(device: str) -> str:
    normalized = device.lower()
    if normalized == "mips":
        normalized = "mps"
    if normalized == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("Requested device=mps, but torch.backends.mps.is_available() is false")
    return normalized


def _parsed_to_config(parsed) -> Big2V2Config:
    return Big2V2Config(
        num_envs=parsed.num_envs,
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
        device=parsed.device,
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


def _parse_training_args(
    *,
    run_name: str,
    batches: int,
    seed: int,
    resume: bool,
    extra_args: str,
    runs_dir: str,
    device: str,
):
    argv = best_recipe_args(
        run_name=run_name,
        batches=batches,
        seed=seed,
        resume=resume,
        runs_big2_v2=runs_dir,
        device=device,
    )
    if extra_args:
        argv.extend(shlex.split(extra_args))

    old_argv = sys.argv
    try:
        sys.argv = ["big2.training.big2_v2.run", *argv]
        return parse_args()
    finally:
        sys.argv = old_argv


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Big2 v2 recipe training locally.")
    parser.add_argument("--recipe", default="manual")
    parser.add_argument("--run-name", default=DEFAULT_RUN_NAME)
    parser.add_argument("--batches", type=int, default=DEFAULT_BATCHES)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--extra-args", default="")
    parser.add_argument("--runs-dir", default="runs/big2_v2")
    parser.add_argument("--device", default="cpu", help="Use cpu or mps. mips is accepted as an alias for mps.")
    args = parser.parse_args()

    device = _normalize_device(args.device)
    run_name, batches, seed, resume, extra_args = resolve_recipe(
        recipe=args.recipe,
        run_name=args.run_name,
        batches=args.batches,
        seed=args.seed,
        resume=args.resume,
        extra_args=args.extra_args,
    )
    parsed = _parse_training_args(
        run_name=run_name,
        batches=batches,
        seed=seed,
        resume=resume,
        extra_args=extra_args,
        runs_dir=args.runs_dir,
        device=device,
    )
    config = _parsed_to_config(parsed)
    print(
        f"local recipe={args.recipe} run={run_name} device={config.device} "
        f"batches={config.batches} resume={parsed.resume}"
    )
    run_training(config, resume=parsed.resume)


if __name__ == "__main__":
    main()
