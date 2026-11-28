from __future__ import annotations

import shlex
from pathlib import Path

import modal

from big2.training.big2_v2.recipes import (
    DEFAULT_BATCHES,
    DEFAULT_RUN_NAME,
    DEFAULT_SEED,
    best_recipe_args,
    resolve_recipe,
)

APP_ROOT = "/root/big2"
RUNS_ROOT = "/runs"
RUNS_BIG2_V2 = f"{RUNS_ROOT}/big2_v2"

REPO_ROOT = Path(__file__).resolve().parent

app = modal.App("big2-v2-t4-training")
volume = modal.Volume.from_name("big2-v2-training", create_if_missing=True)

image = (
    modal.Image.from_registry("rust:1.88-bookworm", add_python="3.11")
    .workdir(APP_ROOT)
    .uv_pip_install(
        "maturin>=1.7,<2.0",
        "torch>=2.0.0",
        "numpy>=1.24.0",
        "typing-extensions>=4.9.0",
        "matplotlib>=3.7.0",
        "tqdm>=4.67.1",
    )
    .add_local_dir(REPO_ROOT / "big2", f"{APP_ROOT}/big2", copy=True)
    .add_local_dir(
        REPO_ROOT / "big2-rust",
        f"{APP_ROOT}/big2-rust",
        copy=True,
        ignore=["target/**", "**/target/**", "__pycache__/**"],
    )
    .add_local_file(REPO_ROOT / "pyproject.toml", f"{APP_ROOT}/pyproject.toml", copy=True)
)


@app.function(
    image=image,
    gpu="T4",
    timeout=60 * 60 * 24,
    volumes={RUNS_ROOT: volume},
)
def train_best_recipe_t4(
    run_name: str = "modal_t4_dynamic_action_winloss_table_profiles_seed2442",
    batches: int = 650,
    seed: int = 2442,
    resume: bool = False,
    extra_args: str = "",
) -> None:
    _train_best_recipe(
        gpu_label="T4",
        run_name=run_name,
        batches=batches,
        seed=seed,
        resume=resume,
        extra_args=extra_args,
    )


@app.function(
    image=image,
    gpu="L4",
    timeout=60 * 60 * 24,
    volumes={RUNS_ROOT: volume},
)
def train_best_recipe_l4(
    run_name: str = "modal_l4_dynamic_action_winloss_table_profiles_seed2442",
    batches: int = 650,
    seed: int = 2442,
    resume: bool = False,
    extra_args: str = "",
) -> None:
    _train_best_recipe(
        gpu_label="L4",
        run_name=run_name,
        batches=batches,
        seed=seed,
        resume=resume,
        extra_args=extra_args,
    )


def _train_best_recipe(
    *,
    gpu_label: str,
    run_name: str,
    batches: int,
    seed: int,
    resume: bool,
    extra_args: str,
) -> None:
    import subprocess
    import sys

    volume.reload()
    subprocess.run([sys.executable, "-m", "pip", "install", "./big2-rust"], check=True)

    import torch

    from big2.training.big2_v2.config import Big2V2Config
    from big2.training.big2_v2.run import parse_args, run_training

    if not torch.cuda.is_available():
        raise RuntimeError(f"CUDA is not available inside the Modal {gpu_label} container")
    subprocess.run(["nvidia-smi"], check=False)

    argv = best_recipe_args(
        run_name=run_name,
        batches=batches,
        seed=seed,
        resume=resume,
        runs_big2_v2=RUNS_BIG2_V2,
        device="cuda",
    )
    if extra_args:
        argv.extend(shlex.split(extra_args))

    old_argv = sys.argv
    try:
        sys.argv = ["big2.training.big2_v2.run", *argv]
        parsed = parse_args()
    finally:
        sys.argv = old_argv

    config = Big2V2Config(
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
        opponent_mix=_opponent_mix(parsed),
    )

    effective_resume = parsed.resume or _has_generated_checkpoints(config.checkpoint_dir)
    if effective_resume and not parsed.resume:
        print(f"Auto-resuming {run_name} from generated checkpoints in {config.checkpoint_dir}")

    run_training(
        config,
        resume=effective_resume,
        after_checkpoint=lambda _path, _row: volume.commit(),
    )
    volume.commit()


def _opponent_mix(parsed):
    from big2.training.big2_v2.run import _opponent_mix_from_args

    return _opponent_mix_from_args(parsed)


def _has_generated_checkpoints(checkpoint_dir: str) -> bool:
    return any(Path(checkpoint_dir).glob("batch_*.pt"))


@app.local_entrypoint()
def main(
    run_name: str = DEFAULT_RUN_NAME,
    batches: int = DEFAULT_BATCHES,
    seed: int = DEFAULT_SEED,
    resume: bool = False,
    extra_args: str = "",
    gpu: str = "t4",
    recipe: str = "manual",
) -> None:
    run_name, batches, seed, resume, extra_args = resolve_recipe(
        recipe=recipe,
        run_name=run_name,
        batches=batches,
        seed=seed,
        resume=resume,
        extra_args=extra_args,
    )
    gpu = gpu.lower()
    train_fn = {
        "t4": train_best_recipe_t4,
        "l4": train_best_recipe_l4,
    }.get(gpu)
    if train_fn is None:
        raise ValueError(f"Unsupported gpu: {gpu}. Expected 't4' or 'l4'.")
    train_fn.remote(
        run_name=run_name,
        batches=batches,
        seed=seed,
        resume=resume,
        extra_args=extra_args,
    )
