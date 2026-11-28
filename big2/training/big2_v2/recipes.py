from __future__ import annotations

DEFAULT_RUN_NAME = "modal_t4_dynamic_action_winloss_table_profiles_seed2442"
DEFAULT_BATCHES = 650
DEFAULT_SEED = 2442

EXPERIMENT_RECIPES = {
    "history_resume": {
        "run_name": "modal_belief_history_seed9401",
        "batches": 550,
        "seed": 9401,
        "resume": True,
        "extra_args": (
            "--public-history-context --history-hidden 192 --checkpoint-interval 25 "
            "--checkpoint-opponent-stride 25 --eval-interval 25 --eval-games 512 --logging-mode max"
        ),
    },
    "card_attn": {
        "run_name": "modal_belief_cardattn_seed9501",
        "batches": 350,
        "seed": 9501,
        "resume": False,
        "extra_args": (
            "--public-history-context --history-hidden 192 --card-set-context "
            "--card-set-encoder attention --card-emb-dim 64 --checkpoint-interval 25 "
            "--checkpoint-opponent-stride 25 --eval-interval 25 --eval-games 512 --logging-mode max"
        ),
    },
    "action_attn": {
        "run_name": "modal_belief_actionattn_seed9502",
        "batches": 350,
        "seed": 9502,
        "resume": False,
        "extra_args": (
            "--public-history-context --history-hidden 192 --candidate-set-encoder attention "
            "--checkpoint-interval 25 --checkpoint-opponent-stride 25 --eval-interval 25 "
            "--eval-games 512 --logging-mode max"
        ),
    },
    "card_action_attn": {
        "run_name": "modal_belief_card_action_attn_seed9503",
        "batches": 350,
        "seed": 9503,
        "resume": False,
        "extra_args": (
            "--public-history-context --history-hidden 192 --card-set-context "
            "--card-set-encoder attention --card-emb-dim 64 --candidate-set-encoder attention "
            "--checkpoint-interval 25 --checkpoint-opponent-stride 25 --eval-interval 25 "
            "--eval-games 512 --logging-mode max"
        ),
    },
    "history_attn": {
        "run_name": "modal_belief_history_attn_seed9504",
        "batches": 350,
        "seed": 9504,
        "resume": False,
        "extra_args": (
            "--public-history-context --public-history-encoder attention --history-hidden 192 "
            "--checkpoint-interval 25 --checkpoint-opponent-stride 25 --eval-interval 25 "
            "--eval-games 512 --logging-mode max"
        ),
    },
}


def best_recipe_args(
    *,
    run_name: str,
    batches: int,
    seed: int,
    resume: bool,
    runs_big2_v2: str,
    device: str,
) -> list[str]:
    args = [
        "--train",
        "--batches",
        str(batches),
        "--num-envs",
        "512",
        "--rollout-steps",
        "128",
        "--max-candidates",
        "256",
        "--ppo-epochs",
        "2",
        "--mini-batch-size",
        "2048",
        "--lr",
        "0.0003",
        "--entropy-coef",
        "0.02",
        "--candidate-set-context",
        "--dynamic-action-features",
        "--terminal-reward-mode",
        "win-loss",
        "--device",
        device,
        "--seed",
        str(seed),
        "--learner-weight",
        "0.55",
        "--random-weight",
        "0.0",
        "--greedy-weight",
        "0.20",
        "--smart-weight",
        "0.20",
        "--checkpoint-opponent-weight",
        "0.05",
        "--controller-assignment",
        "table-profile",
        "--curriculum",
        "off",
        "--checkpoint-dir",
        f"{runs_big2_v2}/{run_name}_checkpoints",
        "--checkpoint-interval",
        "25",
        "--checkpoint-opponent-limit",
        "4",
        "--checkpoint-opponent-stride",
        "25",
        "--checkpoint-opponent-refresh",
        "--metrics-path",
        f"{runs_big2_v2}/{run_name}_metrics.jsonl",
        "--eval-interval",
        "25",
        "--eval-games",
        "512",
        "--eval-num-envs",
        "128",
        "--eval-policy-seat",
        "0",
        "--eval-all-seats",
        "--logging-mode",
        "max",
    ]
    if resume:
        args.append("--resume")
    return args


def resolve_recipe(
    *,
    recipe: str,
    run_name: str,
    batches: int,
    seed: int,
    resume: bool,
    extra_args: str,
) -> tuple[str, int, int, bool, str]:
    if recipe in {"", "manual"}:
        return run_name, batches, seed, resume, extra_args
    if recipe not in EXPERIMENT_RECIPES:
        names = ", ".join(["manual", *sorted(EXPERIMENT_RECIPES)])
        raise ValueError(f"Unsupported recipe: {recipe}. Expected one of: {names}.")
    spec = EXPERIMENT_RECIPES[recipe]
    resolved_run_name = str(spec["run_name"]) if run_name == DEFAULT_RUN_NAME else run_name
    resolved_batches = int(spec["batches"]) if batches == DEFAULT_BATCHES else batches
    resolved_seed = int(spec["seed"]) if seed == DEFAULT_SEED else seed
    resolved_resume = bool(spec["resume"]) or resume
    recipe_extra_args = str(spec["extra_args"])
    resolved_extra_args = " ".join(part for part in (recipe_extra_args, extra_args) if part).strip()
    return resolved_run_name, resolved_batches, resolved_seed, resolved_resume, resolved_extra_args
