# Modal Big2 v2 Training

`modal_big2_v2_train.py` runs the Big2 v2 PPO trainer on a Modal T4 GPU.

The app:

- installs `big2_rust` from local source at function startup
- requests `gpu="T4"`
- mounts a persistent Modal Volume named `big2-v2-training` at `/runs`
- runs a cold-start dynamic-action/win-loss/table-profile recipe with
  `--device cuda`
- uses generated checkpoints from the current run as checkpoint opponents once
  they exist
- commits the Modal Volume after every checkpoint and once at the end

## Launch

```bash
uvx modal run modal_big2_v2_train.py
```

The default remote run name is:

`modal_t4_dynamic_action_winloss_table_profiles_seed2442`

Default output paths inside the Modal Volume:

```text
/runs/big2_v2/modal_t4_dynamic_action_winloss_table_profiles_seed2442_metrics.jsonl
/runs/big2_v2/modal_t4_dynamic_action_winloss_table_profiles_seed2442_checkpoints/
```

## Resume

```bash
uvx modal run modal_big2_v2_train.py --resume
```

## Override Run Settings

Use top-level parameters for the common settings:

```bash
uvx modal run modal_big2_v2_train.py \
  --run-name modal_t4_seed3442 \
  --seed 3442 \
  --batches 650
```

Pass raw trainer CLI overrides through `--extra-args`:

```bash
uvx modal run modal_big2_v2_train.py \
  --run-name modal_t4_seed3442_low_eval \
  --extra-args "--eval-games 256 --logging-mode medium"
```

Argparse uses the last value for repeated scalar flags, so `--extra-args` can
override defaults from the recipe.

## Download Results

List volume contents:

```bash
uvx modal volume ls big2-v2-training /big2_v2
```

Download metrics:

```bash
uvx modal volume get \
  big2-v2-training \
  /big2_v2/modal_t4_dynamic_action_winloss_table_profiles_seed2442_metrics.jsonl \
  runs/big2_v2/modal_t4_dynamic_action_winloss_table_profiles_seed2442_metrics.jsonl
```

Download a checkpoint:

```bash
uvx modal volume get \
  big2-v2-training \
  /big2_v2/modal_t4_dynamic_action_winloss_table_profiles_seed2442_checkpoints/batch_000550.pt \
  runs/big2_v2/modal_t4_dynamic_action_winloss_table_profiles_seed2442_checkpoints/batch_000550.pt
```

## Copied Inputs

The Modal image copies only source needed to run training:

- `big2/`
- `big2-rust/`, excluding Rust build output under `target/`
- root `pyproject.toml`

It does not copy `runs/` or any local checkpoints by default.

The default opponent mix still includes `checkpoint_weight=0.05`. Because no
external checkpoint directory is provided, the trainer draws checkpoint
opponents from the current run's own checkpoint directory. Early batches run
without checkpoint opponents; after checkpoints are saved, refreshes add the
latest generated checkpoints to the mix.

## Notes

The trainer commits the Modal Volume after checkpoint saves. Metrics written
between checkpoint intervals may not be externally visible until the next
commit or final process exit.
