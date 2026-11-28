from __future__ import annotations

import argparse
import json

from big2.llm_evals.config import config_to_jsonable, load_eval_config
from big2.llm_evals.match_runner import LLMMatchRunner


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate OpenRouter LLMs against fixed Big 2 benchmark opponents.")
    parser.add_argument("--config", required=True, help="Path to LLM eval JSON config.")
    args = parser.parse_args()

    config = load_eval_config(args.config)
    print(json.dumps({"event": "config", "config": config_to_jsonable(config)}, sort_keys=True))
    runner = LLMMatchRunner(config=config)
    for result in runner.run_all():
        print(
            json.dumps(
                {
                    "event": "summary",
                    "model_name": result.model_name,
                    "games": result.games,
                    "wins": result.wins,
                    "win_rate": result.win_rate,
                    "invalid_responses": result.invalid_responses,
                    "retries": result.retries,
                    "fallback_moves": result.fallback_moves,
                    "parallelism": result.parallelism,
                    "total_cost": result.total_cost,
                    "average_cost_per_game": result.average_cost_per_game,
                    "average_latency_per_message": result.average_latency_per_message,
                    "transcript_path": result.transcript_path,
                    "summary_path": result.summary_path,
                },
                sort_keys=True,
            )
        )


if __name__ == "__main__":
    main()
