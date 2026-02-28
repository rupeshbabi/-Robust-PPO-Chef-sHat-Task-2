"""
Evaluation loop for the trained PPO agent — Variant 5: Robustness.

Runs evaluation matches across multiple random seeds and opponent setups
to assess the agent's generalisation and robustness.
"""

import os
import asyncio
import csv
import numpy as np
import pandas as pd

from rooms.room import Room
from agents.random_agent import RandomAgent
# from agents.heuristic_agent import HeuristicAgent # Placeholder

from ppo.ppo_agent import PPOAgent
from utils.plotting import (
    plot_reward_curve,
    plot_position_curve,
    plot_win_rate_curve,
    plot_position_histogram,
    plot_comparison_bar,
)


def get_opponent_agents(setup: str, log_dir: str):
    if setup == "random":
        return [
            RandomAgent(name=f"Random_{i}", log_directory=log_dir, verbose_log=False)
            for i in range(3)
        ]
    # elif setup == "mixed":
    #     return [
    #         RandomAgent(name="Random_1", log_directory=log_dir, verbose_log=False),
    #         HeuristicAgent(name="Heuristic_1", log_directory=log_dir, verbose_log=False),
    #         HeuristicAgent(name="Heuristic_2", log_directory=log_dir, verbose_log=False),
    #     ]
    else:
        raise ValueError(f"Unknown opponent setup: {setup}")


def run_single_evaluation(config: dict, model_path: str, seed: int, opponent_setup: str):
    """Run one full evaluation with a given seed and opponent setup."""
    eval_matches = config["evaluation"]["eval_matches"]
    exp_id = config["experiment"]["experiment_id"]
    eval_exp_id = f"{exp_id}_eval_seed{seed}_{opponent_setup}"

    np.random.seed(seed)

    out_dir = os.path.join("outputs", eval_exp_id)
    os.makedirs(out_dir, exist_ok=True)

    room = Room(
        run_remote_room=False,
        room_name=f"PPO_Eval_{eval_exp_id}",
        max_matches=eval_matches,
        output_folder=out_dir,
        save_logs_room=False,
    )

    ppo_agent = PPOAgent(name="PPO_Agent", config=config, log_directory=room.room_dir)
    ppo_agent.load_models(model_path)
    ppo_agent.training = False

    opponents = get_opponent_agents(opponent_setup, room.room_dir)

    room.connect_player(ppo_agent)
    for opp in opponents:
        room.connect_player(opp)

    print(f"[Evaluator] Running: {eval_matches} matches, seed={seed}, opponents={opponent_setup}")
    asyncio.run(room.run())

    positions = ppo_agent.positions
    rewards = ppo_agent.rewards

    avg_reward = float(np.mean(rewards)) if rewards else 0.0
    win_rate = float(np.mean([1 if p == 1 else 0 for p in positions])) if positions else 0.0
    pos_counts = {i: positions.count(i) for i in range(1, 5)}

    return {
        "seed": seed,
        "opponent_setup": opponent_setup,
        "avg_reward": avg_reward,
        "win_rate": win_rate,
        "pos_1": pos_counts.get(1, 0),
        "pos_2": pos_counts.get(2, 0),
        "pos_3": pos_counts.get(3, 0),
        "pos_4": pos_counts.get(4, 0),
    }


def evaluate(config: dict, model_path: str):
    """Run multiple evaluations and generate summary plots/CSVs."""
    seeds = config["evaluation"]["seeds"]
    setups = config["evaluation"]["opponent_setups"]
    exp_id = config["experiment"]["experiment_id"]

    all_results = []
    for seed in seeds:
        for setup in setups:
            result = run_single_evaluation(config, model_path, seed, setup)
            all_results.append(result)

    df = pd.DataFrame(all_results)

    # --- Save summary CSV ---
    summary_dir = os.path.join("outputs", f"{exp_id}_eval_summary")
    os.makedirs(summary_dir, exist_ok=True)
    summary_path = os.path.join(summary_dir, "evaluation_summary.csv")
    df.to_csv(summary_path, index=False)
    print(f"\n[Evaluator] Full summary saved to {summary_path}")
    print(df)

    # --- Generate comparison plots ---
    plot_dir = os.path.join(summary_dir, "plots")
    os.makedirs(plot_dir, exist_ok=True)

    df_avg = df.groupby("opponent_setup").mean().reset_index()

    # Bar chart for average reward
    plot_comparison_bar(
        df_avg.set_index("opponent_setup")["avg_reward"].to_dict(),
        "avg_reward",
        os.path.join(plot_dir, "comparison_avg_reward.png"),
        "Comparison of Average Reward by Opponent Setup",
    )

    # Bar chart for win rate
    plot_comparison_bar(
        df_avg.set_index("opponent_setup")["win_rate"].to_dict(),
        "win_rate",
        os.path.join(plot_dir, "comparison_win_rate.png"),
        "Comparison of Win Rate by Opponent Setup",
    )

    print(f"[Evaluator] Comparison plots saved to {plot_dir}")
