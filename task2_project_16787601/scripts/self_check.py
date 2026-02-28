#!/usr/bin/env python3
"""
self_check.py — Verifies the project structure and required files.

Checks that all expected source code files and output directories/files
(from a full training + evaluation run) are present.
"""

import os

# Files that must exist
REQUIRED_FILES = [
    "configs/config.yaml",
    "ppo/__init__.py",
    "ppo/model.py",
    "ppo/ppo_agent.py",
    "ppo/replay_buffer.py",
    "training/__init__.py",
    "training/trainer.py",
    "training/evaluator.py",
    "utils/__init__.py",
    "utils/plotting.py",
    "utils/metrics.py",
    "scripts/__init__.py",
    "scripts/self_check.py",
    "run_train.py",
    "run_eval.py",
    "requirements.txt",
    "README.md",
]

# Files that should exist after running run_train.py
TRAIN_OUTPUT_FILES = [
    "outputs/ppo_variant5_robustness/logs/training_log.csv",
    "outputs/ppo_variant5_robustness/models/ppo_agent_actor.weights.h5",
    "outputs/ppo_variant5_robustness/models/ppo_agent_critic.weights.h5",
    "outputs/ppo_variant5_robustness/plots/position_curve.png",
    "outputs/ppo_variant5_robustness/plots/reward_curve_episode.png",
    "outputs/ppo_variant5_robustness/plots/training_loss.png",
    "outputs/ppo_variant5_robustness/plots/winrate_curve.png",
]

# Files that should exist after running run_eval.py
EVAL_OUTPUT_FILES = [
    "outputs/ppo_variant5_robustness_eval_summary/evaluation_summary.csv",
    "outputs/ppo_variant5_robustness_eval_summary/plots/comparison_avg_reward.png",
    "outputs/ppo_variant5_robustness_eval_summary/plots/comparison_win_rate.png",
]


def main():
    print("--- 7043SCN Task 2 Self-Check ---")
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    os.chdir(project_root)

    all_ok = True

    def check_files(file_list, category):
        nonlocal all_ok
        print(f"\n--- Checking {category} ---")
        local_ok = True
        for f in file_list:
            if os.path.exists(f):
                print(f"  [ OK ] {f}")
            else:
                print(f"  [MISS] {f}")
                local_ok = False
        if not local_ok:
            all_ok = False
        return local_ok

    check_files(REQUIRED_FILES, "Source Code Files")
    check_files(TRAIN_OUTPUT_FILES, "Training Outputs")
    check_files(EVAL_OUTPUT_FILES, "Evaluation Outputs (Variant 5)")

    print("\n--- Summary ---")
    if all_ok:
        print("All required files and folders are present. Looks good!")
    else:
        print("Some required files are missing. Please check the list above.")


if __name__ == "__main__":
    main()
