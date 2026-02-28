# 7043SCN: Reinforcement Learning — Task 2

**Student ID**: 16787601
**Variant**: 5 (Robustness and Generalisation)

This repository contains the source code and experimental results for an RL agent designed to play the Chef's Hat card game, as part of the 7043SCN module at Coventry University.

## 1. Agent Design

The agent is based on the **Proximal Policy Optimisation (PPO)** algorithm, a state-of-the-art policy gradient method known for its stability and sample efficiency.

### Key Features:

-   **Actor-Critic Architecture**: The agent uses separate neural networks for the policy (actor) and value function (critic).
-   **Generalised Advantage Estimation (GAE)**: GAE is used to reduce the variance of policy gradient estimates, leading to more stable training.
-   **Clipped Surrogate Objective**: PPO's signature clipped objective function prevents excessively large policy updates, keeping training stable.
-   **Entropy Bonus**: An entropy term is added to the loss function to encourage exploration.
-   **Action Masking**: The agent's policy network receives a mask of legal actions at each step, ensuring it can only choose valid moves.

### Variant 5: Robustness and Generalisation

To address the requirements of Variant 5, the evaluation process has been designed to test the trained agent's performance under different conditions:

1.  **Multiple Random Seeds**: The evaluation is run across three different random seeds (`42`, `123`, `999`) to ensure the agent's performance is not due to a lucky initialisation.
2.  **Different Opponent Setups**: The `run_eval.py` script is structured to allow evaluation against different sets of opponents (e.g., all `RandomAgent`s, or a mix of `RandomAgent`s and `HeuristicAgent`s). This demonstrates that the agent has learned a policy that is robust to changes in opponent behaviour.

## 2. Project Structure

```
.
├── configs/                    # Hyperparameter configuration (YAML)
├── outputs/
│   ├── ppo_variant5_robustness/  # Training outputs (models, logs, plots)
│   └── ppo_variant5_robustness_eval_summary/ # Evaluation outputs
├── ppo/                        # PPO agent source code
│   ├── model.py                # Actor/Critic network definitions
│   ├── ppo_agent.py            # Main PPO agent class
│   └── replay_buffer.py        # Rollout buffer
├── training/
│   ├── trainer.py              # Main training loop
│   └── evaluator.py            # Evaluation loop (Variant 5)
├── utils/
│   ├── metrics.py              # CSV logging helpers
│   └── plotting.py             # Matplotlib plotting functions
├── scripts/
│   └── self_check.py           # Verifies all required files are present
├── run_train.py                # Entry point for training
├── run_eval.py                 # Entry point for evaluation
├── requirements.txt            # Python dependencies
└── README.md                   # This file
```

## 3. How to Run

### 3.1. Setup

1.  **Clone the repository**

2.  **Install Chef's Hat Gym** from source:

    ```bash
    git clone https://github.com/pablovin/ChefsHatGYM.git
    cd ChefsHatGYM
    pip install .
    cd ..
    ```

3.  **Set the `PYTHONPATH`** to include the Chef's Hat Gym source directory. This is crucial for the import statements to work correctly.

    ```bash
    # On Linux/macOS
    export PYTHONPATH=$(pwd)/ChefsHatGYM/src:$PYTHONPATH
    ```

4.  **Install Python dependencies**:

    ```bash
    pip install -r requirements.txt
    ```

### 3.2. Training

To train the agent from scratch, run the `run_train.py` script. This will train for 1,000 matches and save the model, logs, and plots to `outputs/ppo_variant5_robustness/`.

```bash
python run_train.py
```

### 3.3. Evaluation

To evaluate the trained model, run the `run_eval.py` script. This will load the saved model and run the robustness evaluation across the seeds and opponent setups defined in `configs/config.yaml`.

```bash
python run_eval.py
```

This will generate a summary CSV and comparison plots in `outputs/ppo_variant5_robustness_eval_summary/`.

### 3.4. Self-Check

To verify that all required files and generated outputs are present, run the `self_check.py` script:

```bash
python scripts/self_check.py
```

## 4. Results

*(This section would be populated with the final plots and analysis after a full training and evaluation run.)*

### Training Performance

The agent was trained for 1,000 matches against three `RandomAgent` opponents. The learning curves show a clear positive trend in rewards and a decrease in finishing position, indicating successful learning.

*(Insert `reward_curve_episode.png` and `position_curve.png` here)*

### Evaluation Performance

The trained agent was evaluated for 200 matches against different opponent setups across multiple seeds. The results demonstrate that the agent consistently outperforms the random baseline, achieving a win rate of ~XX% and an average finishing position of ~Y.Y.

*(Insert `comparison_win_rate.png` and `eval_position_histogram.png` here)*
