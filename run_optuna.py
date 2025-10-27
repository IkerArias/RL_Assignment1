# IMPORTS
# ---------------------------------------------------------------------
import os
import gymnasium as gym
import random
import json
import shutil
import numpy as np

# Optuna imports
import optuna
from optuna.samplers import TPESampler
from optuna.pruners import MedianPruner
import optuna.visualization as vis

# Gymnasium imports
from gymnasium.envs.toy_text.frozen_lake import generate_random_map, FrozenLakeEnv
from gymnasium.wrappers import TimeLimit

# DeustoRL imports
from deustorl.sarsa import Sarsa
from deustorl.expected_sarsa import ExpectedSarsa
from deustorl.qlearning import QLearning
from deustorl.common import EpsilonGreedyPolicy, evaluate_policy, max_policy
# ---------------------------------------------------------------------


# GLOBAL CONFIGURATION
# ---------------------------------------------------------------------
SEED = 47
random.seed(SEED)

BASE_DIR = "optuna"
STUDY_NAME = "frozenlake"
STUDY_DIR = os.path.join(BASE_DIR, STUDY_NAME)
DB_URL = f"sqlite:///{os.path.join(BASE_DIR, 'optuna.db')}"

MAP_SIZE = 20
MAP_P = 0.95
MAX_EPISODE_STEPS = 500
N_STEPS = 500_000

N_TRIALS_PER_ALGO = 50
EVAL_EPISODES = 100

RETRAIN_N_STEPS = 2_000_000
TOP_K = 3
# ---------------------------------------------------------------------


# FUNCTIONS
# ---------------------------------------------------------------------
# Function to create environment
def create_env():
    # Fixed map 
    fixed_map = generate_random_map(size=MAP_SIZE, p=MAP_P)
    # Environment creation 
    env = FrozenLakeEnv(desc=fixed_map, is_slippery=True)
    env = TimeLimit(env, max_episode_steps=MAX_EPISODE_STEPS)
    return env
# ---------------------------------------------------------------------
# Function defining the objective for Optuna
def objective(trial, env, algo_name):
    # Suggest hyperparameters to optimize
    lr = trial.suggest_float("learning_rate", 1e-3, 1e-1, log=True)
    lr_decay = trial.suggest_float("learning_rate_decay", 0.95, 0.99, step=0.005)
    lr_episodes_decay = trial.suggest_categorical("lr_episodes_decay", [1000, 5000, 10000])
    discount_rate = trial.suggest_float("discount_rate", 0.9, 1.0, step=0.02)
    epsilon = trial.suggest_float("epsilon", 0.1, 0.3, step=0.05)
    # Initialize algorithm based on algo_name
    if algo_name == "sarsa":
        agent = Sarsa(env)
    elif algo_name == "esarsa":
        agent = ExpectedSarsa(env)
    else:
        agent = QLearning(env)
    # Epsilon-greedy policy for training
    train_policy = EpsilonGreedyPolicy(epsilon=epsilon)
    # Training
    try:
        agent.learn(
            train_policy,
            n_steps=N_STEPS,
            discount_rate=discount_rate,
            lr=lr,
            lrdecay=lr_decay,
            n_episodes_decay=lr_episodes_decay
        )
        avg_reward, _ = evaluate_policy(env, agent.q_table, max_policy, n_episodes=EVAL_EPISODES)
        # Validate avg_reward
        if avg_reward is None or not isinstance(avg_reward, (float, int)):
            raise ValueError("Invalid avg_reward")
        return avg_reward
    # Handle exceptions
    except Exception as e:
        print(f"[Trial failed] {algo_name} | Error: {e}")
        return None
# ---------------------------------------------------------------------
# Function to save Optuna study artifacts (best trial, all trials, plots)
def save_optuna_artifacts(study, out_dir=STUDY_DIR):
    # Create output directory 
    os.makedirs(out_dir, exist_ok=True)
    # Best trial hyperparameters JSON
    best = study.best_trial
    with open(os.path.join(out_dir, f"best_trial_{study.study_name}.json"), "w") as f:
        json.dump(best.params, f, indent=4)
    # All trials CSV
    df = study.trials_dataframe()
    df.to_csv(os.path.join(out_dir, f"trials_{study.study_name}.csv"), index=False)
    # Plots
    try:
        vis.plot_optimization_history(study).write_html(os.path.join(out_dir, f"optimization_history_{study.study_name}.html"))
        vis.plot_contour(study).write_html(os.path.join(out_dir, f"contour_{study.study_name}.html"))
        vis.plot_slice(study).write_html(os.path.join(out_dir, f"slice_{study.study_name}.html"))
        vis.plot_param_importances(study).write_html(os.path.join(out_dir, f"param_importances_{study.study_name}.html"))
    except Exception as e:
        print("Warning: Could not generate Optuna plots:", e)
    print(f"Artifacts saved in: {out_dir}")
# ---------------------------------------------------------------------
# Function for long training of top-3 hyperparameter sets 
def retrain_top_k(trials_hyperparams, env):
    # Create logs directory
    os.makedirs("logs", exist_ok=True)
    # Long training for each top hyperparameter set
    for i, hp in enumerate(trials_hyperparams, 1):
        run_name = f"best_run_{i}_{hp['algo_name']}"
        print(f"\nLong training: {run_name} ...")
        algo_name = hp["algo_name"]
        if algo_name == "sarsa":
            agent = Sarsa(env)
        elif algo_name == "esarsa":
            agent = ExpectedSarsa(env)
        else:
            agent = QLearning(env)
        epsilon_greedy_policy = EpsilonGreedyPolicy(epsilon=hp["epsilon"])
        agent.learn(
            epsilon_greedy_policy,
            n_steps=RETRAIN_N_STEPS,
            discount_rate=hp["discount_rate"],
            lr=hp["learning_rate"],
            lrdecay=hp["learning_rate_decay"],
            n_episodes_decay=hp["lr_episodes_decay"],
            tb_episode_period=100
        )
        avg_reward, avg_steps = evaluate_policy(env, agent.q_table, max_policy, n_episodes=EVAL_EPISODES)
        # Save results and Q-table
        result = {
            "run_name": run_name,
            "hyperparameters": hp,
            "avg_reward": avg_reward,
            "avg_steps": avg_steps
        }
        # Save to logs
        with open(f"logs/{run_name}_results.json", "w") as f:
            json.dump(result, f, indent=4)
        np.save(f"logs/{run_name}_qtable.npy", np.array(agent.q_table))
        print(f"Completed {run_name} | avg_reward: {avg_reward:.4f} | avg_steps: {avg_steps:.2f}")
# ---------------------------------------------------------------------

# MAIN EXECUTION
# ---------------------------------------------------------------------
if __name__ == "__main__":

    # Create environment
    env = create_env()

    # Clean logs and prepare directories
    if os.path.exists("logs"):
        shutil.rmtree("logs", ignore_errors=True)
    os.makedirs(BASE_DIR, exist_ok=True)
    os.makedirs(STUDY_DIR, exist_ok=True)

    # Optuna study setup: Sampler and Pruner
    sampler = TPESampler(seed=SEED)
    pruner = MedianPruner()

    # Algorithms to optimize
    algorithms = ["sarsa", "esarsa", "qlearning"]
    # Store best hyperparameters across all algorithms
    best_hyperparams_all = []

    # Optimize each algorithm
    for algo_name in algorithms:
        study_name = f"{STUDY_NAME}_{algo_name}"
        print(f"\n=== Starting Optuna study for {algo_name} ===")
        # Create study
        study = optuna.create_study(
            sampler=sampler,
            pruner=pruner,
            direction="maximize",
            study_name=study_name,
            storage=DB_URL,
            load_if_exists=True
        )
        # Optimize
        study.optimize(lambda trial: objective(trial, env, algo_name), n_trials=N_TRIALS_PER_ALGO)
        # Top-3 trials for this algorithm
        valid_trials = [t for t in study.trials if t.value is not None]
        best_trials = sorted(valid_trials, key=lambda t: t.value, reverse=True)[:TOP_K]
        # Store best hyperparameters with algo name
        for t in best_trials:
            hp = t.params.copy()
            hp["algo_name"] = algo_name
            hp["avg_reward"] = t.value
            best_hyperparams_all.append(hp)
        # Save artifacts for this algorithm
        save_optuna_artifacts(study, out_dir=STUDY_DIR)
    # Print top hyperparameters
    print("\n=== Top hyperparameters across all algorithms ===")
    for i, hp in enumerate(best_hyperparams_all, 1):
        print(f"{i}: {hp['algo_name']} | avg_reward: {hp['avg_reward']:.4f} | hyperparameters: "
              f"{ {k:v for k,v in hp.items() if k not in ['algo_name','avg_reward']} }")
        
    # Long training for top hyperparameters
    retrain_top_k(best_hyperparams_all, env)

    env.close()
    print("\nExperiment finished. Results saved in:", STUDY_DIR)
