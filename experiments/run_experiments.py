
import csv
import math
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from inventory_rl.wrappers import make_env
from inventory_rl.policies import (
    fixed_policy_agent,
    random_policy_agent
)


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

MODEL_DIR = ROOT / "artifacts" / "models"
RESULT_DIR = ROOT / "reports" / "results"
FIGURE_DIR = ROOT / "reports" / "figures"

TRAIN_SEEDS = [42, 43, 44, 45, 46]

EVAL_SEEDS = list(range(200, 230))
CURVE_EVAL_SEEDS = EVAL_SEEDS[:5]

TOTAL_TIMESTEPS = 50_000
EVAL_FREQ = 5_000

GAMMA = 0.99

for folder in [MODEL_DIR, RESULT_DIR, FIGURE_DIR]:
    folder.mkdir(parents=True, exist_ok=True)


# ============================================================
# RAW-REWARD EVALUATION CALLBACK
# ============================================================

class RawRewardEvalCallback(BaseCallback):

    def __init__(
        self,
        eval_seeds,
        eval_freq,
        save_path,
        verbose=0
    ):
        super().__init__(verbose)

        self.eval_seeds = eval_seeds
        self.eval_freq = eval_freq
        self.save_path = Path(save_path)

        self.records = []

    def _on_step(self):

        if self.n_calls % self.eval_freq != 0:
            return True

        eval_env = make_env(reward_shaping=False)

        episode_rewards = []

        try:
            for seed in self.eval_seeds:

                obs, info = eval_env.reset(seed=seed)

                total_reward = 0.0
                done = False

                while not done:

                    normalized_obs = (
                        self.training_env.normalize_obs(obs)
                    )

                    action, _ = self.model.predict(
                        normalized_obs,
                        deterministic=True
                    )

                    obs, reward, terminated, truncated, info = (
                        eval_env.step(action)
                    )

                    total_reward += float(reward)
                    done = terminated or truncated

                episode_rewards.append(total_reward)

        finally:
            eval_env.close()

        record = {
            "timesteps": self.num_timesteps,
            "mean_reward": float(np.mean(episode_rewards)),
            "std_reward": float(np.std(episode_rewards, ddof=1))
        }

        self.records.append(record)

        print(
            f"Evaluation at {self.num_timesteps}: "
            f"{record['mean_reward']:.2f}"
        )

        return True

    def save(self):

        with open(self.save_path, "w", newline="") as f:

            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "timesteps",
                    "mean_reward",
                    "std_reward"
                ]
            )

            writer.writeheader()
            writer.writerows(self.records)


# ============================================================
# PPO TRAINING
# ============================================================

def train_one(seed, reward_shaping):

    condition = "shaped" if reward_shaping else "unshaped"

    model_folder = MODEL_DIR / condition
    model_folder.mkdir(parents=True, exist_ok=True)

    model_path = model_folder / f"ppo_seed_{seed}"

    vecnorm_path = (
        model_folder / f"vecnormalize_seed_{seed}.pkl"
    )

    curve_path = (
        RESULT_DIR /
        f"learning_curve_{condition}_seed_{seed}.csv"
    )

    print("\n" + "=" * 60)
    print(f"Training PPO | {condition} | seed={seed}")
    print("=" * 60)

    def init_env():
        return make_env(
            reward_shaping=reward_shaping,
            gamma=GAMMA
        )

    vec_env = DummyVecEnv([init_env])
    vec_env.seed(seed)

    vec_env = VecNormalize(
        vec_env,
        norm_obs=True,
        norm_reward=True,
        clip_obs=10.0,
        clip_reward=10.0,
        gamma=GAMMA
    )

    callback = RawRewardEvalCallback(
        eval_seeds=CURVE_EVAL_SEEDS,
        eval_freq=EVAL_FREQ,
        save_path=curve_path
    )

    model = PPO(
        policy="MlpPolicy",
        env=vec_env,

        learning_rate=0.0003,

        n_steps=1024,
        batch_size=256,
        n_epochs=10,

        gamma=GAMMA,
        gae_lambda=0.95,
        clip_range=0.2,

        ent_coef=0.0,
        vf_coef=0.5,

        policy_kwargs={
            "net_arch": {
                "pi": [64, 64],
                "vf": [64, 64]
            }
        },

        seed=seed,
        verbose=0,
        device="cpu"
    )

    model.learn(
        total_timesteps=TOTAL_TIMESTEPS,
        callback=callback,
        progress_bar=False
    )

    model.save(str(model_path))
    vec_env.save(str(vecnorm_path))

    callback.save()

    actual_timesteps = model.num_timesteps

    vec_env.close()

    print(f"Training completed: {condition}, seed={seed}")
    print(f"Total timesteps: {actual_timesteps}")

    return actual_timesteps


def train_all():

    for reward_shaping in [False, True]:

        for seed in TRAIN_SEEDS:

            train_one(
                seed=seed,
                reward_shaping=reward_shaping
            )


# ============================================================
# RANDOM AND FIXED POLICY EVALUATION
# ============================================================

def evaluate_simple_policy(policy_name):

    records = []

    for seed in EVAL_SEEDS:

        env = make_env()

        try:
            obs, info = env.reset(seed=seed)

            env.action_space.seed(seed + 10000)

            total_reward = 0.0

            while True:

                if policy_name == "Random":

                    action = random_policy_agent(env.unwrapped)

                elif policy_name == "Fixed":

                    action = fixed_policy_agent(env.unwrapped)

                else:
                    raise ValueError(policy_name)

                obs, reward, terminated, truncated, info = (
                    env.step(action)
                )

                total_reward += float(reward)

                if terminated or truncated:
                    break

            records.append({
                "policy": policy_name,
                "condition": "baseline",
                "training_seed": "",
                "evaluation_seed": seed,
                "reward": total_reward
            })

        finally:
            env.close()

    return records


# ============================================================
# PPO EVALUATION
# ============================================================

def evaluate_ppo(condition, training_seed):

    model_folder = MODEL_DIR / condition

    model_path = model_folder / f"ppo_seed_{training_seed}.zip"

    vecnorm_path = (
        model_folder /
        f"vecnormalize_seed_{training_seed}.pkl"
    )

    dummy_env = DummyVecEnv([lambda: make_env()])

    normalized_env = VecNormalize.load(
        str(vecnorm_path),
        dummy_env
    )

    normalized_env.training = False
    normalized_env.norm_reward = False

    model = PPO.load(
        str(model_path),
        env=normalized_env,
        device="cpu"
    )

    raw_env = make_env()

    records = []

    try:

        for eval_seed in EVAL_SEEDS:

            obs, info = raw_env.reset(seed=eval_seed)

            total_reward = 0.0

            while True:

                normalized_obs = normalized_env.normalize_obs(obs)

                action, _ = model.predict(
                    normalized_obs,
                    deterministic=True
                )

                obs, reward, terminated, truncated, info = (
                    raw_env.step(action)
                )

                total_reward += float(reward)

                if terminated or truncated:
                    break

            records.append({
                "policy": "PPO",
                "condition": condition,
                "training_seed": training_seed,
                "evaluation_seed": eval_seed,
                "reward": total_reward
            })

    finally:
        raw_env.close()
        normalized_env.close()

    return records


# ============================================================
# SAVE EVALUATION RESULTS
# ============================================================

def evaluate_all():

    records = []

    print("\nEvaluating Random Policy...")
    records.extend(evaluate_simple_policy("Random"))

    print("\nEvaluating Fixed Policy...")
    records.extend(evaluate_simple_policy("Fixed"))

    for condition in ["unshaped", "shaped"]:

        for seed in TRAIN_SEEDS:

            print(
                f"\nEvaluating PPO: {condition}, seed={seed}"
            )

            records.extend(
                evaluate_ppo(condition, seed)
            )

    output_path = RESULT_DIR / "episode_returns.csv"

    with open(output_path, "w", newline="") as f:

        writer = csv.DictWriter(
            f,
            fieldnames=[
                "policy",
                "condition",
                "training_seed",
                "evaluation_seed",
                "reward"
            ]
        )

        writer.writeheader()
        writer.writerows(records)

    return records


# ============================================================
# CONFIDENCE INTERVALS
# ============================================================

def calculate_metric(values):

    values = np.asarray(values, dtype=float)

    n = len(values)

    mean = float(np.mean(values))

    std = float(np.std(values, ddof=1))

    # Student-t critical values:
    # n=5  -> df=4  -> 2.776
    # n=30 -> df=29 -> 2.045

    if n == 5:
        critical = 2.776

    elif n == 30:
        critical = 2.045

    else:
        critical = 1.96

    margin = critical * std / math.sqrt(n)

    return {
        "n": n,
        "mean": mean,
        "std": std,
        "ci_low": mean - margin,
        "ci_high": mean + margin
    }


def calculate_summary(records):

    groups = {}

    random_values = [
        r["reward"] for r in records
        if r["policy"] == "Random"
    ]

    fixed_values = [
        r["reward"] for r in records
        if r["policy"] == "Fixed"
    ]

    groups["Random"] = calculate_metric(random_values)
    groups["Fixed"] = calculate_metric(fixed_values)

    for condition in ["unshaped", "shaped"]:

        model_means = []

        for seed in TRAIN_SEEDS:

            values = [
                r["reward"] for r in records
                if (
                    r["policy"] == "PPO"
                    and r["condition"] == condition
                    and r["training_seed"] == seed
                )
            ]

            model_means.append(np.mean(values))

        groups[f"PPO ({condition})"] = calculate_metric(
            model_means
        )

    output_path = RESULT_DIR / "summary.csv"

    with open(output_path, "w", newline="") as f:

        fields = [
            "policy",
            "n",
            "mean",
            "std",
            "ci_low",
            "ci_high"
        ]

        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()

        for label, values in groups.items():

            writer.writerow({
                "policy": label,
                **values
            })

    print("\nFINAL POLICY COMPARISON")

    for label, values in groups.items():

        print(
            f"{label:18s} "
            f"Mean={values['mean']:.2f} "
            f"95% CI=[{values['ci_low']:.2f}, "
            f"{values['ci_high']:.2f}] "
            f"(n={values['n']})"
        )

    return groups


# ============================================================
# LEARNING CURVES AND ABLATION
# ============================================================

def read_curve(condition, seed):

    path = (
        RESULT_DIR /
        f"learning_curve_{condition}_seed_{seed}.csv"
    )

    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def create_learning_curve_plot(summary):

    fig, ax = plt.subplots(figsize=(11, 6))

    for condition in ["unshaped", "shaped"]:

        seed_curves = [
            read_curve(condition, seed)
            for seed in TRAIN_SEEDS
        ]

        common_steps = sorted(
            set.intersection(
                *[
                    {int(r["timesteps"]) for r in curve}
                    for curve in seed_curves
                ]
            )
        )

        means = []
        lower = []
        upper = []

        for timestep in common_steps:

            values = []

            for curve in seed_curves:

                match = next(
                    r for r in curve
                    if int(r["timesteps"]) == timestep
                )

                values.append(float(match["mean_reward"]))

            metric = calculate_metric(values)

            means.append(metric["mean"])
            lower.append(metric["ci_low"])
            upper.append(metric["ci_high"])

        label = f"PPO ({condition})"

        ax.plot(common_steps, means, marker="o", label=label)

        ax.fill_between(
            common_steps,
            lower,
            upper,
            alpha=0.15
        )

    for baseline in ["Random", "Fixed"]:

        metric = summary[baseline]

        ax.axhline(
            metric["mean"],
            linestyle="--",
            label=f"{baseline} baseline"
        )

        ax.axhspan(
            metric["ci_low"],
            metric["ci_high"],
            alpha=0.08
        )

    ax.set_title("PPO Learning Curves and Policy Baselines")
    ax.set_xlabel("Training Timesteps")
    ax.set_ylabel("Raw Economic Evaluation Reward")
    ax.legend()
    ax.grid(alpha=0.25)

    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR / "learning_curves.png",
        dpi=200
    )

    plt.close(fig)


def create_final_returns_plot(summary):

    labels = list(summary.keys())

    means = [summary[x]["mean"] for x in labels]

    errors = [
        summary[x]["mean"] - summary[x]["ci_low"]
        for x in labels
    ]

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.bar(labels, means, yerr=errors, capsize=5)

    ax.set_ylabel("Mean Episode Economic Reward")
    ax.set_title("Policy Performance with 95% Confidence Intervals")

    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR / "policy_comparison.png",
        dpi=200
    )

    plt.close(fig)


def create_ablation_report(summary):

    fixed_threshold = summary["Fixed"]["mean"]

    results = []

    for condition in ["unshaped", "shaped"]:

        reached_times = []

        for seed in TRAIN_SEEDS:

            curve = read_curve(condition, seed)

            hits = [
                int(row["timesteps"])
                for row in curve
                if float(row["mean_reward"]) >= fixed_threshold
            ]

            if hits:
                reached_times.append(min(hits))

        mean_time = (
            float(np.mean(reached_times))
            if reached_times else ""
        )

        results.append({
            "condition": condition,
            "threshold_reward": fixed_threshold,
            "runs_reaching_threshold": len(reached_times),
            "total_runs": len(TRAIN_SEEDS),
            "mean_timesteps_to_threshold": mean_time
        })

    output_path = RESULT_DIR / "reward_shaping_ablation.csv"

    with open(output_path, "w", newline="") as f:

        writer = csv.DictWriter(
            f,
            fieldnames=[
                "condition",
                "threshold_reward",
                "runs_reaching_threshold",
                "total_runs",
                "mean_timesteps_to_threshold"
            ]
        )

        writer.writeheader()
        writer.writerows(results)

    print("\nREWARD SHAPING ABLATION")

    for row in results:
        print(row)


# ============================================================
# MAIN
# ============================================================

def main():

    print("\nPHASE 1: TRAINING")

    train_all()

    print("\nPHASE 2: EVALUATION")

    records = evaluate_all()

    print("\nPHASE 3: STATISTICS")

    summary = calculate_summary(records)

    print("\nPHASE 4: FIGURES")

    create_learning_curve_plot(summary)
    create_final_returns_plot(summary)

    print("\nPHASE 5: REWARD SHAPING ABLATION")

    create_ablation_report(summary)

    print("\nALL EXPERIMENTS COMPLETED")

    print(f"Models: {MODEL_DIR}")
    print(f"Results: {RESULT_DIR}")
    print(f"Figures: {FIGURE_DIR}")


if __name__ == "__main__":
    main()
