import argparse
import csv
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import configuration as cfg
import common
import Function_Configurations as exp


def load_v_star_benchmark(output_dir):
    task2_path = Path(output_dir) / "task2_policy_iteration_summary.json"
    if task2_path.exists():
        with task2_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
            v_star = float(data["final_value_at_x0"])
            print(f"Loaded v*(x0) benchmark from Task 2: {v_star:.10f}")
            return v_star

    print("Task 2 summary not found. Computing v* via exact policy iteration...")

    policy = np.asarray(exp.POLICY_ITERATION_INITIAL_POLICY, dtype=int)
    for _ in range(exp.POLICY_ITERATION_MAX_ROUNDS):
        values = common.evaluate_policy_exact(policy)
        action_models = [
            [
                (a, *common.exact_action_model(w, a))
                for a in cfg.feasible_action_indices(w)
            ]
            for w in cfg.G
        ]
        improved = np.array(policy, copy=True)
        for s_idx, w in enumerate(cfg.G):
            q_vals = np.full(common.N_ACTIONS, -np.inf)
            for a_idx, r_exp, p_trans in action_models[s_idx]:
                q_vals[a_idx] = r_exp + cfg.GAMMA * np.dot(p_trans, values)
            improved[s_idx] = common.greedy_action_index(
                w, q_vals, exp.POLICY_IMPROVEMENT_TIE_TOLERANCE, keep_action=policy[s_idx]
            )
        if np.array_equal(improved, policy):
            break
        policy = improved

    x0_idx = common.wealth_to_state_index(cfg.X0)
    v_star = float(values[x0_idx])
    print(f"Computed v*(x0) benchmark: {v_star:.10f}")
    return v_star


class FirstVisitMCControl:
    """Implements first-visit Monte Carlo control for: Exploring Starts and On-policy epsilon-greedy. """

    def __init__(self, mode, seed, epsilon=None):
        self.mode = mode  # "exploring_starts" or "epsilon_greedy"
        self.epsilon = epsilon
        self.seed = 2608367
        self.rng = exp.make_rng(self.seed)

        # Q-table: Q(s, a) and count N(s, a)
        self.q_table = np.zeros((common.N_STATES, common.N_ACTIONS), dtype=float)
        self.n_table = np.zeros((common.N_STATES, common.N_ACTIONS), dtype=np.int64)

        # Mark infeasible actions with -infinity to prevent them from being chosen
        for s_idx, wealth in enumerate(cfg.G):
            feasible = set(cfg.feasible_action_indices(wealth))
            for a_idx in range(common.N_ACTIONS):
                if a_idx not in feasible:
                    self.q_table[s_idx, a_idx] = -np.inf

        # Current greedy policy g(x)
        self.greedy_policy = np.asarray(exp.MC_INITIAL_GREEDY_POLICY, dtype=int).copy()

    def get_action_for_simulation(self, wealth):
        """Action selection during episode rollout."""
        s_idx = common.wealth_to_state_index(wealth)
        if self.mode == "exploring_starts":
            # Follow deterministic greedy policy after the first exploring step
            return int(self.greedy_policy[s_idx])
        elif self.mode == "epsilon_greedy":
            # On-policy epsilon-greedy selection
            return common.sample_epsilon_greedy_action(
                wealth=wealth,
                greedy_actions=self.greedy_policy,
                epsilon=self.epsilon,
                rng=self.rng,
            )
        else:
            raise ValueError(f"Unknown mode: {self.mode}")

    def run_episode(self):
        """Simulate a single episode and perform first-visit MC update."""
        if self.mode == "exploring_starts":
            # Exploring Starts: choose (X0, A0) uniformly from all feasible pairs
            pair_idx = self.rng.integers(0, len(exp.EXPLORING_STARTS_PAIRS))
            start_s_idx, first_action = exp.EXPLORING_STARTS_PAIRS[pair_idx]
            start_wealth = cfg.G[start_s_idx]

            trajectory = common.simulate_episode(
                start_wealth=start_wealth,
                action_selector=self.get_action_for_simulation,
                rng=self.rng,
                first_action_index=first_action,
                max_steps=exp.EPISODE_SAFETY_LIMIT,
            )
        else:
            # Epsilon-greedy: always start at x0
            trajectory = common.simulate_episode(
                start_wealth=cfg.X0,
                action_selector=self.get_action_for_simulation,
                rng=self.rng,
                first_action_index=None,
                max_steps=exp.EPISODE_SAFETY_LIMIT,
            )

        # Extract first-visit discounted returns
        fv_returns = common.first_visit_returns(trajectory, gamma=cfg.GAMMA)

        visited_states = set()
        for s_idx, a_idx, g_t in fv_returns:
            self.n_table[s_idx, a_idx] += 1
            # Incremental sample mean update: Q += (G - Q) / N
            self.q_table[s_idx, a_idx] += (
                g_t - self.q_table[s_idx, a_idx]
            ) / self.n_table[s_idx, a_idx]
            visited_states.add(s_idx)

        # Policy improvement: update g_n(x) only at visited states
        for s_idx in visited_states:
            wealth = cfg.G[s_idx]
            self.greedy_policy[s_idx] = common.greedy_action_index(
                wealth=wealth,
                action_values=self.q_table[s_idx],
                tie_tolerance=exp.MC_GREEDY_TIE_TOLERANCE,
            )

    def evaluate_exact_at_x0(self):
        """
        For Exploring Starts: evaluate deterministic greedy policy.
        For Epsilon-Greedy: evaluate stochastic epsilon-greedy policy.
        """
        x0_idx = common.wealth_to_state_index(cfg.X0)
        if self.mode == "exploring_starts":
            policy_matrix = common.policy_to_probabilities(self.greedy_policy)
        else:
            policy_matrix = common.epsilon_greedy_policy_matrix(
                self.greedy_policy, self.epsilon
            )

        values = common.evaluate_policy_exact(policy_matrix, gamma=cfg.GAMMA)
        return float(values[x0_idx]), int(self.greedy_policy[x0_idx])


def run_task3(output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    v_star = load_v_star_benchmark(output_dir)
    checkpoints = sorted(list(exp.MC_EVALUATION_CHECKPOINTS))
    total_episodes = exp.MC_TRAINING_EPISODES_PER_RUN

    # Define the 3 runs
    runs = [
        {
            "id": "exploring_starts",
            "label": "Exploring Starts (greedy eval)",
            "mode": "exploring_starts",
            "seed": exp.EXPLORING_STARTS_SEED,
            "epsilon": None,
            "color": "tab:blue",
        },
        {
            "id": "epsilon_005",
            "label": r"$\epsilon$-greedy ($\epsilon=0.05$)",
            "mode": "epsilon_greedy",
            "seed": exp.EPSILON_GREEDY_RUNS["epsilon_005"]["seed"],
            "epsilon": exp.EPSILON_GREEDY_RUNS["epsilon_005"]["epsilon"],
            "color": "tab:orange",
        },
        {
            "id": "epsilon_020",
            "label": r"$\epsilon$-greedy ($\epsilon=0.20$)",
            "mode": "epsilon_greedy",
            "seed": exp.EPSILON_GREEDY_RUNS["epsilon_020"]["seed"],
            "epsilon": exp.EPSILON_GREEDY_RUNS["epsilon_020"]["epsilon"],
            "color": "tab:green",
        },
    ]

    all_results = {}
    controllers = {}

    checkpoint_set = set(checkpoints)

    print(f"\nStarting Task 3 Monte Carlo training ({total_episodes} episodes/run)...")

    for run_info in runs:
        run_id = run_info["id"]
        print(f"\n--- Training Run: {run_info['label']} (Seed: {run_info['seed']}) ---")
        mc = FirstVisitMCControl(
            mode=run_info["mode"],
            seed=run_info["seed"],
            epsilon=run_info["epsilon"],
        )
        controllers[run_id] = mc

        records = []
        for ep in range(1, total_episodes + 1):
            mc.run_episode()

            if ep in checkpoint_set:
                v_eval, g_x0 = mc.evaluate_exact_at_x0()
                gap = max(0.0, v_star - v_eval)  # Gap is non-negative theoretically
                records.append(
                    {
                        "episode": ep,
                        "v_eval": v_eval,
                        "gap": gap,
                        "greedy_action_at_x0": g_x0,
                        "greedy_action_name": cfg.PORTFOLIO_NAMES[g_x0],
                    }
                )
                print(
                    f"  Episode {ep:6d} | v(x0): {v_eval:.6f} | "
                    f"Gap: {gap:.6e} | Action at x0: {cfg.PORTFOLIO_NAMES[g_x0]}"
                )

        all_results[run_id] = {
            "info": run_info,
            "checkpoints": records,
        }


    # Plot Figure 3: Gap vs Training Episodes
    fig, ax = plt.subplots(figsize=(8.0, 5.0), constrained_layout=True)

    caption_lines = []

    for run_info in runs:
        run_id = run_info["id"]
        c_data = all_results[run_id]["checkpoints"]
        eps = [item["episode"] for item in c_data]
        gaps = [item["gap"] for item in c_data]

        first_act = c_data[0]["greedy_action_name"]
        last_act = c_data[-1]["greedy_action_name"]

        ax.plot(
            eps,
            gaps,
            marker="o",
            linewidth=1.8,
            color=run_info["color"],
            label=run_info["label"],
        )

        caption_lines.append(
            f"{run_info['label']}: first ep g(x0)='{first_act}', last ep g(x0)='{last_act}'"
        )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Training Episodes $n$ (log scale)")
    ax.set_ylabel(r"Optimality Gap: $v^*(x_0) - v_{\pi_n}(x_0)$ (log scale)")
    ax.set_title(
        r"Task 3: First-Visit MC Control Convergence at $x_0=26$"
        f"\nBenchmark $v^*(x_0)={v_star:.6f}$"
    )
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()

    fig3_path = output_dir / "figure3_mc_gap.png"
    fig.savefig(fig3_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    print(f"\nFigure 3 saved to: {fig3_path}")
    print("Caption annotations for Figure 3:")
    for line in caption_lines:
        print(f"  * {line}")


    # Create Table 2: Fresh episode test of final policies
    test_episodes = exp.TABLE2_TEST_EPISODES_PER_POLICY
    print(f"\nRunning fresh test episodes for Table 2 ({test_episodes} per policy)...")

    # Policy 1: Final Exploring Starts greedy policy
    es_mc = controllers["exploring_starts"]
    es_greedy_policy = es_mc.greedy_policy.copy()
    es_test_rng = exp.make_rng(exp.TABLE2_TEST_SEEDS["exploring_starts_final_greedy"])

    # Policy 2: Final epsilon-greedy policy (epsilon = 0.05)
    eps_mc = controllers["epsilon_005"]
    eps_greedy_policy = eps_mc.greedy_policy.copy()
    eps_test_epsilon = eps_mc.epsilon
    eps_test_rng = exp.make_rng(
        exp.TABLE2_TEST_SEEDS["epsilon_005_final_epsilon_greedy"]
    )

    test_configs = [
        {
            "name": "Final Exploring Starts (Greedy)",
            "policy_type": "Deterministic Greedy",
            "action_selector": lambda w, pol=es_greedy_policy: pol[
                common.wealth_to_state_index(w)
            ],
            "rng": es_test_rng,
            "chosen_portfolio_at_x0": cfg.PORTFOLIO_NAMES[
                es_greedy_policy[common.wealth_to_state_index(cfg.X0)]
            ],
        },
        {
            "name": f"Final On-policy epsilon-greedy (eps={eps_test_epsilon})",
            "policy_type": f"Stochastic (eps={eps_test_epsilon})",
            "action_selector": lambda w, pol=eps_greedy_policy, eps=eps_test_epsilon, r=eps_test_rng: common.sample_epsilon_greedy_action(
                w, pol, eps, r
            ),
            "rng": eps_test_rng,
            "chosen_portfolio_at_x0": cfg.PORTFOLIO_NAMES[
                eps_greedy_policy[common.wealth_to_state_index(cfg.X0)]
            ],
        },
    ]

    table2_rows = []
    for t_cfg in test_configs:
        low_count = 0
        high_count = 0
        total_weeks = 0

        for _ in range(test_episodes):
            traj = common.simulate_episode(
                start_wealth=cfg.X0,
                action_selector=t_cfg["action_selector"],
                rng=t_cfg["rng"],
                max_steps=exp.EPISODE_SAFETY_LIMIT,
            )
            total_weeks += len(traj)
            exit_s = traj[-1].next_state
            if exit_s == cfg.LOW_STATE:
                low_count += 1
            elif exit_s == cfg.HIGH_STATE:
                high_count += 1
            else:
                raise RuntimeError(f"Unexpected exit state: {exit_s}")

        low_frac = low_count / test_episodes
        high_frac = high_count / test_episodes
        mean_weeks = total_weeks / test_episodes

        table2_rows.append(
            {
                "Policy": t_cfg["name"],
                "Policy Type": t_cfg["policy_type"],
                "Greedy Action at x0": t_cfg["chosen_portfolio_at_x0"],
                "Test Episodes": test_episodes,
                "Lower Exit Fraction": f"{low_frac:.4f}",
                "Upper Exit Fraction": f"{high_frac:.4f}",
                "Mean Weeks to Exit": f"{mean_weeks:.2f}",
            }
        )

    table2_path = output_dir / "table2_test_results.csv"
    with table2_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(table2_rows[0].keys()))
        writer.writeheader()
        writer.writerows(table2_rows)

    print(f"\nTable 2 saved to: {table2_path}")
    print("\n--- Table 2 Summary ---")
    for row in table2_rows:
        print(
            f"  {row['Policy']}:\n"
            f"    Greedy Action at x0: {row['GreedyAction at x0'] if 'GreedyAction at x0' in row else row['Greedy Action at x0']}\n"
            f"    Low Exit: {row['Lower Exit Fraction']} | High Exit: {row['Upper Exit Fraction']} | Mean Weeks: {row['Mean Weeks to Exit']}"
        )

    # Save complete JSON summary
    summary_path = output_dir / "task3_mc_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "v_star_benchmark": v_star,
                "training_results": all_results,
                "table2_results": table2_rows,
                "caption_lines": caption_lines,
            },
            f,
            indent=2,
            default=str,
        )
    print(f"Task 3 detailed summary saved to: {summary_path}")


def main():
    parser = argparse.ArgumentParser(description="Run Task 3 First-visit MC control.")
    parser.add_argument(
        "--output-dir",
        default=exp.OUTPUT_DIR,
        help=f"Output directory (default: {exp.OUTPUT_DIR})",
    )
    args = parser.parse_args()
    run_task3(args.output_dir)


if __name__ == "__main__":
    main()