import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import configuration as cfg
import common
import Function_Configurations as exp


def build_action_models():
    """
    Precompute expected rewards and non-terminal transition probabilities
    for every feasible state-action pair.
    """
    models = []

    for wealth in cfg.G:
        state_models = []

        for action_index in cfg.feasible_action_indices(wealth):
            expected_reward, transition_probabilities = (
                common.exact_action_model(
                    wealth,
                    action_index,
                )
            )

            state_models.append(
                (
                    int(action_index),
                    float(expected_reward),
                    transition_probabilities,
                )
            )

        if not state_models:
            raise ValueError(
                f"No feasible action at wealth {wealth}."
            )

        models.append(state_models)

    return models


def evaluate_policy_and_check_residual(policy, gamma, tolerance):
    """
    Evaluate a policy under the known market law and check its Bellman residual.

    Policy evaluation solves:

        v_pi = r_pi + gamma * P_pi @ v_pi

    where P_pi contains only transitions to non-terminal grid states.
    The immediate reward vector includes the reward from the exit trade.
    """
    values = common.evaluate_policy_exact(
        policy=policy,
        gamma=gamma,
    )

    reward_vector, transition_matrix = common.exact_policy_model(policy)

    bellman_update = (
        reward_vector
        + gamma * transition_matrix @ values
    )

    residual = float(
        np.max(np.abs(values - bellman_update))
    )

    if residual > tolerance:
        raise RuntimeError(
            "Policy evaluation residual exceeds its tolerance: "
            f"{residual:.3e} > {tolerance:.3e}."
        )

    return values, residual


def calculate_action_values(state_models, value_vector, gamma):
    """
    Calculate q(x, a) = r(x, a) + gamma * P(x, a) @ v.

    Infeasible actions are assigned negative infinity.
    """
    action_values = np.full(
        common.N_ACTIONS,
        -np.inf,
        dtype=float,
    )

    for (
        action_index,
        expected_reward,
        transition_probabilities,
    ) in state_models:
        action_values[action_index] = (
            expected_reward
            + gamma
            * float(np.dot(transition_probabilities, value_vector))
        )

    return action_values


def improve_policy(policy, values, action_models):
    """
    Perform one greedy policy-improvement step.

    If the current action is tied with a greedy action, retain it as
    required by the assignment.
    """
    gamma = float(cfg.GAMMA)
    tie_tolerance = float(
        exp.POLICY_IMPROVEMENT_TIE_TOLERANCE
    )

    improved_policy = np.array(policy, dtype=int, copy=True)

    for state_index, wealth in enumerate(cfg.G):
        action_values = calculate_action_values(
            state_models=action_models[state_index],
            value_vector=values,
            gamma=gamma,
        )

        improved_policy[state_index] = common.greedy_action_index(
            wealth=wealth,
            action_values=action_values,
            tie_tolerance=tie_tolerance,
            keep_action=int(policy[state_index]),
        )

    return improved_policy


def select_policy_rounds(number_of_snapshots):
    """
    Select representative policy rounds for Table 1.

    The selected rounds include the initial policy, the first improvement
    if available, a middle round if available, and the final policy.
    """
    if number_of_snapshots < 1:
        raise ValueError("At least one policy snapshot is required.")

    last_round = number_of_snapshots - 1
    selected = {0, last_round}

    if last_round >= 1:
        selected.add(1)

    if last_round >= 2:
        selected.add(last_round // 2)

    return sorted(selected)


def select_table_wealth_levels():
    """
    Select a few grid wealth levels for Table 1:
    the lowest grid point, x0, and the highest grid point.
    """
    candidates = (cfg.G[0], cfg.X0, cfg.G[-1])

    # Preserve order while removing duplicates.
    selected = []
    for wealth in candidates:
        if wealth not in selected:
            selected.append(wealth)

    return selected


def write_policy_table(
    output_path,
    selected_rounds,
    selected_wealths,
    policy_snapshots,
):
    # Write selected policy choices to a CSV file.
    fieldnames = [
        "policy_round",
        "wealth",
        "action_index_zero_based",
        "portfolio_name",
        "investment_vector_dollars",
        "portfolio_cost_dollars",
    ]

    with Path(output_path).open(
        "w",
        newline="",
        encoding="utf-8",
    ) as csv_file:
        writer = csv.DictWriter(
            csv_file,
            fieldnames=fieldnames,
        )
        writer.writeheader()

        for policy_round in selected_rounds:
            policy = policy_snapshots[policy_round]

            for wealth in selected_wealths:
                state_index = common.wealth_to_state_index(wealth)
                action_index = int(policy[state_index])

                writer.writerow(
                    {
                        "policy_round": policy_round,
                        "wealth": wealth,
                        "action_index_zero_based": action_index,
                        "portfolio_name": cfg.PORTFOLIO_NAMES[
                            action_index
                        ],
                        "investment_vector_dollars": json.dumps(
                            [
                                float(amount)
                                for amount in cfg.D[action_index]
                            ]
                        ),
                        "portfolio_cost_dollars": float(
                            cfg.PORTFOLIO_COSTS[action_index]
                        ),
                    }
                )


def compare_with_task1(output_dir, value_at_x0):
    """Compare the two methods' values at x0."""
    task1_path = (
        Path(output_dir)
        / "task1_value_iteration_summary.json"
    )

    if not task1_path.exists():
        return None

    with task1_path.open("r", encoding="utf-8") as json_file:
        task1_summary = json.load(json_file)

    task1_value = float(task1_summary["final_value_at_x0"])
    difference = float(value_at_x0 - task1_value)

    # Value iteration stops based on the maximum change between sweeps.
    agreement_tolerance = max(
        1e-8,
        10.0 * float(exp.VALUE_ITERATION_TOLERANCE),
    )

    return {
        "task1_value_at_x0": task1_value,
        "task2_value_at_x0": float(value_at_x0),
        "absolute_difference": abs(difference),
        "signed_difference_task2_minus_task1": difference,
        "agreement_tolerance": agreement_tolerance,
        "agree_within_tolerance": (
            abs(difference) <= agreement_tolerance
        ),
        "task1_summary_path": str(task1_path),
    }


def run_policy_iteration(output_dir):
    """Run policy iteration and save Figure 2, Table 1, and summaries."""
    gamma = float(cfg.GAMMA)
    max_rounds = int(exp.POLICY_ITERATION_MAX_ROUNDS)
    evaluation_tolerance = float(
        exp.POLICY_EVALUATION_RESIDUAL_TOLERANCE
    )

    if not (0.0 < gamma < 1.0):
        raise ValueError("GAMMA must be in (0, 1).")

    if max_rounds < 1:
        raise ValueError("Maximum number of policy rounds must be positive.")

    if evaluation_tolerance <= 0.0:
        raise ValueError(
            "Policy-evaluation tolerance must be positive."
        )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Precompute the exact one-step model for all feasible actions.
    action_models = build_action_models()

    # Load and validate the configured deterministic initial policy.
    policy = np.asarray(
        exp.POLICY_ITERATION_INITIAL_POLICY,
        dtype=int,
    )

    if policy.shape != (common.N_STATES,):
        raise ValueError(
            "The initial policy must contain one action for every grid state."
        )

    # This also checks that actions are feasible at their respective states.
    common.policy_to_probabilities(policy)

    # Evaluate the initial policy: policy round j = 0.
    values, residual = evaluate_policy_and_check_residual(
        policy=policy,
        gamma=gamma,
        tolerance=evaluation_tolerance,
    )

    x0_index = common.wealth_to_state_index(cfg.X0)

    history = [
        {
            "policy_round": 0,
            "value_at_x0": float(values[x0_index]),
            "max_bellman_residual": residual,
        }
    ]

    # Store policy and value snapshots
    policy_snapshots = [policy.copy()]
    value_snapshots = [values.copy()]

    converged = False
    convergence_check_round = None

    # Each loop iteration performs one policy-improvement check.
    for improvement_round in range(1, max_rounds + 1):
        improved_policy = improve_policy(
            policy=policy,
            values=values,
            action_models=action_models,
        )

        # If the policy is unchanged, policy iteration has converged.
        if np.array_equal(improved_policy, policy):
            converged = True
            convergence_check_round = improvement_round
            break

        # Accept the improved policy and evaluate it.
        policy = improved_policy

        values, residual = evaluate_policy_and_check_residual(
            policy=policy,
            gamma=gamma,
            tolerance=evaluation_tolerance,
        )

        policy_snapshots.append(policy.copy())
        value_snapshots.append(values.copy())

        history.append(
            {
                "policy_round": len(policy_snapshots) - 1,
                "value_at_x0": float(values[x0_index]),
                "max_bellman_residual": residual,
            }
        )

    if not converged:
        raise RuntimeError(
            "Policy iteration did not converge within "
            f"{max_rounds} improvement checks."
        )

    final_value_at_x0 = float(values[x0_index])
    accepted_improvements = len(policy_snapshots) - 1


    # Write the policy-round history.
    history_path = output_dir / "task2_policy_iteration_history.csv"

    with history_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as csv_file:
        writer = csv.DictWriter(
            csv_file,
            fieldnames=[
                "policy_round",
                "value_at_x0",
                "max_bellman_residual",
            ],
        )
        writer.writeheader()
        writer.writerows(history)


    # Write values for every wealth state and saved policy round.
    state_values_path = (
        output_dir / "task2_policy_iteration_state_values.csv"
    )

    with state_values_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as csv_file:
        writer = csv.DictWriter(
            csv_file,
            fieldnames=[
                "policy_round",
                "wealth",
                "value",
            ],
        )
        writer.writeheader()

        for policy_round, value_vector in enumerate(value_snapshots):
            for state_index, wealth in enumerate(cfg.G):
                writer.writerow(
                    {
                        "policy_round": policy_round,
                        "wealth": wealth,
                        "value": float(value_vector[state_index]),
                    }
                )


    # Write Table 1: selected policy rounds and wealth levels.
    selected_rounds = select_policy_rounds(
        number_of_snapshots=len(policy_snapshots)
    )
    selected_wealths = select_table_wealth_levels()

    table1_path = output_dir / "table1_policy_choices.csv"

    write_policy_table(
        output_path=table1_path,
        selected_rounds=selected_rounds,
        selected_wealths=selected_wealths,
        policy_snapshots=policy_snapshots,
    )


    # Compare with Task 1, if its summary file is available.
    task1_comparison = compare_with_task1(
        output_dir=output_dir,
        value_at_x0=final_value_at_x0,
    )


    # Save a machine-readable summary.
    final_policy_by_wealth = []

    for state_index, wealth in enumerate(cfg.G):
        action_index = int(policy[state_index])

        final_policy_by_wealth.append(
            {
                "wealth": float(wealth),
                "action_index_zero_based": action_index,
                "portfolio_name": cfg.PORTFOLIO_NAMES[action_index],
                "investment_vector_dollars": [
                    float(amount)
                    for amount in cfg.D[action_index]
                ],
                "portfolio_cost_dollars": float(
                    cfg.PORTFOLIO_COSTS[action_index]
                ),
            }
        )

    final_action_at_x0_index = int(policy[x0_index])

    summary = {
        "task": "Task 2: Policy iteration",
        "converged": converged,
        "accepted_policy_improvements": accepted_improvements,
        "policy_snapshots_recorded": len(policy_snapshots),
        "convergence_check_round": convergence_check_round,
        "initial_policy_action_index": int(
            exp.POLICY_ITERATION_INITIAL_ACTION_INDEX
        ),
        "initial_policy_action_name": cfg.PORTFOLIO_NAMES[
            exp.POLICY_ITERATION_INITIAL_ACTION_INDEX
        ],
        "gamma": gamma,
        "policy_evaluation_method": (
            "Direct solution of (I - gamma * P_pi) v_pi = r_pi"
        ),
        "policy_evaluation_residual_tolerance": (
            evaluation_tolerance
        ),
        "policy_improvement_tie_tolerance": float(
            exp.POLICY_IMPROVEMENT_TIE_TOLERANCE
        ),
        "final_max_bellman_residual": float(residual),
        "initial_wealth_x0": cfg.X0,
        "final_value_at_x0": final_value_at_x0,
        "final_action_at_x0": {
            "index_zero_based": final_action_at_x0_index,
            "name": cfg.PORTFOLIO_NAMES[
                final_action_at_x0_index
            ],
            "investment_vector_dollars": [
                float(amount)
                for amount in cfg.D[final_action_at_x0_index]
            ],
            "cost_dollars": float(
                cfg.PORTFOLIO_COSTS[final_action_at_x0_index]
            ),
        },
        "final_policy_by_wealth": final_policy_by_wealth,
        "table1_selected_rounds": selected_rounds,
        "table1_selected_wealths": [
            float(wealth)
            for wealth in selected_wealths
        ],
        "task1_comparison": task1_comparison,
        "outputs": {
            "figure": "figure2_policy_iteration.png",
            "table1_csv": "table1_policy_choices.csv",
            "history_csv": "task2_policy_iteration_history.csv",
            "state_values_csv": (
                "task2_policy_iteration_state_values.csv"
            ),
            "summary_json": (
                "task2_policy_iteration_summary.json"
            ),
        },
    }

    summary_path = (
        output_dir / "task2_policy_iteration_summary.json"
    )

    with summary_path.open("w", encoding="utf-8") as json_file:
        json.dump(summary, json_file, indent=2)


    # Plot Figure 2: v_pi_j(x0) against policy round j.
    policy_rounds = [
        row["policy_round"]
        for row in history
    ]
    values_at_x0 = [
        row["value_at_x0"]
        for row in history
    ]

    final_action_name = cfg.PORTFOLIO_NAMES[
        final_action_at_x0_index
    ]

    figure, axis = plt.subplots(
        figsize=(7.2, 4.4),
        constrained_layout=True,
    )

    axis.plot(
        policy_rounds,
        values_at_x0,
        marker="o",
        linewidth=1.8,
        color="tab:green",
    )

    axis.axhline(
        final_value_at_x0,
        color="tab:orange",
        linestyle="--",
        linewidth=1.2,
        label=f"Final value = {final_value_at_x0:.8f}",
    )

    axis.set_xlabel(r"Policy round $j$")
    axis.set_ylabel(r"$v_{\pi_j}(x_0)$")
    axis.set_title(
        "Policy iteration at initial wealth "
        f"$x_0={cfg.X0}$\n"
        f"Final portfolio at $x_0$: {final_action_name}"
    )

    if len(policy_rounds) <= 20:
        axis.set_xticks(policy_rounds)

    axis.grid(True, alpha=0.3)
    axis.legend()

    figure_path = output_dir / "figure2_policy_iteration.png"
    figure.savefig(
        figure_path,
        dpi=200,
        bbox_inches="tight",
    )
    plt.close(figure)


    # Print a run summary.
    print("Task 2 policy iteration completed.")
    print(f"  Accepted policy improvements: {accepted_improvements}")
    print(f"  Convergence check round:       {convergence_check_round}")
    print(f"  Final Bellman residual:        {residual:.3e}")
    print(f"  Final v(x0):                   {final_value_at_x0:.10f}")
    print(f"  Final portfolio at x0:         {final_action_name}")

    if task1_comparison is None:
        print(
            "  Task 1 comparison:             unavailable "
            "(run Task 1 in the same output directory first)"
        )
    else:
        print(
            "  Difference from Task 1:        "
            f"{task1_comparison['absolute_difference']:.3e}"
        )
        print(
            "  Agreement within tolerance:    "
            f"{task1_comparison['agree_within_tolerance']}"
        )

    print(f"  Figure 2:                      {figure_path}")
    print(f"  Table 1 CSV:                   {table1_path}")
    print(f"  History CSV:                   {history_path}")
    print(f"  Summary JSON:                  {summary_path}")

    return summary


def main():
    parser = argparse.ArgumentParser(
        description="Run Task 2 policy iteration."
    )
    parser.add_argument(
        "--output-dir",
        default=exp.OUTPUT_DIR,
        help=(
            "Directory for figures and result files "
            f"(default: {exp.OUTPUT_DIR})."
        ),
    )

    args = parser.parse_args()
    run_policy_iteration(args.output_dir)


if __name__ == "__main__":
    main()