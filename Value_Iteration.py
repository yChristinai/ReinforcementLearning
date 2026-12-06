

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
    Precompute expected reward and non-terminal transition probabilities
    for every feasible state-action pair.

    For each state x and action a, the model stores:

        r(x, a) = E[U_alpha(Y)]
        P(x' | x, a), for x' in the wealth grid G

    The expected reward includes outcomes that exit to Low or High.
    The transition probabilities only include outcomes that continue
    to a wealth-grid state.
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
                    action_index,
                    expected_reward,
                    transition_probabilities,
                )
            )

        if not state_models:
            raise ValueError(
                f"No feasible action at wealth {wealth}."
            )

        models.append(state_models)

    return models


def calculate_action_values(state_models, value_vector, gamma):
    """
    Calculate action values for one state:
        q(x, a) = r(x, a) + gamma * sum_x' P(x'|x,a) v(x')
    Infeasible actions are assigned -infinity.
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
        continuation_value = float(
            np.dot(transition_probabilities, value_vector)
        )

        action_values[action_index] = (
            expected_reward + gamma * continuation_value
        )

    return action_values


def run_value_iteration(output_dir):
    """Run value iteration and save the figure and numerical results."""

    tolerance = float(exp.VALUE_ITERATION_TOLERANCE)
    gamma = float(cfg.GAMMA)
    max_sweeps = int(exp.VALUE_ITERATION_MAX_SWEEPS)

    if tolerance <= 0.0:
        raise ValueError("Value-iteration tolerance must be positive.")

    if not (0.0 < gamma < 1.0):
        raise ValueError("GAMMA must be in (0, 1).")

    if max_sweeps < 1:
        raise ValueError("Maximum number of sweeps must be positive.")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Precompute exact reward and transition models once.
    action_models = build_action_models()

    # Required initialization: v_0(x) = 0 for all non-terminal states.
    values = np.zeros(common.N_STATES, dtype=float)

    x0_index = common.wealth_to_state_index(cfg.X0)

    # Record sweep 0 as well as all updated sweeps for Figure 1.
    history = [
        {
            "sweep": 0,
            "value_at_x0": float(values[x0_index]),
            "max_value_change": None,
        }
    ]

    converged = False
    final_max_change = None
    completed_sweeps = 0

    for sweep in range(1, max_sweeps + 1):
        # Synchronous update: every state in this sweep uses the same
        # previous value vector, values.
        new_values = np.empty_like(values)

        for state_index, state_models in enumerate(action_models):
            action_values = calculate_action_values(
                state_models=state_models,
                value_vector=values,
                gamma=gamma,
            )

            new_values[state_index] = float(np.max(action_values))

        final_max_change = float(
            np.max(np.abs(new_values - values))
        )

        values = new_values
        completed_sweeps = sweep

        history.append(
            {
                "sweep": sweep,
                "value_at_x0": float(values[x0_index]),
                "max_value_change": final_max_change,
            }
        )

        # Use the assignment's stopping condition:
        # max_x |v_{k+1}(x) - v_k(x)| <= eta.
        if final_max_change <= tolerance:
            converged = True
            break

    if not converged:
        raise RuntimeError(
            f"Value iteration did not converge within {max_sweeps} sweeps. "
            f"Last max change was {final_max_change:.6e}; "
            f"tolerance is {tolerance:.6e}."
        )

    # Compute a greedy portfolio at x0 using the converged value vector.
    final_action_values = calculate_action_values(
        state_models=action_models[x0_index],
        value_vector=values,
        gamma=gamma,
    )

    greedy_action_index = common.greedy_action_index(
        wealth=cfg.X0,
        action_values=final_action_values,
        tie_tolerance=exp.VALUE_ITERATION_TIE_TOLERANCE,
    )

    final_value_at_x0 = float(values[x0_index])
    greedy_action_name = cfg.PORTFOLIO_NAMES[greedy_action_index]
    greedy_action_vector = list(cfg.D[greedy_action_index])


    # Save convergence history as CSV.
    history_path = output_dir / "task1_value_iteration_history.csv"

    with history_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as csv_file:
        writer = csv.DictWriter(
            csv_file,
            fieldnames=[
                "sweep",
                "value_at_x0",
                "max_value_change",
            ],
        )
        writer.writeheader()
        writer.writerows(history)


    # Save final values and greedy action as JSON.
    summary = {
        "task": "Task 1: Value iteration",
        "converged": converged,
        "sweeps": completed_sweeps,
        "tolerance": tolerance,
        "final_max_value_change": final_max_change,
        "gamma": gamma,
        "initial_wealth_x0": cfg.X0,
        "final_value_at_x0": final_value_at_x0,
        "greedy_action_at_x0": {
            "index_zero_based": int(greedy_action_index),
            "name": greedy_action_name,
            "investment_vector_dollars": greedy_action_vector,
            "cost_dollars": float(
                cfg.PORTFOLIO_COSTS[greedy_action_index]
            ),
            "action_value": float(
                final_action_values[greedy_action_index]
            ),
        },
        "tie_tolerance": float(
            exp.VALUE_ITERATION_TIE_TOLERANCE
        ),
        "final_values_by_wealth": [
            {
                "wealth": float(wealth),
                "value": float(values[state_index]),
            }
            for state_index, wealth in enumerate(cfg.G)
        ],
        "outputs": {
            "figure": "figure1_value_iteration.png",
            "history_csv": "task1_value_iteration_history.csv",
            "summary_json": "task1_value_iteration_summary.json",
        },
    }

    summary_path = output_dir / "task1_value_iteration_summary.json"

    with summary_path.open("w", encoding="utf-8") as json_file:
        json.dump(
            summary,
            json_file,
            indent=2,
        )


    # Generate Figure 1: v_k(x0) against sweep number k.
    sweep_numbers = [
        row["sweep"]
        for row in history
    ]
    values_at_x0 = [
        row["value_at_x0"]
        for row in history
    ]

    figure, axis = plt.subplots(
        figsize=(7.2, 4.4),
        constrained_layout=True,
    )

    axis.plot(
        sweep_numbers,
        values_at_x0,
        linewidth=1.8,
        color="tab:blue",
    )

    axis.axhline(
        final_value_at_x0,
        color="tab:orange",
        linestyle="--",
        linewidth=1.2,
        label=f"Final value = {final_value_at_x0:.8f}",
    )

    axis.set_xlabel("Value-iteration sweep $k$")
    axis.set_ylabel(r"$v_k(x_0)$")
    axis.set_title(
        "Value iteration at initial wealth "
        f"$x_0={cfg.X0}$\n"
        f"Greedy portfolio: {greedy_action_name}"
    )
    axis.grid(True, alpha=0.3)
    axis.legend()

    figure_path = output_dir / "figure1_value_iteration.png"
    figure.savefig(
        figure_path,
        dpi=200,
        bbox_inches="tight",
    )
    plt.close(figure)

    print("Task 1 value iteration completed.")
    print(f"  Converged after sweeps: {completed_sweeps}")
    print(f"  Tolerance:             {tolerance:.3e}")
    print(f"  Final max change:      {final_max_change:.3e}")
    print(f"  Final v(x0):           {final_value_at_x0:.10f}")
    print(f"  Greedy portfolio:      {greedy_action_name}")
    print(f"  Portfolio vector:      {greedy_action_vector}")
    print(f"  Figure:                {figure_path}")
    print(f"  History CSV:           {history_path}")
    print(f"  Summary JSON:          {summary_path}")

    return summary


def main():
    parser = argparse.ArgumentParser(
        description="Run Task 1 value iteration."
    )
    parser.add_argument(
        "--output-dir",
        default=exp.OUTPUT_DIR,
        help=(
            "Directory for the figure and result files "
            f"(default: {exp.OUTPUT_DIR})."
        ),
    )

    args = parser.parse_args()
    run_value_iteration(args.output_dir)


if __name__ == "__main__":
    main()