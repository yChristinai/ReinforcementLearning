import argparse
import csv
import json
from pathlib import Path
import numpy as np
import configuration as cfg
import common
import Function_Configurations as exp


def run_pilot(episodes_per_policy, output_dir):
    """Simulate pilot episodes and save their lengths and exit outcomes."""

    if episodes_per_policy < 1:
        raise ValueError("The number of pilot episodes must be positive.")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    episode_rows = []
    summaries = []

    for policy_name, settings in exp.PILOT_FIXED_ACTION_POLICIES.items():
        action_index = int(settings["action_index"])
        seed = int(settings["seed"])
        rng = exp.make_rng(seed)

        # Check that the fixed action is feasible at the pilot start state.
        feasible = cfg.feasible_action_indices(exp.PILOT_START_WEALTH)
        if action_index not in feasible:
            raise ValueError(
                f"Pilot action {action_index} is not feasible at "
                f"x0={exp.PILOT_START_WEALTH}."
            )

        lengths = []
        exit_states = []
        action_selector = (lambda wealth, chosen_action=action_index: chosen_action)

        for episode_number in range(1, episodes_per_policy + 1):
            trajectory = common.simulate_episode(
                start_wealth=exp.PILOT_START_WEALTH,
                action_selector=action_selector,
                rng=rng,
                max_steps=exp.EPISODE_SAFETY_LIMIT,
            )

            weeks_to_exit = len(trajectory)
            exit_state = trajectory[-1].next_state

            if exit_state not in (cfg.LOW_STATE, cfg.HIGH_STATE):
                raise RuntimeError(
                    "The simulated episode did not end in Low or High."
                )

            lengths.append(weeks_to_exit)
            exit_states.append(exit_state)

            episode_rows.append(
                {
                    "policy": policy_name,
                    "episode": episode_number,
                    "start_wealth": exp.PILOT_START_WEALTH,
                    "action_index_zero_based": action_index,
                    "portfolio_name": cfg.PORTFOLIO_NAMES[action_index],
                    "seed": seed,
                    "exit_state": exit_state,
                    "weeks_to_exit": weeks_to_exit,
                }
            )

        lengths_array = np.asarray(lengths, dtype=float)
        low_fraction = sum(
            state == cfg.LOW_STATE
            for state in exit_states
        ) / episodes_per_policy
        high_fraction = sum(
            state == cfg.HIGH_STATE
            for state in exit_states
        ) / episodes_per_policy

        summaries.append(
            {
                "policy": policy_name,
                "action_index_zero_based": action_index,
                "portfolio_name": cfg.PORTFOLIO_NAMES[action_index],
                "seed": seed,
                "episodes": episodes_per_policy,
                "mean_weeks_to_exit": float(np.mean(lengths_array)),
                "median_weeks_to_exit": float(np.median(lengths_array)),
                "p95_weeks_to_exit": float(
                    np.quantile(lengths_array, 0.95)
                ),
                "max_weeks_to_exit": int(np.max(lengths_array)),
                "low_exit_fraction": float(low_fraction),
                "high_exit_fraction": float(high_fraction),
            }
        )

    # Save individual episode lengths and exit states.
    episode_csv_path = output_dir / "pilot_episode_lengths.csv"

    with episode_csv_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as csv_file:
        writer = csv.DictWriter(
            csv_file,
            fieldnames=[
                "policy",
                "episode",
                "start_wealth",
                "action_index_zero_based",
                "portfolio_name",
                "seed",
                "exit_state",
                "weeks_to_exit",
            ],
        )
        writer.writeheader()
        writer.writerows(episode_rows)

    # Save summary statistics.
    summary_path = output_dir / "pilot_episode_length_summary.json"

    with summary_path.open("w", encoding="utf-8") as json_file:
        json.dump(
            {
                "pilot_episodes_per_policy": episodes_per_policy,
                "start_wealth": exp.PILOT_START_WEALTH,
                "safety_limit": exp.EPISODE_SAFETY_LIMIT,
                "results": summaries,
            },
            json_file,
            indent=2,
        )

    print("Episode-length pilot completed.")
    print(f"  Episodes per policy: {episodes_per_policy}")

    for summary in summaries:
        print(f"\n  Policy: {summary['policy']}")
        print(f"    Portfolio: {summary['portfolio_name']}")
        print(
            "    Mean / median weeks: "
            f"{summary['mean_weeks_to_exit']:.2f} / "
            f"{summary['median_weeks_to_exit']:.2f}"
        )
        print(
            "    95th percentile / maximum: "
            f"{summary['p95_weeks_to_exit']:.0f} / "
            f"{summary['max_weeks_to_exit']}"
        )
        print(
            "    Low / High exit fractions: "
            f"{summary['low_exit_fraction']:.3f} / "
            f"{summary['high_exit_fraction']:.3f}"
        )

    print(f"\n  Episode-level data: {episode_csv_path}")
    print(f"  Summary:            {summary_path}")

    return summaries


def main():
    parser = argparse.ArgumentParser(
        description="Pilot the episode lengths under fixed portfolios."
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=exp.PILOT_EPISODES_PER_POLICY,
        help=(
            "Number of pilot episodes per fixed-action policy "
            f"(default: {exp.PILOT_EPISODES_PER_POLICY})."
        ),
    )
    parser.add_argument(
        "--output-dir",
        default=exp.OUTPUT_DIR,
        help=f"Output directory (default: {exp.OUTPUT_DIR}).",
    )

    args = parser.parse_args()

    run_pilot(
        episodes_per_policy=args.episodes,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()