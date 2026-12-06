import numpy as np
import configuration as model


OUTPUT_DIR = "results"

# For Task 1
VALUE_ITERATION_TOLERANCE = model.VALUE_ITERATION_TOLERANCE
VALUE_ITERATION_MAX_SWEEPS = 100_000
VALUE_ITERATION_TIE_TOLERANCE = 1e-12



# For Task 2
POLICY_ITERATION_INITIAL_ACTION_INDEX = 0
POLICY_ITERATION_INITIAL_POLICY = tuple(POLICY_ITERATION_INITIAL_ACTION_INDEX for _ in model.G)
POLICY_EVALUATION_RESIDUAL_TOLERANCE = 1e-10
POLICY_IMPROVEMENT_TIE_TOLERANCE = 1e-12
POLICY_ITERATION_MAX_ROUNDS = 1_000



# For task 3
MC_INITIAL_Q_VALUE = 0.0
MC_GREEDY_TIE_TOLERANCE = 1e-12

# Assume each run has 20,000 episodes
MC_TRAINING_EPISODES_PER_RUN = 20_000

MC_EVALUATION_CHECKPOINTS = (1, 100, 500, 1_000, 2_500, 5_000, 10_000, 20_000)

# The program will raise an error when an episode reaches this length without exiting
EPISODE_SAFETY_LIMIT = 100_000

EXPLORING_STARTS_DISTRIBUTION = ("uniform_over_all_feasible_state_action_pairs")

# Build the set of feasible (state_index, action_index) pairs.
EXPLORING_STARTS_PAIRS = tuple((state_index, action_index) for state_index, wealth in enumerate(model.G)
    for action_index in model.feasible_action_indices(wealth))


# Epsilon-greedy runs. Each run starts from x0
EPSILON_GREEDY_RUNS = {"epsilon_005": {"epsilon": 0.05, "seed": 2608367,}, "epsilon_020": {"epsilon": 0.20, "seed": 6083672}}

# Exploring Starts has its own training seed.
EXPLORING_STARTS_SEED = 8367260

# Exploring Starts and the epsilon-greedy runs each start with their own deterministic policy.
# The initial greedy action is portfolio index 0.
MC_INITIAL_GREEDY_ACTION_INDEX = 0
MC_INITIAL_GREEDY_POLICY = tuple(MC_INITIAL_GREEDY_ACTION_INDEX for _ in model.G)



# Episode-length pilot
# Run pilot episodes from x0 using two fixed policies:
#   - always choose portfolio 0: $20 in Stock 1, p(up)=0.25
#   - always choose portfolio 9: $20 in Stock 10, p(up)=0.70
#
# These provide a rough indication of episode lengths under a downward- and
# upward-drifting policy. They are pilot runs, not MC training runs.
PILOT_START_WEALTH = model.X0
PILOT_EPISODES_PER_POLICY = 1_000

PILOT_FIXED_ACTION_POLICIES = {"always_stock_1": {"action_index": 0, "seed": 3672608}, "always_stock_10": {
        "action_index": model.N_STOCKS - 1, "seed": 6726083   }}



# Task 3: Table 2 fresh-episode test
# Test the epsilon=0.05 run here.
TABLE2_EPSILON_RUN_ID = "epsilon_005"

# Both policies are tested on the same number of fresh episodes.
TABLE2_TEST_EPISODES_PER_POLICY = 10_000

# Use test seeds distinct from the training seeds.
TABLE2_TEST_SEEDS = {"exploring_starts_final_greedy": 7260836, "epsilon_005_final_epsilon_greedy": 26083670}



# Random-number generation
RANDOM_BIT_GENERATOR = "PCG64"


def make_rng(seed):
    """Create a reproducible NumPy random-number generator."""
    return np.random.Generator(np.random.PCG64(int(seed)))



# Validation
def validate_experiment_config():
    """Check that experiment settings are internally consistent."""

    if MC_TRAINING_EPISODES_PER_RUN < 1:
        raise ValueError("The MC training budget must be positive.")

    if not MC_EVALUATION_CHECKPOINTS:
        raise ValueError("At least one MC evaluation checkpoint is required.")

    if tuple(sorted(set(MC_EVALUATION_CHECKPOINTS))) != (
        MC_EVALUATION_CHECKPOINTS
    ):
        raise ValueError(
            "MC checkpoints must be strictly increasing and have no duplicates."
        )

    if MC_EVALUATION_CHECKPOINTS[0] < 1:
        raise ValueError("MC checkpoints must be positive episode counts.")

    if MC_EVALUATION_CHECKPOINTS[-1] > MC_TRAINING_EPISODES_PER_RUN:
        raise ValueError(
            "The last MC checkpoint cannot exceed the training budget."
        )

    if (
        MC_EVALUATION_CHECKPOINTS[-1]
        != MC_TRAINING_EPISODES_PER_RUN
    ):
        raise ValueError(
            "Include the final training episode in the checkpoint list."
        )

    if not (0.0 < POLICY_EVALUATION_RESIDUAL_TOLERANCE):
        raise ValueError("The policy-evaluation tolerance must be positive.")

    if not (0.0 <= POLICY_IMPROVEMENT_TIE_TOLERANCE):
        raise ValueError("The policy-improvement tie tolerance is invalid.")

    if not (0.0 <= VALUE_ITERATION_TIE_TOLERANCE):
        raise ValueError("The value-iteration tie tolerance is invalid.")

    if not (0.0 <= MC_GREEDY_TIE_TOLERANCE):
        raise ValueError("The MC greedy tie tolerance is invalid.")

    if not (0.0 < TABLE2_TEST_EPISODES_PER_POLICY):
        raise ValueError("Table 2 must use a positive number of test episodes.")

    if TABLE2_EPSILON_RUN_ID not in EPSILON_GREEDY_RUNS:
        raise ValueError(
            "TABLE2_EPSILON_RUN_ID must identify one epsilon-greedy run."
        )

    if not EXPLORING_STARTS_PAIRS:
        raise ValueError(
            "Exploring Starts must include at least one feasible pair."
        )

    # Confirm that the Exploring Starts list contains every feasible pair.
    expected_pairs = tuple(
        (state_index, action_index)
        for state_index, wealth in enumerate(model.G)
        for action_index in model.feasible_action_indices(wealth)
    )

    if EXPLORING_STARTS_PAIRS != expected_pairs:
        raise ValueError(
            "Exploring Starts pairs do not match the feasible state-action pairs."
        )

    # Check the initial policy at every wealth state.
    for wealth in model.G:
        feasible = model.feasible_action_indices(wealth)

        if POLICY_ITERATION_INITIAL_ACTION_INDEX not in feasible:
            raise ValueError(
                f"Policy-iteration initial action is infeasible at {wealth}."
            )

        if MC_INITIAL_GREEDY_ACTION_INDEX not in feasible:
            raise ValueError(
                f"MC initial greedy action is infeasible at {wealth}."
            )

    epsilons = [
        run["epsilon"]
        for run in EPSILON_GREEDY_RUNS.values()
    ]

    if len(epsilons) != 2:
        raise ValueError(
            "Configure exactly two epsilon-greedy runs for this assignment."
        )

    if any(not (0.0 < epsilon < 1.0) for epsilon in epsilons):
        raise ValueError("Each epsilon must be in (0, 1).")

    if epsilons[0] == epsilons[1]:
        raise ValueError("The two epsilon values must be distinct.")

    if PILOT_EPISODES_PER_POLICY < 1:
        raise ValueError("The pilot episode count must be positive.")

    if EPISODE_SAFETY_LIMIT < 1:
        raise ValueError("The episode safety limit must be positive.")

    # Ensure that all explicitly configured random seeds are distinct.
    all_seeds = [
        entry["seed"]
        for entry in PILOT_FIXED_ACTION_POLICIES.values()
    ]

    all_seeds.append(EXPLORING_STARTS_SEED)
    all_seeds.extend(
        run["seed"]
        for run in EPSILON_GREEDY_RUNS.values()
    )
    all_seeds.extend(TABLE2_TEST_SEEDS.values())

    if len(all_seeds) != len(set(all_seeds)):
        raise ValueError(
            "Use distinct seeds for pilot, training, and Table 2 testing."
        )


validate_experiment_config()


if __name__ == "__main__":
    print("Experiment configuration checks passed.")
    print(f"Value-iteration tolerance: {VALUE_ITERATION_TOLERANCE}")
    print(f"Policy-evaluation residual tolerance: "
          f"{POLICY_EVALUATION_RESIDUAL_TOLERANCE}")
    print(f"Policy-iteration initial action index: "
          f"{POLICY_ITERATION_INITIAL_ACTION_INDEX}")
    print(f"Exploring Starts feasible pairs: "
          f"{len(EXPLORING_STARTS_PAIRS)}")
    print(f"MC training episodes per run: "
          f"{MC_TRAINING_EPISODES_PER_RUN}")
    print(f"MC checkpoints: {MC_EVALUATION_CHECKPOINTS}")
    print("Epsilon-greedy runs:")

    for run_id, settings in EPSILON_GREEDY_RUNS.items():
        print(
            f"  {run_id}: epsilon={settings['epsilon']}, "
            f"seed={settings['seed']}"
        )

    print(f"Table 2 test episodes per policy: "
          f"{TABLE2_TEST_EPISODES_PER_POLICY}")