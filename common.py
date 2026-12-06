from functools import lru_cache
from itertools import product
from typing import Callable, NamedTuple, Optional
import numpy as np
import configuration as cfg

# Basic arrays and dimensions
N_STATES = len(cfg.G)
N_ACTIONS = len(cfg.D)

P_UP_ARRAY = np.asarray(cfg.P_UP, dtype=float)
R_PLUS_ARRAY = np.asarray(cfg.R_PLUS, dtype=float)
R_MINUS_ARRAY = np.asarray(cfg.R_MINUS, dtype=float)
GRID_VALUES = np.asarray(cfg.G, dtype=float)

_GRID_INDEX = {float(wealth): index for index, wealth in enumerate(cfg.G)}



# Exact enumeration of all possible weekly market outcomes
def enumerate_weekly_outcomes():
    """Return every weekly stock-return vector and its probability."""
    n_outcomes = 2 ** cfg.N_STOCKS
    returns = np.empty((n_outcomes, cfg.N_STOCKS),dtype=float)
    probabilities = np.empty(n_outcomes, dtype=float)

    for row, up_flags in enumerate(product((False, True), repeat=cfg.N_STOCKS)):
        probability = 1.0
        for stock_index, is_up in enumerate(up_flags):
            if is_up:
                returns[row, stock_index] = R_PLUS_ARRAY[stock_index]
                probability *= P_UP_ARRAY[stock_index]
            else:
                returns[row, stock_index] = R_MINUS_ARRAY[stock_index]
                probability *= 1.0 - P_UP_ARRAY[stock_index]
        probabilities[row] = probability

    if not np.isclose(probabilities.sum(), 1.0, rtol=1e-12, atol=1e-12,):
        raise ValueError("Weekly outcome probabilities do not sum to 1.")

    # Prevent accidental modification of the global market model.
    returns.setflags(write=False)
    probabilities.setflags(write=False)
    return returns, probabilities

WEEKLY_RETURN_OUTCOMES, WEEKLY_OUTCOME_PROBABILITIES = (enumerate_weekly_outcomes())



# State, action, utility, and projection helpers
def wealth_to_state_index(wealth):
    """Return the index of a wealth grid point in cfg.G."""
    value = float(wealth)
    if value in _GRID_INDEX:
        return _GRID_INDEX[value]
    for index, grid_wealth in enumerate(cfg.G):
        if np.isclose(value, float(grid_wealth), rtol=0.0, atol=1e-10,):
            return index

    raise ValueError(f"Wealth {wealth!r} is not a point in the configured grid.")


def feasible_action_indices(wealth):
    """Return the indices of all portfolios affordable at wealth."""
    return cfg.feasible_action_indices(wealth)


def feasible_actions(wealth):
    """Return all portfolios affordable at wealth."""
    return cfg.feasible_actions(wealth)


def utility(unprojected_wealth):
    """Calculate U_alpha(y) = 1 - exp(-alpha*y)."""
    y = float(unprojected_wealth)
    return float(-np.expm1(-cfg.ALPHA * y))


def project_wealth(unprojected_wealth):
    """Project unprojected wealth to Low, High, or a grid point."""
    return cfg.project_wealth(unprojected_wealth)


def _state_code(projected_state):
    """Encode a projected state for exact transition calculations."""
    if projected_state == cfg.LOW_STATE:
        return -1

    if projected_state == cfg.HIGH_STATE:
        return N_STATES

    return wealth_to_state_index(projected_state)


def _coerce_action_index(action_index):
    """Validate and convert a portfolio index to a Python int."""
    try:
        action_float = float(action_index)
    except (TypeError, ValueError):
        raise ValueError(f"Invalid action index: {action_index!r}") from None

    if not np.isfinite(action_float):
        raise ValueError(f"Invalid action index: {action_index!r}")

    action_int = int(round(action_float))

    if not np.isclose(action_float, action_int, rtol=0.0, atol=1e-12,):
        raise ValueError(f"Action index must be an integer, got {action_index!r}.")

    if not (0 <= action_int < N_ACTIONS):
        raise ValueError(f"Action index {action_int} is outside the portfolio menu.")

    return action_int


def _validate_state_action(state_index, action_index):
    """Check that a state/action pair is valid and the action is feasible."""
    if not (0 <= state_index < N_STATES):
        raise ValueError(f"Invalid grid-state index: {state_index}")

    if not (0 <= action_index < N_ACTIONS):
        raise ValueError(f"Invalid portfolio index: {action_index}")

    wealth = cfg.G[state_index]
    if action_index not in cfg.feasible_action_indices(wealth):
        raise ValueError(f"Portfolio {action_index} is not feasible at wealth {wealth}.")



# Exact outcomes for one state-action pair
@lru_cache(maxsize=None)
def _cached_outcome_data(state_index, action_index):
    """Cached outcome-level data for one grid state and one portfolio."""
    state_index = int(state_index)
    action_index = int(action_index)

    _validate_state_action(state_index, action_index)

    wealth = float(cfg.G[state_index])
    action = np.asarray(cfg.D[action_index], dtype=float)

    # Y = x + a · Z. This includes the unchanged cash portion because
    unprojected_wealth = (wealth + WEEKLY_RETURN_OUTCOMES @ action)

    rewards = -np.expm1(-cfg.ALPHA * unprojected_wealth)

    # Project each outcome to Low, High, or a grid-state index.
    next_state_codes = np.empty(len(unprojected_wealth), dtype=np.int64)

    low_mask = unprojected_wealth < cfg.L
    high_mask = unprojected_wealth >= cfg.H
    grid_mask = ~(low_mask | high_mask)

    next_state_codes[low_mask] = -1
    next_state_codes[high_mask] = N_STATES

    next_state_codes[grid_mask] = (np.searchsorted(GRID_VALUES, unprojected_wealth[grid_mask], side="right") - 1)

    if np.any((next_state_codes[grid_mask] < 0) | (next_state_codes[grid_mask] >= N_STATES)):
        raise RuntimeError("A projected non-terminal wealth did not map to the grid.")

    unprojected_wealth.setflags(write=False)
    rewards.setflags(write=False)
    next_state_codes.setflags(write=False)

    return unprojected_wealth, rewards, next_state_codes


def exact_action_value(wealth,action_index,value_vector,gamma=None):
    """Calculate E[ U_alpha(Y) + gamma * v(Phi_G(Y)) ]"""
    state_index = wealth_to_state_index(wealth)
    action_index = _coerce_action_index(action_index)

    _validate_state_action(state_index, action_index)

    values = np.asarray(value_vector, dtype=float)

    if values.shape != (N_STATES,):
        raise ValueError(
            f"value_vector must have shape ({N_STATES},), "
            f"got {values.shape}."
        )

    if not np.all(np.isfinite(values)):
        raise ValueError("value_vector contains a non-finite value.")

    if gamma is None:
        gamma = cfg.GAMMA

    gamma = float(gamma)

    _, rewards, next_state_codes = _cached_outcome_data(
        state_index,
        action_index,
    )

    continuation_values = np.zeros_like(rewards)

    # Codes 0 .. N_STATES-1 refer to continuing grid states.
    continuing_mask = (
        (next_state_codes >= 0)
        & (next_state_codes < N_STATES)
    )

    continuation_values[continuing_mask] = values[
        next_state_codes[continuing_mask]
    ]

    return float(
        np.dot(
            WEEKLY_OUTCOME_PROBABILITIES,
            rewards + gamma * continuation_values,
        )
    )


@lru_cache(maxsize=None)
def _cached_action_model(state_index, action_index):
    """
    Cached expected immediate reward and grid-transition probabilities.

    Terminal-state transition probabilities are not included in the
    returned transition vector. The immediate reward still includes
    outcomes that exit to Low or High.
    """
    state_index = int(state_index)
    action_index = int(action_index)

    _, rewards, next_state_codes = _cached_outcome_data(
        state_index,
        action_index,
    )

    expected_reward = float(
        np.dot(WEEKLY_OUTCOME_PROBABILITIES, rewards)
    )

    continuing_mask = (
        (next_state_codes >= 0)
        & (next_state_codes < N_STATES)
    )

    transition_probabilities = np.bincount(
        next_state_codes[continuing_mask],
        weights=WEEKLY_OUTCOME_PROBABILITIES[continuing_mask],
        minlength=N_STATES,
    ).astype(float)

    transition_probabilities.setflags(write=False)

    return expected_reward, transition_probabilities


def exact_action_model(wealth, action_index):
    """
    Return (expected immediate reward, grid transition probabilities).

    The returned transition vector has one entry for each state in cfg.G.
    Its entries may sum to less than one because some outcomes terminate
    at Low or High.
    """
    state_index = wealth_to_state_index(wealth)
    action_index = _coerce_action_index(action_index)

    _validate_state_action(state_index, action_index)

    return _cached_action_model(state_index, action_index)


# ---------------------------------------------------------------------
# Policy conversion and exact policy evaluation
# ---------------------------------------------------------------------

def policy_to_probabilities(policy):
    """
    Convert a policy to an array with shape (N_STATES, N_ACTIONS).

    Accepted input formats:
    1. A deterministic policy: one action index per grid state.
    2. A stochastic policy: one action-probability row per grid state.

    Infeasible actions must have probability zero.
    """
    raw_policy = np.asarray(policy)

    # Deterministic policy: one action index for each state.
    if raw_policy.ndim == 1:
        if raw_policy.shape != (N_STATES,):
            raise ValueError(
                f"Deterministic policy must have shape ({N_STATES},)."
            )

        probabilities = np.zeros(
            (N_STATES, N_ACTIONS),
            dtype=float,
        )

        for state_index, raw_action in enumerate(raw_policy):
            action_index = _coerce_action_index(raw_action)
            _validate_state_action(state_index, action_index)
            probabilities[state_index, action_index] = 1.0

        return probabilities

    # Stochastic policy: one probability per state-action pair.
    if raw_policy.ndim == 2:
        if raw_policy.shape != (N_STATES, N_ACTIONS):
            raise ValueError(
                "Stochastic policy must have shape "
                f"({N_STATES}, {N_ACTIONS})."
            )

        probabilities = np.asarray(raw_policy, dtype=float).copy()

        if not np.all(np.isfinite(probabilities)):
            raise ValueError("Policy contains a non-finite probability.")

        tolerance = 1e-12

        if np.any(probabilities < -tolerance):
            raise ValueError("Policy contains a negative probability.")

        # Ignore tiny negative floating-point errors.
        probabilities[probabilities < 0.0] = 0.0

        for state_index, wealth in enumerate(cfg.G):
            feasible = set(cfg.feasible_action_indices(wealth))

            infeasible = [
                action_index
                for action_index in range(N_ACTIONS)
                if action_index not in feasible
            ]

            if infeasible and np.any(
                probabilities[state_index, infeasible] > tolerance
            ):
                raise ValueError(
                    f"Policy assigns probability to an infeasible action "
                    f"at wealth {wealth}."
                )

            # Remove tiny numerical probabilities on infeasible actions.
            if infeasible:
                probabilities[state_index, infeasible] = 0.0

            row_sum = probabilities[state_index].sum()

            if not np.isclose(
                row_sum,
                1.0,
                rtol=1e-10,
                atol=1e-12,
            ):
                raise ValueError(
                    f"Policy probabilities at wealth {wealth} "
                    f"sum to {row_sum}, not 1."
                )

            probabilities[state_index] /= row_sum

        return probabilities

    raise ValueError(
        "Policy must be a 1D deterministic policy or a 2D probability matrix."
    )


def exact_policy_model(policy):
    """
    Return the reward vector r_pi and grid transition matrix P_pi.

    The model satisfies:
        v_pi = r_pi + gamma * P_pi @ v_pi

    The transition matrix contains only transitions to non-terminal grid
    states. Rewards from terminal exit trades are included in r_pi.
    """
    policy_probabilities = policy_to_probabilities(policy)

    reward_vector = np.zeros(N_STATES, dtype=float)
    transition_matrix = np.zeros(
        (N_STATES, N_STATES),
        dtype=float,
    )

    for state_index, wealth in enumerate(cfg.G):
        for action_index in np.flatnonzero(
            policy_probabilities[state_index] > 0.0
        ):
            action_probability = policy_probabilities[
                state_index,
                action_index,
            ]

            expected_reward, transition_probabilities = (
                exact_action_model(wealth, int(action_index))
            )

            reward_vector[state_index] += (
                action_probability * expected_reward
            )

            transition_matrix[state_index] += (
                action_probability * transition_probabilities
            )

    return reward_vector, transition_matrix


def evaluate_policy_exact(policy, gamma=None):
    """
    Evaluate a deterministic or stochastic policy under the known market law.

    The value is obtained by solving:
        (I - gamma * P_pi) v_pi = r_pi
    """
    if gamma is None:
        gamma = cfg.GAMMA

    gamma = float(gamma)

    if not (0.0 < gamma < 1.0):
        raise ValueError("gamma must be in (0, 1).")

    reward_vector, transition_matrix = exact_policy_model(policy)

    system_matrix = (
        np.eye(N_STATES, dtype=float)
        - gamma * transition_matrix
    )

    return np.linalg.solve(system_matrix, reward_vector)


# ---------------------------------------------------------------------
# Greedy and epsilon-greedy action selection
# ---------------------------------------------------------------------

def greedy_action_index(
    wealth,
    action_values,
    tie_tolerance=0.0,
    keep_action=None,
):
    """
    Select a greedy feasible action using a fixed tie rule.

    By default, exact ties are broken in favour of the lowest portfolio
    index (the earliest portfolio in cfg.D).

    If keep_action is provided and is within tie_tolerance of the maximum,
    it is retained. This is useful for policy iteration, where the
    assignment says to keep the current portfolio in a tie.
    """
    state_index = wealth_to_state_index(wealth)
    action_values = np.asarray(action_values, dtype=float)

    if action_values.shape != (N_ACTIONS,):
        raise ValueError(
            f"action_values must have shape ({N_ACTIONS},)."
        )

    if not np.isfinite(tie_tolerance) or tie_tolerance < 0.0:
        raise ValueError("tie_tolerance must be finite and nonnegative.")

    feasible = cfg.feasible_action_indices(cfg.G[state_index])

    if not np.all(np.isfinite(action_values[list(feasible)])):
        raise ValueError(
            "A feasible action has a non-finite action value."
        )

    best_value = max(
        action_values[action_index]
        for action_index in feasible
    )

    # Policy iteration: retain the current action if it is tied for best.
    if keep_action is not None:
        keep_action = _coerce_action_index(keep_action)

        if keep_action in feasible:
            if (
                best_value - action_values[keep_action]
                <= tie_tolerance
            ):
                return keep_action

    # Fixed tie rule: choose the lowest menu index among maximizers.
    for action_index in feasible:
        if best_value - action_values[action_index] <= tie_tolerance:
            return action_index

    # This line should not be reachable.
    raise RuntimeError("Failed to select a greedy action.")


def epsilon_greedy_policy_matrix(greedy_actions, epsilon):
    """
    Build the exact state-action probability matrix for an epsilon-greedy policy.

    The policy is:
        pi(a|x) = (1-epsilon) * 1[a=greedy(x)]
                  + epsilon / |A(x)|

    Therefore the greedy action also receives its share of the exploration
    probability epsilon / |A(x)|.
    """
    epsilon = float(epsilon)

    if not (0.0 < epsilon < 1.0):
        raise ValueError("epsilon must be in (0, 1).")

    greedy_actions = np.asarray(greedy_actions)

    if greedy_actions.shape != (N_STATES,):
        raise ValueError(
            f"greedy_actions must have shape ({N_STATES},)."
        )

    probabilities = np.zeros(
        (N_STATES, N_ACTIONS),
        dtype=float,
    )

    for state_index, wealth in enumerate(cfg.G):
        greedy_action = _coerce_action_index(
            greedy_actions[state_index]
        )
        feasible = cfg.feasible_action_indices(wealth)

        if greedy_action not in feasible:
            raise ValueError(
                f"Greedy action {greedy_action} is infeasible "
                f"at wealth {wealth}."
            )

        probabilities[state_index, list(feasible)] = (
            epsilon / len(feasible)
        )
        probabilities[state_index, greedy_action] += 1.0 - epsilon

    return probabilities


def sample_epsilon_greedy_action(
    wealth,
    greedy_actions,
    epsilon,
    rng,
):
    """
    Sample one action from an epsilon-greedy policy at the given wealth.

    `greedy_actions` is an array indexed by the grid-state index.
    """
    epsilon = float(epsilon)

    if not (0.0 < epsilon < 1.0):
        raise ValueError("epsilon must be in (0, 1).")

    state_index = wealth_to_state_index(wealth)
    greedy_actions = np.asarray(greedy_actions)

    if greedy_actions.shape != (N_STATES,):
        raise ValueError(
            f"greedy_actions must have shape ({N_STATES},)."
        )

    greedy_action = _coerce_action_index(
        greedy_actions[state_index]
    )
    feasible = cfg.feasible_action_indices(wealth)

    if greedy_action not in feasible:
        raise ValueError(
            f"Greedy action {greedy_action} is infeasible "
            f"at wealth {wealth}."
        )

    action_probabilities = np.full(
        len(feasible),
        epsilon / len(feasible),
        dtype=float,
    )

    greedy_position = feasible.index(greedy_action)
    action_probabilities[greedy_position] += 1.0 - epsilon

    return int(
        rng.choice(
            np.asarray(feasible, dtype=int),
            p=action_probabilities,
        )
    )


# ---------------------------------------------------------------------
# Random market sampling and episode simulation
# ---------------------------------------------------------------------

def sample_weekly_returns(rng):
    """
    Sample one independent weekly return vector using the configured market.
    """
    up_flags = rng.random(cfg.N_STOCKS) < P_UP_ARRAY

    return np.where(
        up_flags,
        R_PLUS_ARRAY,
        R_MINUS_ARRAY,
    )


def sample_transition(wealth, action_index, rng):
    """
    Sample one trade outcome.

    Returns
    -------
    unprojected_wealth : float
        Y, used to calculate the reward.
    reward : float
        U_alpha(Y).
    next_state : float or str
        Projected grid wealth, Low, or High.
    weekly_returns : numpy.ndarray
        The sampled stock-return vector.
    """
    state_index = wealth_to_state_index(wealth)
    action_index = _coerce_action_index(action_index)

    _validate_state_action(state_index, action_index)

    weekly_returns = sample_weekly_returns(rng)
    action = np.asarray(cfg.D[action_index], dtype=float)

    unprojected_wealth = float(
        float(wealth) + np.dot(action, weekly_returns)
    )

    # Reward uses Y before applying the grid projection.
    reward = utility(unprojected_wealth)

    # Projection determines the next budget/state.
    next_state = cfg.project_wealth(unprojected_wealth)

    return (
        unprojected_wealth,
        reward,
        next_state,
        weekly_returns,
    )


class EpisodeStep(NamedTuple):
    """One transition in a simulated episode."""

    state_index: int
    state_wealth: float
    action_index: int
    unprojected_wealth: float
    reward: float
    next_state: object


def simulate_episode(
    start_wealth,
    action_selector: Callable[[float], int],
    rng,
    first_action_index: Optional[int] = None,
    max_steps: Optional[int] = None,
):
    """
    Simulate one complete episode until Low or High.

    Parameters
    ----------
    start_wealth : float
        Starting wealth; must be in cfg.G.
    action_selector : callable
        Called as action_selector(current_wealth) after the first action.
        It must return a portfolio index.
    rng : numpy.random.Generator
        Random number generator used to sample market returns.
    first_action_index : int, optional
        If supplied, this action is taken at the first step. This is useful
        for Exploring Starts.
    max_steps : int, optional
        Optional safety limit. Reaching this limit while still continuing
        raises an error; it does not truncate the episode or treat it as an
        exit.

    Returns
    -------
    list[EpisodeStep]
        The complete trajectory, including the final trade before exit.
    """
    wealth = float(start_wealth)
    wealth_to_state_index(wealth)

    if max_steps is not None and max_steps < 1:
        raise ValueError("max_steps must be a positive integer.")

    trajectory = []

    while True:
        state_index = wealth_to_state_index(wealth)

        if not trajectory and first_action_index is not None:
            action_index = _coerce_action_index(first_action_index)
        else:
            action_index = _coerce_action_index(
                action_selector(wealth)
            )

        _validate_state_action(state_index, action_index)

        (
            unprojected_wealth,
            reward,
            next_state,
            _weekly_returns,
        ) = sample_transition(
            wealth,
            action_index,
            rng,
        )

        trajectory.append(
            EpisodeStep(
                state_index=state_index,
                state_wealth=wealth,
                action_index=action_index,
                unprojected_wealth=unprojected_wealth,
                reward=reward,
                next_state=next_state,
            )
        )

        # The final trade's reward has already been included in the trajectory.
        if next_state in (cfg.LOW_STATE, cfg.HIGH_STATE):
            return trajectory

        wealth = float(next_state)

        # This raises rather than silently cutting off an episode.
        if max_steps is not None and len(trajectory) >= max_steps:
            raise RuntimeError(
                "Episode reached max_steps without exiting. "
                "Increase the safety limit or inspect the model/policy."
            )


def all_feasible_state_action_pairs():
    """
    Return all feasible pairs as (state_index, action_index).

    This is useful for constructing the Exploring Starts distribution.
    Sampling uniformly from this returned tuple gives every feasible pair
    positive probability.
    """
    pairs = []

    for state_index, wealth in enumerate(cfg.G):
        for action_index in cfg.feasible_action_indices(wealth):
            pairs.append((state_index, action_index))

    return tuple(pairs)


def first_visit_returns(trajectory, gamma=None):
    """
    Calculate first-visit discounted returns for state-action pairs.

    For each (state, action), only its first occurrence in the episode is
    returned. Each return is discounted from that first occurrence to the
    end of the episode.

    Returns
    -------
    list of (state_index, action_index, discounted_return)
    """
    if gamma is None:
        gamma = cfg.GAMMA

    gamma = float(gamma)

    if not (0.0 < gamma < 1.0):
        raise ValueError("gamma must be in (0, 1).")

    if not trajectory:
        return []

    returns_from_each_time = [0.0] * len(trajectory)
    running_return = 0.0

    for time_index in range(len(trajectory) - 1, -1, -1):
        running_return = (
            trajectory[time_index].reward
            + gamma * running_return
        )
        returns_from_each_time[time_index] = running_return

    seen_pairs = set()
    first_visit_data = []

    for time_index, step in enumerate(trajectory):
        pair = (step.state_index, step.action_index)

        if pair not in seen_pairs:
            seen_pairs.add(pair)
            first_visit_data.append(
                (
                    step.state_index,
                    step.action_index,
                    returns_from_each_time[time_index],
                )
            )

    return first_visit_data


if __name__ == "__main__":
    print("Common model module loaded successfully.")
    print(f"Number of stocks: {cfg.N_STOCKS}")
    print(f"Number of weekly outcomes: {len(WEEKLY_OUTCOME_PROBABILITIES)}")
    print(
        "Weekly outcome probability sum: "
        f"{WEEKLY_OUTCOME_PROBABILITIES.sum():.12f}"
    )
    print(f"Number of wealth states: {N_STATES}")
    print(f"Number of portfolios: {N_ACTIONS}")
    print(
        "Feasible actions at x0: "
        f"{cfg.feasible_action_indices(cfg.X0)}"
    )