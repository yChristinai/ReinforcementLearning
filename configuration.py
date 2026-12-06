from bisect import bisect_right
from math import ceil, isclose


N_STOCKS = 10
STOCK_NAMES = tuple(f"Stock {i + 1}" for i in range(N_STOCKS))

# Probability that each stock has an up in a week
P_UP = (0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70)

# Assume weekly returns up by 10% or down by 5%
R_PLUS = (0.10,) * N_STOCKS
R_MINUS = (-0.05,) * N_STOCKS

INITIAL_PRICES = (100.0,) * N_STOCKS
N_WEEKLY_OUTCOMES = 2 ** N_STOCKS

# Wealth grid
L = 20
H = 34
X0 = 26
GRID_STEP = 2
G = tuple(range(L, H, GRID_STEP))

LOW_STATE = "Low"
HIGH_STATE = "High"

# 3. Finite portfolio menu
# Each available portfolio invests $20 in exactly one stock and the remaining wealth stays in cash with no interest.
DOLLARS_PER_PORTFOLIO = 20.0

# Investment action
D = tuple(tuple(DOLLARS_PER_PORTFOLIO if j == i else 0.0 for j in range(N_STOCKS))
          for i in range(N_STOCKS))

PORTFOLIO_NAMES = tuple(f"$20 in Stock {i + 1}" for i in range(N_STOCKS))
PORTFOLIO_COSTS = tuple(sum(action) for action in D)


# 4. Utility and discount factor
ALPHA = 0.03
GAMMA = 0.95

# Value-iteration stopping tolerance for first task.
VALUE_ITERATION_TOLERANCE = 1e-10



# Required risk-return trade-off pair
# Stock numbers below are one-based for readability.
RISK_RETURN_A_STOCK_NUMBER = 4
RISK_RETURN_B_STOCK_NUMBER = 2

RISK_RETURN_A = D[RISK_RETURN_A_STOCK_NUMBER - 1]
RISK_RETURN_B = D[RISK_RETURN_B_STOCK_NUMBER - 1]



# Suppose we repeatedly invest in Stock 10, whose up probability is 0.70.
HIGH_REACHABILITY_STOCK_NUMBER = 10
_HIGH_STOCK_INDEX = HIGH_REACHABILITY_STOCK_NUMBER - 1
_HIGH_REACHABILITY_ACTION = D[_HIGH_STOCK_INDEX]

# Investing $20 in Stock 10 gives a $2 wealth increase on an up week.
HIGH_REACHABILITY_UP_GAIN = sum(amount * r_plus for amount, r_plus in zip(_HIGH_REACHABILITY_ACTION, R_PLUS))

# Number of consecutive up weeks needed to reach or exceed H.
HIGH_REACHABILITY_STEPS = ceil((H - X0) / HIGH_REACHABILITY_UP_GAIN)

# The probability that Stock 10 is up for all required weeks.
HIGH_REACHABILITY_PATH_PROBABILITY = (P_UP[_HIGH_STOCK_INDEX] ** HIGH_REACHABILITY_STEPS)


# Helper functions shared by the task implementations
def portfolio_cost(action):
    """Return the total dollar amount invested by an action."""
    return sum(action)


def feasible_action_indices(wealth):
    """Return indices of all portfolios affordable at the given wealth."""
    return tuple(i for i, action in enumerate(D) if portfolio_cost(action) <= wealth)


def feasible_actions(wealth):
    """Return all portfolios affordable at the given wealth."""
    return tuple(D[i] for i in feasible_action_indices(wealth))


def project_wealth(y):
    """Project unprojected wealth y to Low, High, or the largest grid point <= y."""
    if y < L:
        return LOW_STATE
    if y >= H:
        return HIGH_STATE
    return G[bisect_right(G, y) - 1]


def expected_dollar_gain(action):
    """Calculate E[action · Z] under the given policies."""
    return sum(amount * (p_up * r_plus + (1.0 - p_up) * r_minus) for amount, p_up, r_plus, r_minus
        in zip(action, P_UP, R_PLUS, R_MINUS))


def variance_dollar_gain(action):
    """Calculate Var(action · Z)."""
    return sum(amount ** 2 * p_up * (1.0 - p_up) * (r_plus - r_minus) ** 2 for amount, p_up, r_plus, r_minus
        in zip(action, P_UP, R_PLUS, R_MINUS))



# 8. Configuration checks
def validate_configuration():
    """Check the main mathematical requirements."""
    if N_STOCKS < 10:
        raise ValueError("The assignment requires at least 10 stocks.")

    if not (len(P_UP) == len(R_PLUS) == len(R_MINUS) == len(INITIAL_PRICES) == N_STOCKS):
        raise ValueError("Stock parameter arrays must all have length N_STOCKS.")

    if any(not (0.0 < p < 1.0) for p in P_UP):
        raise ValueError("Every up probability must be in (0, 1).")

    if len(set(P_UP)) != N_STOCKS:
        raise ValueError("The stock up probabilities must be pairwise distinct.")

    if any(r <= 0.0 for r in R_PLUS):
        raise ValueError("Every up return must be positive.")

    if any(not (-1.0 < r < 0.0) for r in R_MINUS):
        raise ValueError("Every down return must be in (-1, 0).")

    if any(price <= 0.0 for price in INITIAL_PRICES):
        raise ValueError("Initial stock prices must be positive.")

    if not (0 < L < X0 < H):
        raise ValueError("The wealth thresholds must satisfy 0 < L < x0 < H.")

    if not G or G[0] != L or X0 not in G:
        raise ValueError("The grid must start at L and contain x0.")

    if tuple(sorted(G)) != G or len(set(G)) != len(G):
        raise ValueError("The wealth grid must be strictly increasing.")

    if any(not (L <= g < H) for g in G):
        raise ValueError("Every grid point must belong to [L, H).")

    if not (0.0 < ALPHA) or not (0.0 < GAMMA < 1.0):
        raise ValueError("Require alpha > 0 and gamma in (0, 1).")

    if not D:
        raise ValueError("The portfolio menu cannot be empty.")

    for action in D:
        if len(action) != N_STOCKS:
            raise ValueError("Every portfolio must have one entry per stock.")
        if any(amount < 0.0 for amount in action):
            raise ValueError("Portfolio investment amounts must be nonnegative.")
        if not any(amount > 0.0 for amount in action):
            raise ValueError("The zero-investment portfolio is not allowed.")

    if min(PORTFOLIO_COSTS) > L:
        raise ValueError("At least one portfolio must cost no more than L.")

    if any(not feasible_action_indices(x) for x in G):
        raise ValueError("Every grid state must have at least one feasible action.")

    if (portfolio_cost(RISK_RETURN_A) > X0 or portfolio_cost(RISK_RETURN_B) > X0):
        raise ValueError("Both risk-return portfolios must be feasible at x0.")

    if not (expected_dollar_gain(RISK_RETURN_A) > expected_dollar_gain(RISK_RETURN_B)):
        raise ValueError("Portfolio A must have higher expected gain than B.")

    if not (variance_dollar_gain(RISK_RETURN_A) > variance_dollar_gain(RISK_RETURN_B)):
        raise ValueError("Portfolio A must have higher variance than B.")

    # This witness uses repeated up weeks in Stock 10. Its $2 up-gain equals
    # one grid step, so intermediate wealth values remain exactly on the grid.
    if HIGH_REACHABILITY_UP_GAIN <= 0.0:
        raise ValueError("The High-reachability witness must have positive gain.")

    if not isclose(HIGH_REACHABILITY_UP_GAIN, GRID_STEP):
        raise ValueError("The current High-reachability witness assumes the up-gain equals one grid step.")

    for step in range(1, HIGH_REACHABILITY_STEPS):
        intermediate_wealth = (X0 + step * HIGH_REACHABILITY_UP_GAIN)
        if project_wealth(intermediate_wealth) != intermediate_wealth:
            raise ValueError("The proposed High-reachability path does not stay on the grid.")

    final_witness_wealth = (X0 + HIGH_REACHABILITY_STEPS * HIGH_REACHABILITY_UP_GAIN)
    if project_wealth(final_witness_wealth) != HIGH_STATE:
        raise ValueError("The proposed path does not reach High.")

    if HIGH_REACHABILITY_PATH_PROBABILITY <= 0.0:
        raise ValueError("High must be reachable with positive probability.")

validate_configuration()


if __name__ == "__main__":
    print("Configuration checks passed.")
    print(f"Stocks: {N_STOCKS}")
    print(f"Up probabilities: {P_UP}")
    print(f"Weekly outcomes: {N_WEEKLY_OUTCOMES}")
    print(f"Wealth grid: {G}")
    print(f"L={L}, x0={X0}, H={H}")
    print(f"Number of portfolios: {len(D)}")
    print(f"Portfolio cost: {DOLLARS_PER_PORTFOLIO:.2f}")
    print(f"alpha={ALPHA}, gamma={GAMMA}")

    print("\nRisk-return pair:")
    print(
        f"  A: {PORTFOLIO_NAMES[RISK_RETURN_A_STOCK_NUMBER - 1]}, "
        f"E[A·Z]={expected_dollar_gain(RISK_RETURN_A):.4f}, "
        f"Var(A·Z)={variance_dollar_gain(RISK_RETURN_A):.4f}")
    print(
        f"  B: {PORTFOLIO_NAMES[RISK_RETURN_B_STOCK_NUMBER - 1]}, "
        f"E[B·Z]={expected_dollar_gain(RISK_RETURN_B):.4f}, "
        f"Var(B·Z)={variance_dollar_gain(RISK_RETURN_B):.4f}")

    print("\nHigh-reachability witness:")
    print(
        f"  Invest in Stock {HIGH_REACHABILITY_STOCK_NUMBER}; "
        f"need {HIGH_REACHABILITY_STEPS} consecutive up weeks.")
    print(
        f"  Path probability: "
        f"{HIGH_REACHABILITY_PATH_PROBABILITY:.8f}")



