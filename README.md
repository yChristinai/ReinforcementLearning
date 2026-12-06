# ReinforcementLearning
Reinforcement learning assignment on Dec 6th, 2026


This repository includes the three methods required for this assignment:
1. Task 1: Value iteration.
2. Task 2: Policy iteration.
3. Task 3: First-visit Monte Carlo control, using Exploring Starts and two on-policy epsilon-greedy policies.
   
The same market, wealth grid, portfolio menu, utility parameter, and discount factor are used across all three tasks. Tasks 1 and 2 use the known market distribution. Task 3 trains with sampled returns and evaluates frozen policies using the known market distribution.


# Contents
| File | Purpose |
|---|---|
| `README.md` | Project description, dependencies, setup, commands, and reproducibility settings. |
| `configuration.py` | Shared market, wealth-grid, portfolio-menu, utility, and discount settings. |
| `common.py` | Shared market enumeration, wealth projection, rewards, policy evaluation, and episode simulation. |
| `Function_Configurations.py` | Numerical tolerances, policies, seeds, checkpoints, and episode budgets. |
| `Value_Iteration.py` | Task 1 implementation; generates Figure 1. |
| `Policy_Iteration.py` | Task 2 implementation; generates Figure 2 and Table 1 data. |
| `Monte_Carlo_Method.py` | Task 3 implementation; generates Figure 3 and Table 2 data. |
| `pilot_episode.py` | Pilot experiment for checking episode lengths. |
| `results/` | Generated figures, tables, and JSON/CSV summaries. |

# Binomial Market

The market has 10 stocks. Weekly returns are independent across stocks and weeks. For stock \(i\), the return is \(+10\%\) with probability \(p_i\) and \(-5\%\) with probability \(1-p_i\).

The corresponding up-probabilities are
\[
(0.25, 0.30, 0.35, 0.40, 0.45,
 0.50, 0.55, 0.60, 0.65, 0.70).
\]
All initial stock prices are \$100. The portfolio menu specifies dollar amounts invested, so initial prices do not enter the dollar-wealth transition calculation.
There are \(2^{10}=1{,}024\) possible weekly joint market outcomes.


# Wealth Grid
The configured wealth parameters are:
- Lower exit threshold: \(L=20\)
- Initial wealth: \(x_0=26\)
- Upper exit threshold: \(H=34\)
- Wealth grid:
  \[
  G=\{20,22,24,26,28,30,32\}
  \]
There are 7 non-terminal grid states. The state space also contains the absorbing terminal states `Low` and `High`.

# Portfolio settings
The menu contains 10 portfolios. Each portfolio invests \$20 in exactly one stock. Remaining cash earns zero interest.
Every portfolio costs \$20 and is feasible at every wealth-grid state, including \(L=20\). Therefore there are 70 feasible state-action pairs.

# Reward
For current wealth \(x\), action \(a\), and weekly return vector \(Z\),
\[
Y=x+a\cdot Z.
\]
The reward uses the unprojected wealth:
\[
U_\alpha(Y)=1-\exp(-\alpha Y),\qquad \alpha=0.03.
\]
The next state uses the projected wealth: values below \(L\) go to `Low`; values at least \(H\) go to `High`; otherwise, wealth is rounded down to the largest grid point not exceeding \(Y\). If trading continues, the projected grid point is the entire next-period budget; no residual is carried forward. The reward from the final trade before exit is included.
Suppose the weekly discount factor is \(\gamma=0.95\).

# Risk-return trade-off
The portfolio menu includes the following pair, both feasible at \(x_0\):
- Portfolio A: \$20 in Stock 4, with \(p_4=0.40\)
- Portfolio B: \$20 in Stock 2, with \(p_2=0.30\)

| Portfolio | Expected weekly dollar gain | Variance of weekly dollar gain |
|---|---:|---:|
| A: \$20 in Stock 4 | \$0.20 | 2.16 |
| B: \$20 in Stock 2 | -\$0.10 | 1.89 |

Portfolio A has both higher expected gain and higher variance than Portfolio B.
`High` is reachable from \(x_0\): investing \$20 in Stock 10 and observing four consecutive up weeks increases wealth by \$2 per week, from \$26 to \$34. This event has probability \(0.70^4=0.2401>0\).

# Dependencies
- Python 3.10 or newer
- NumPy 1.24 or newer
- Matplotlib 3.7 or newer
The code otherwise uses the Python standard library. If the submitted scripts import additional third-party packages, add them to this list and to the installation command below.

# Setup
Clone the repository and change to its root directory:
```bash
git clone <YOUR_REPOSITORY_URL>
cd <YOUR_REPOSITORY_DIRECTORY>
```

Replace the URL and directory name above with the actual repository
details.

Create and activate a virtual environment.

Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install the dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install "numpy>=1.24" "matplotlib>=3.7"
```

Check the configuration and shared functions:

```bash
python configuration.py
python Function_configurations.py
python common.py
```

# Task 1: Value iteration
Task 1 computes the optimal state values by value iteration. It starts with \(v_0(x)=0\), uses exact enumeration of all 1,024 weekly outcomes, and updates all wealth states synchronously. The terminal states have zero continuation value. Iteration stops when \[\max_{x\in G}|v_{k+1}(x)-v_k(x)|\leq 10^{-10}.\]
Run:
```bash
python task1_value_iteration.py --output-dir results
```

Outputs:

- `results/figure1_value_iteration.png` — Figure 1.
- `results/task1_value_iteration_history.csv` — sweep history.
- `results/task1_value_iteration_summary.json` — final value and greedy
  action at \(x_0\).

# Task 2: Policy iteration
Task 2 starts with portfolio index 0, which invests \$20 in Stock 1, at every wealth state. It alternates exact policy evaluation and greedy policy improvement. Policy evaluation solves
\[
(I-\gamma P_\pi)v_\pi=r_\pi
\]

using the known market distribution. When the current action is tied for the best action, policy improvement keeps the current action. The method stops when the policy no longer changes.

Run after Task 1:

```bash
python task2_policy_iteration.py --output-dir results
```

Outputs:
- `results/figure2_policy_iteration.png` — Figure 2.
- `results/table1_policy_choices.csv` — data for Table 1.
- `results/task2_policy_iteration_history.csv` — policy-round history.
- `results/task2_policy_iteration_state_values.csv` — state values at
  recorded policy rounds.
- `results/task2_policy_iteration_summary.json` — final policy, value,
  and comparison with Task 1 if its summary is present.
For the latest run, Task 2 reported \(v^*(x_0)=9.4074613130\). Check that Task 1 agrees with this value to the stated numerical accuracy.

# Task 3: First-visit Monte Carlo control
Task 3 trains three independent runs:
1. Exploring Starts, evaluated using its greedy policy.
2. On-policy epsilon-greedy with \(\epsilon=0.05\), evaluated with
   exploration retained.
3. On-policy epsilon-greedy with \(\epsilon=0.20\), evaluated with
   exploration retained.

Each run starts with all action values equal to zero and uses a fixed greedy tie rule. After each episode, each state-action pair is updated using the discounted return from its first visit in that episode. Visited states are improved greedily; unvisited states keep their previous policy.
Exploring Starts samples uniformly from all 70 feasible state-action pairs, so every feasible pair has positive starting probability. The two epsilon-greedy runs start from \(x_0\).
Each run trains for 20,000 episodes. Frozen policies are evaluated at episodes

```text
1, 100, 500, 1,000, 2,500, 5,000, 10,000, 20,000
```

Figure 3 evaluation uses the known market distribution. Table 2 uses 10,000 fresh test episodes per policy: the final Exploring Startsgreedy policy and the final \(\epsilon=0.05\) policy. Exploration is retained when testing the epsilon-greedy policy.
Training seeds used for the latest reported run:
| Run | Seed |
|---|---:|
| Exploring Starts | 8367260 |
| \(\epsilon=0.05\) | 2608367 |
| \(\epsilon=0.20\) | 6083672 |

The exact pilot and Table 2 test seeds are stored in
`experiment_config.py`. Keep these values unchanged when reproducing the
corresponding results.

Run Task 3 after Task 2 because Task 3 uses the Task 2 value as its
benchmark:

```bash
python task3_first_visit_mc.py
```

If the script supports an output-directory option, the equivalent
command may be:

```bash
python task3_first_visit_mc.py --output-dir results
```

Use the command accepted by the submitted script. Run
`python task3_first_visit_mc.py --help` if necessary.

Outputs:

- `results/figure3_mc_gap.png` — Figure 3.
- `results/table2_test_results.csv` — Table 2 data.
- `results/task3_mc_summary.json` — detailed training, evaluation, and
  test results.

## Episode-length pilot

The pilot checks episode lengths under fixed-action policies. It is a
diagnostic experiment, not MC training. Run it with the final market and
wealth-grid configuration:

```bash
python pilot_episode_lengths.py --episodes 1000 --output-dir results
```

Outputs:

- `results/pilot_episode_lengths.csv`
- `results/pilot_episode_length_summary.json`

The episode safety limit is an error guard, not an artificial episode
horizon. If an episode reaches that limit without exiting, the program
raises an error rather than treating the episode as terminated.

# Reproducing all results
Run these commands from the repository root and in this order:

```bash
python assignment1_config.py
python experiment_config.py
python common.py

python pilot_episode_lengths.py --episodes 1000 --output-dir results

python task1_value_iteration.py --output-dir results
python task2_policy_iteration.py --output-dir results
python task3_first_visit_mc.py
```


