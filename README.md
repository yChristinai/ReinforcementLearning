# ReinforcementLearning
Reinforcement learning assignment on Dec 6th, 2026

This repository includes the three methods required for this assignment:
1. Task 1: Value iteration.
2. Task 2: Policy iteration.
3. Task 3: First-visit Monte Carlo control, using Exploring Starts and two on-policy epsilon-greedy policies.
   
The same market, wealth grid, portfolio menu, utility parameter, and discount factor are used across all three tasks. Tasks 1 and 2 use the known market distribution. Task 3 trains with sampled returns and evaluates frozen policies using the known market distribution.


## Market and wealth-grid configuration
There are 10 stocks, each with an initial price of \$100. Every week, each stock independently returns either \(+10\%\) or \(-5\%\). The probability of an up move for Stock \(i\) is \(0.25+0.05(i-1)\).

| Setting | Value |
|---|---:|
| Number of stocks, \(d\) | 10 |
| Weekly up return | \(+10\%\) |
| Weekly down return | \(-5\%\) |
| Up probabilities, Stocks 1–10 | 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70 |
| Lower and upper exit limits, \(L,H\) | 20, 34 |
| Initial wealth, \(x_0\) | 26 |
| Continuing wealth grid, \(G\) | \(\{20,22,24,26,28,30,32\}\) |
| Risk parameter, \(\alpha\) | 0.03 |
| Discount factor, \(\gamma\) | 0.95 |

Stock outcomes are independent across stocks and weeks, giving \(2^{10}=1{,}024\) possible joint market outcomes per week.
The portfolio menu has 10 actions. Each action invests \$20 in one stock; any remaining cash earns zero return. All 10 actions are feasible at every continuing wealth state, giving 70 feasible state-action pairs.

The one-period reward is based on unprojected post-trade wealth \(Y\), using
\[
U_\alpha(Y)=1-\exp(-\alpha Y).
\]
For a continuing state, wealth is projected downward onto the grid before the next decision. Episodes end when wealth exits through the Low or High boundary, and the exit-trade reward is included.

The High boundary is reachable with positive probability: starting from \(x_0=26\), investing in Stock 10 for four consecutive up weeks increases wealth by \$2 each week and reaches \(H=34\). This sequence has probability \(0.70^4=0.2401\).

The portfolio menu includes a risk-return trade-off. For example, investing \$20 in Stock 4 gives an expected weekly dollar gain of \$0.20 with variance 2.16; investing in Stock 2 gives an expected gain of \(-\$0.10\) with variance 1.89.

## Repository contents
```text
.
├── configuration.py
├── Function_Configurations.py
├── common.py
├── Value_Iteration.py
├── Policy_Iteration.py
├── Monte_Carlo_Method.py
├── pilot_episode.py
└── results/
```

- `configuration.py` defines the market and wealth-grid configuration.
- `Function_Configurations.py` defines experiment settings, including seeds and training budgets.
- `common.py` contains functions shared by the task scripts.
- `Value_Iteration.py`, `Policy_Iteration.py`, and `Monte_Carlo_Method.py` implement the three assignment tasks.
- `pilot_episode.py` runs an optional episode-length diagnostic.
- `results/` contains generated figures, tables, CSV histories, and JSON summaries.

## Requirements and setup
Python 3.10 or later is recommended. The project uses NumPy and Matplotlib.
From the repository root, create and activate a virtual environment:
```bash
python -m venv .venv
```
On macOS or Linux:
```bash
source .venv/bin/activate
```
On Windows PowerShell:
```powershell
.\.venv\Scripts\Activate.ps1
```
Install the dependencies:
```bash
python -m pip install --upgrade pip
python -m pip install numpy matplotlib
```

## Running the experiments
From the repository root, run the configuration checks and task scripts in this order:
```bash
python configuration.py
python Function_Configurations.py
python common.py
python Value_Iteration.py --output-dir results
python Policy_Iteration.py --output-dir results
python Monte_Carlo_Method.py

The optional pilot diagnostic is:

```bash
python pilot_episode.py --episodes 1000 --output-dir results
```

The main output files are:
| Task | Generated outputs |
|---|---|
| Task 1 | `results/figure1_value_iteration.png`, `results/task1_value_iteration_history.csv`, `results/task1_value_iteration_summary.json` |
| Task 2 | `results/figure2_policy_iteration.png`, `results/table1_policy_choices.csv`, `results/task2_policy_iteration_history.csv`, `results/task2_policy_iteration_state_values.csv`, `results/task2_policy_iteration_summary.json` |
| Task 3 | `results/figure3_mc_gap.png`, `results/table2_test_results.csv`, `results/task3_mc_summary.json` |



## Methods and settings
### Task 1 — Value Iteration
Value Iteration is initialized with \(v_0=0\) and stops when the maximum change between successive sweeps is at most \(10^{-10}\).

### Task 2 — Policy Iteration
The initial policy invests \$20 in Stock 1 at every continuing wealth state. Policy evaluation uses a direct solution of
\[
(I-\gamma P_\pi)v_\pi=r_\pi
\]
with a residual tolerance of \(10^{-10}\). During policy improvement, a tie within \(10^{-12}\) retains the incumbent action.

### Task 3 — First-visit Monte Carlo Control
All runs initialize \(\hat q(s,a)=0\). The on-policy runs start at \(x_0=26\), using fixed exploration rates \(\varepsilon=0.05\) and \(\varepsilon=0.20\). The initial greedy action is Stock 1 under the first-action tie rule.
Exploring Starts samples uniformly from the 70 feasible state-action pairs. Each run uses 20,000 training episodes, with checkpoints at:
```text
1, 100, 500, 1,000, 2,500, 5,000, 10,000, 20,000
```

The training seeds are:
| Run | Training seed |
|---|---:|
| Exploring Starts | 8367260 |
| On-policy, \(\varepsilon=0.05\) | 2608367 |
| On-policy, \(\varepsilon=0.20\) | 6083672 |

For the Monte Carlo gap plot, Exploring Starts is evaluated using its greedy policy. Each on-policy run is evaluated using its actual \(\varepsilon\)-greedy policy, with exploration retained. Table 2 uses 10,000 fresh test episodes per policy. The committed test-seed settings in `Function_Configurations.py` should be used when reproducing the results.

## Reported results
### Tasks 1 and 2
| Method | Value at \(x_0=26\) | Greedy portfolio at \(x_0\) |
|---|---:|---|
| Value Iteration | 9.4074613115 | \$20 in Stock 10 |
| Policy Iteration | 9.4074613130 | \$20 in Stock 10 |
The final values differ by approximately \(1.484\times10^{-9}\) and agree to eight decimal places. Policy Iteration makes two policy improvements. In Table 1, the final choices are Stock 10 at \(x=20\) and \(x=26\), and Stock 1 at \(x=32\).

### Task 3 checkpoint gaps
Gaps are measured relative to the Task 2 benchmark \(v^*(26)=9.4074613130\).
| Run | Gap at episode 1 | Gap at episode 20,000 | Greedy portfolio at \(x_0\), first to last checkpoint |
|---|---:|---:|---|
| Exploring Starts | 5.801224 | 0.4373923 | Stock 1 to Stock 10 |
| \(\varepsilon=0.05\) | 5.992676 | 0.5535667 | Stock 1 to Stock 7 |
| \(\varepsilon=0.20\) | 4.278061 | 1.068294 | Stock 4 to Stock 9 |

The gaps generally decrease as training progresses, though not monotonically. The higher-\(\varepsilon\) run explores more, but its evaluated policy also retains more random actions; it has the largest final gap.

### Table 2 exit outcomes
| Final policy | Greedy portfolio at \(x_0\) | Low exit fraction | High exit fraction | Mean weeks to exit |
|---|---|---:|---:|---:|
| Exploring Starts, greedy policy | Stock 10 | 0.2915 | 0.7085 | 66.43 |
| On-policy, \(\varepsilon=0.05\), exploration retained | Stock 7 | 0.5610 | 0.4390 | 69.37 |
Stock 10 has an up probability of 0.70, compared with 0.55 for Stock 7. This is consistent with the higher High-exit fraction for the Exploring-Starts policy. The on-policy outcomes also reflect its retained exploration and actions at other wealth states.

# Reproducing all results
Run these commands from the repository root and in this order:
```bash
python configuration.py
python Function_Configurations.py
python common.py

python pilot_episode.py --episodes 1000 --output-dir results

python Value_Iteration.py --output-dir results
python Policy_Iteration.py --output-dir results
python Monte_Carlo_Method.py
```


