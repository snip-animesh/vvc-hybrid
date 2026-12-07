# vvc-hybrid — hybrid-action RL for Volt-VAR control and DER dispatch

CS258/EE227 final project — Animesh Sarkar Tusher (environment side), Lu Sun (learning side).
Feeders and load data from github.com/yg-smile/RL_VVC_dataset (Gao & Yu).

## Folders

| Folder / file | What it holds | Owner |
|---|---|---|
| common/ | shared contract: spec.py (formats), agent_api.py (6 agent functions) | both |
| configs/base.yaml | costs, prices, battery, training and algorithm settings | both |
| envs/ | feeder environment (vvc_der_env.py), devices, profiles, make_env; mock env | Animesh (mock: Lu) |
| baselines/ | rule-based policy | Animesh |
| agents/ | DQN (Animesh); networks, hybrid PPO, hybrid SAC, make_agent (Lu) | both |
| train.py, evaluate.py | training loop and final test | Lu |
| plots/ | test-day figures (Animesh), learning curves (Lu) | both |
| tests/ | test_env.py (Animesh), test_agents.py (Lu) | both |
| data/ | NOT in the zip, see data/README.txt | |
| docs/ | Lu's pilot report | |

## Setup (lab server)

    conda activate vvc-rl          # Python 3.11, torch 2.6.0 cu124, opendssdirect.py 0.9.4, gymnasium, pvlib
    cd vvc-hybrid                  # always run from this folder

## Check that everything works

    python -m pytest tests/ -v                 # expect all passed (GPU tests run on the server)
    python -m envs.vvc_der_env                 # 13-bus self-test
    python -m envs.vvc_der_env 123             # 123-bus self-test (separate run)

## Run

    python train.py --method sac_multi --feeder 13 --seeds 0 1 2 3 4 --jobs 5
    python train.py --method rule --feeder 13
    python evaluate.py --all --feeder 13 --jobs 8
    python -m plots.test_figures --feeder 13
    python -m plots.train_curves --feeder 13

Methods: rule, dqn, ppo_multi, ppo_single, ppo_noscale, sac_multi, sac_single, sac_noscale
(+ _loss for the loss-only ablation, _w3-<value> for the voltage-weight sweep).
Side experiments: add --tag pilot (results/pilot/) or --mock (fake env, results/mock/).

See CHANGELOG.txt for every change and the items still open.
