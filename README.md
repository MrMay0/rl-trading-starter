# RL Trading Starter (Project 1)

Minimal RL project to trade a single asset with discrete actions (sell / hold / buy).

I chose **NVIDIA (NVDA)** as the underlying asset due to its strong popularity and, more importantly, because it consistently ranks among the stocks with the **highest daily trading volume**, which makes it a natural and realistic candidate for a buy–sell trading strategy.

At this stage, transaction costs are deliberately simplified and correspond **only to price differences** (i.e. PnL driven by returns). There are **no explicit fees, bid–ask spread costs, or market impact** modeled in the first version. This simplification is intentional: the objective is to **learn and practice reinforcement learning concepts**, build a clean and controlled environment, and ensure full understanding of the RL pipeline before progressively adding more realistic frictions later on.

Goal: learn RL theory by building a clean environment, baselines, then tabular RL, and iteratively extend this foundation toward more realistic financial settings.

## Setup
```bash
python -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install numpy pandas matplotlib pytest