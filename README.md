# RL Network Packet Scheduler

A reinforcement learning agent that schedules network packets better than traditional algorithms — minimising video latency while keeping traffic fair and detecting DDoS attacks.

---

## Overview

Traditional schedulers like FIFO and Priority Queue are static — they cannot adapt to changing conditions. This project trains a **PPO (Proximal Policy Optimization)** agent to dynamically decide which packet queue to serve at each timestep, learning to balance:

- Low video latency (real-time traffic)
- High throughput
- Fair bandwidth distribution
- DDoS attack isolation

---

## How It Works

The network is modelled as a custom Gymnasium environment with 4 queues:

| Queue | Traffic Type | Priority |
|-------|-------------|----------|
| 0 | Video (real-time) | Highest |
| 1 | Download (bulk) | Medium |
| 2 | Web (bursty) | Low |
| 3 | Attack (DDoS) | Isolated |

At each timestep the agent observes a **14-dimensional state**:
- Queue sizes (4)
- Mean packet age per queue (4)
- Max packet age per queue (4) — key urgency signal
- Normalised fill levels for video and attack queues (2)

And picks which queue to serve (action space: 0-3).

### Reward Function

R(t) = -α·L_video - β·Jitter + γ·Throughput + δ·Fairness - ε·Drops - λ·Attack

- α = 12 — video latency is the dominant term
- Fairness uses a QoS-weighted Jain's Index (Video:Download:Web = 3:2:1)
- A prospective penalty activates when a video packet has waited more than 3 steps, forcing the agent to prioritise it

### Attack Detection

Packets are flagged as attacks if their size exceeds mean + 3×std of normal traffic, computed by baseline_collector.py and stored in thresholds.json.

---

## Results

| Scenario | FIFO Latency | RL Latency | Fairness (RL) |
|----------|-------------|------------|---------------|
| Light Load (0.3) | ~0.5 | <0.4 | >0.90 |
| Medium Load (0.7) | ~1.0 | <0.7 | >0.90 |
| Heavy Load (0.9) | ~1.5 | <1.0 | >0.90 |
| Under Attack | ~177 | <50 | >0.90 |

---

## Project Structure

```
RL-Network-Scheduler/
│
├── network_env.py           # Gymnasium environment (queues, reward, state)
├── traffic_generator.py     # Generates realistic heterogeneous traffic
├── train_agent.py           # Quick training run (~200k steps, ~10 min)
├── train_local.py           # Full training (1.5M steps, ~3-4 hrs on CPU)
├── evaluate.py              # Evaluate RL vs FIFO vs Priority Queue
├── baseline_collector.py    # Collect baseline stats for attack detection
├── dashboard.py             # Real-time Streamlit dashboard
├── utils.py                 # Testing and graphing utilities
├── thresholds.json          # Attack detection thresholds
├── requirements.txt         # Python dependencies
└── models/
    └── final_model.zip      # Pre-trained PPO model (ready to use)
```

---

## Installation

```bash
git clone https://github.com/HibaZaynab/RL-Network-Scheduler.git
cd RL-Network-Scheduler
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Windows: use `venv\Scripts\activate` instead

---

## Usage

### Run evaluation (pre-trained model included)

```bash
python evaluate.py
```

Runs 4 test scenarios and saves comparison graphs to results/

### Launch live dashboard

```bash
streamlit run dashboard.py
```

Adjust traffic load, toggle DDoS attack mode, and watch the agent make real-time scheduling decisions.

### Train from scratch

Quick test (~10 min):
```bash
python train_agent.py
```

Full training (~3-4 hrs):
```bash
python train_local.py
```

---

## Baselines Compared

| Method | Description | Problem |
|--------|-------------|---------|
| FIFO | Serves oldest packet regardless of type | Video gets stuck behind bulk traffic |
| Priority Queue | Always serves video first | Web and download starve under heavy load |
| RL (Ours) | Learns adaptive policy | Balances all objectives simultaneously |

---

## Dependencies

```
stable-baselines3==2.3.2
gymnasium==0.29.1
numpy
matplotlib
streamlit
plotly
torch
```

---

## License

MIT
