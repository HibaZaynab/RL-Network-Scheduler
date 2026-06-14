# train_agent.py  — QUICK TEST (≈10 min, ~200k steps)
# Run this first to verify the reward signal is working before committing
# to the full 3M-step train in train_local.py
# ------------------------------------------------------------
# WHAT CHANGED vs previous version:
#   - observation space is now 14-dim (was 12) — update model accordingly
#   - training at mixed loads (0.5, 0.7, 0.9) so agent generalises
#   - slightly larger network (256,256) for better capacity
# ------------------------------------------------------------
import os
import random
import traffic_generator
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.env_util import make_vec_env
from network_env import NetworkEnv

print("=" * 60)
print("QUICK TEST TRAIN  (~10 min / 200k steps)")
print("Purpose: verify reward signal before full run")
print("=" * 60)

os.makedirs('models', exist_ok=True)
os.makedirs('logs',   exist_ok=True)

# ----------------------------------------------------------------
# Use a wrapper that randomises load each episode.
# This forces the agent to learn a policy that works across loads
# rather than over-fitting to 70% — crucial for the eval scenarios.
# ----------------------------------------------------------------
class RandomLoadEnv(NetworkEnv):
    """Re-randomise traffic load on every reset."""
    def reset(self, seed=None, options=None):
        load = random.choice([0.5, 0.7, 0.9])
        traffic_generator.set_traffic_load(load)
        return super().reset(seed=seed, options=options)

traffic_generator.set_traffic_load(0.7)   # default

env = RandomLoadEnv(attack_enabled=False)
env.load_thresholds('thresholds.json')
env = Monitor(env, 'logs/')

print("\nCreating PPO agent  (obs=14, net=256x256)...")
model = PPO(
    "MlpPolicy",
    env,
    learning_rate   = 3e-4,
    n_steps         = 2048,
    batch_size      = 64,
    n_epochs        = 10,
    gamma           = 0.99,
    gae_lambda      = 0.95,
    clip_range      = 0.2,
    ent_coef        = 0.01,
    policy_kwargs   = dict(net_arch=dict(pi=[256, 256], vf=[256, 256])),
    verbose         = 1,
)
print(f"Parameters: {sum(p.numel() for p in model.policy.parameters()):,}")

print("\nTraining 200,000 steps...")
print("Watch ep_rew_mean — should rise (less negative) over time\n")
print("Expected: starts ~ -12000, should reach ~ -9000 or better\n")

model.learn(total_timesteps=200_000, progress_bar=True)
model.save("models/final_model")

print("\n" + "=" * 60)
print("✓ Quick test complete  →  models/final_model.zip")
print("Run: python3 evaluate.py  to check results")
print()
print("PASS criteria (video latency vs FIFO):")
print("  Light load  : RL < FIFO (FIFO~0.5, target RL < 0.4)")
print("  Medium load : RL < FIFO (FIFO~1.0, target RL < 0.7)")
print("  Heavy load  : RL < FIFO (FIFO~1.5, target RL < 1.0)")
print("  Under attack: RL < FIFO (FIFO~177, target RL < 50)")
print()
print("If passing: run train_local.py for full 3M-step training")
print("=" * 60)
