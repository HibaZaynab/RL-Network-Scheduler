# train_local.py  — FULL TRAINING (3M steps, ~3-4 hours on CPU)
# Run after train_agent.py confirms the reward is working.
# ------------------------------------------------------------
import os
import random
import traffic_generator
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import CheckpointCallback
from network_env import NetworkEnv

print("🚀 FULL TRAINING — 3M steps")
print("=" * 50)

os.makedirs("models/checkpoints", exist_ok=True)
os.makedirs("tensorboard_logs",   exist_ok=True)
os.makedirs("logs",               exist_ok=True)

# ----------------------------------------------------------------
# RandomLoadEnv: re-randomise traffic load every episode.
# The agent sees 30%, 50%, 70%, 90% load during training.
# This is the key to cross-load generalisation.
# ----------------------------------------------------------------
class RandomLoadEnv(NetworkEnv):
    def reset(self, seed=None, options=None):
        load = random.choice([0.3, 0.5, 0.7, 0.9])
        traffic_generator.set_traffic_load(load)
        return super().reset(seed=seed, options=options)

traffic_generator.set_traffic_load(0.7)

env = RandomLoadEnv(attack_enabled=False)
env.load_thresholds('thresholds.json')
env = Monitor(env, 'logs/')

# ----------------------------------------------------------------
# Model — same architecture as quick test so checkpoint is compatible
# ----------------------------------------------------------------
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
    tensorboard_log = "./tensorboard_logs/"
)

print(f"Parameters: {sum(p.numel() for p in model.policy.parameters()):,}")
print("\nStarting training...")
print("Monitor: tensorboard --logdir tensorboard_logs\n")

checkpoint_cb = CheckpointCallback(
    save_freq   = 200_000,
    save_path   = "./models/checkpoints/",
    name_prefix = "ppo_scheduler",
    verbose     = 1
)

model.learn(
    total_timesteps = 3_000_000,
    callback        = checkpoint_cb,
    progress_bar    = False
)

model.save("models/final_model")

print("\n✅ TRAINING COMPLETE")
print("  Model      → models/final_model.zip")
print("  Checkpoints→ models/checkpoints/")
print("  TensorBoard→ tensorboard_logs/")
print("\nNow run:  python3 evaluate.py")
