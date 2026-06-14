# baseline_collector.py - SIMPLIFIED VERSION
import numpy as np
import json
from network_env import NetworkEnv

print("=" * 60)
print("COLLECTING BASELINE DATA")
print("This finds normal traffic patterns so we can detect attacks")
print("=" * 60)

# Create environment (no attacks)
env = NetworkEnv(attack_enabled=False)

# Storage for data
video_sizes = []
download_sizes = []
web_sizes = []

print("\nRunning simulation for 10,000 steps...")
print("This takes about 2-3 minutes\n")

# Reset and run
state, _ = env.reset()

for step in range(10000):
    # Take random action (doesn't matter, we just want traffic stats)
    action = env.action_space.sample()
    state, reward, done, _, info = env.step(action)
    
    # Collect packet sizes from queues
    # Import queue variables from network_env
    from network_env import queue_0, queue_1, queue_2
    
    for packet in queue_0:
        video_sizes.append(packet['size'])
    
    for packet in queue_1:
        download_sizes.append(packet['size'])
    
    for packet in queue_2:
        web_sizes.append(packet['size'])
    
    # Progress
    if (step + 1) % 1000 == 0:
        print(f"  Progress: {step + 1}/10000")
    
    if done:
        state, _ = env.reset()

print("\n✓ Data collection done!")

# Calculate thresholds
print("\nCalculating thresholds...")
print("(Threshold = average + 3 × standard deviation)")

thresholds = {}

# Video thresholds
if len(video_sizes) > 0:
    avg = np.mean(video_sizes)
    std = np.std(video_sizes)
    threshold = avg + 3 * std
    thresholds['video_size_threshold'] = float(threshold)
    print(f"\nVideo packets:")
    print(f"  Average size: {avg:.1f} bytes")
    print(f"  Standard deviation: {std:.1f} bytes")
    print(f"  → Threshold: {threshold:.1f} bytes")

# Download thresholds
if len(download_sizes) > 0:
    avg = np.mean(download_sizes)
    std = np.std(download_sizes)
    threshold = avg + 3 * std
    thresholds['download_size_threshold'] = float(threshold)
    print(f"\nDownload packets:")
    print(f"  Average size: {avg:.1f} bytes")
    print(f"  Standard deviation: {std:.1f} bytes")
    print(f"  → Threshold: {threshold:.1f} bytes")

# Web thresholds
if len(web_sizes) > 0:
    avg = np.mean(web_sizes)
    std = np.std(web_sizes)
    threshold = avg + 3 * std
    thresholds['web_size_threshold'] = float(threshold)
    print(f"\nWeb packets:")
    print(f"  Average size: {avg:.1f} bytes")
    print(f"  Standard deviation: {std:.1f} bytes")
    print(f"  → Threshold: {threshold:.1f} bytes")

# Save to file
with open('thresholds.json', 'w') as f:
    json.dump(thresholds, f, indent=2)

print("\n" + "=" * 60)
print("✓ BASELINE COLLECTION COMPLETE")
print("✓ Thresholds saved to: thresholds.json")
print("=" * 60)

print("\n📊 Thresholds:")
print(json.dumps(thresholds, indent=2)) 
