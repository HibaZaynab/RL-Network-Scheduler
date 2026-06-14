# evaluate.py
import os
import traffic_generator
from stable_baselines3 import PPO
from network_env import NetworkEnv
from utils import test_rl_agent, test_fifo, test_priority, make_comparison_graph, save_results

print("=" * 60)
print("EVALUATING PERFORMANCE")
print("=" * 60)

os.makedirs('results', exist_ok=True)

print("\n1. Loading trained AI...")
try:
    env = NetworkEnv(attack_enabled=False)
    env.load_thresholds('thresholds.json')
    model = PPO.load("models/final_model", env=env)
    print("   ✓ Model loaded")
except Exception as e:
    print(f"   ✗ Failed: {e}")
    exit(1)

test_cases = [
    {'name': 'Light Load',   'load': 0.3, 'attack': False},
    {'name': 'Medium Load',  'load': 0.7, 'attack': False},
    {'name': 'Heavy Load',   'load': 0.9, 'attack': False},
    {'name': 'Under Attack', 'load': 0.7, 'attack': True},
]

all_results = {}

for tc in test_cases:
    print(f"\n{'='*60}")
    print(f"Scenario: {tc['name']}")
    print(f"{'='*60}")
    traffic_generator.set_traffic_load(tc['load'])

    env = NetworkEnv(attack_enabled=tc['attack'])
    env.load_thresholds('thresholds.json')

    print("  FIFO...")
    fifo_r = test_fifo(env, num_tests=20)
    print("  Priority Queue...")
    pq_r   = test_priority(env, num_tests=20)
    print("  RL Agent...")
    rl_r   = test_rl_agent(env, model, num_tests=20)

    all_results[tc['name']] = {'FIFO': fifo_r, 'Priority': pq_r, 'RL': rl_r}

    print(f"\n  {'Method':<15} {'Video Latency':<15} {'Throughput':<13} {'Fairness':<12}")
    print(f"  {'-'*55}")
    for name, res in [('FIFO', fifo_r), ('Priority', pq_r), ('RL (Ours)', rl_r)]:
        print(f"  {name:<15} {res['video_latency']:<15.2f} {res['throughput']:<13.3f} "
              f"{res['fairness']:<12.3f}")

    graph_name = tc['name'].lower().replace(' ', '_')
    make_comparison_graph(fifo_r, pq_r, rl_r, f"results/{graph_name}.png")

save_results(all_results, 'results/all_results.json')

print("\n" + "=" * 60)
print("SUMMARY")
print("=" * 60)
print("Fairness = Priority-weighted Jain's Index (Video:Download:Web = 2:1:1)")
print("Target: Video latency >=40% better than FIFO, Fairness >=0.90")
print()

for name, res in all_results.items():
    fifo_lat = res['FIFO']['video_latency']
    rl_lat   = res['RL']['video_latency']
    pq_lat   = res['Priority']['video_latency']
    pct_fifo = ((fifo_lat - rl_lat) / fifo_lat * 100) if fifo_lat > 0 else 0

    lat_ok  = "✓" if pct_fifo >= 40 else ("~" if pct_fifo >= 0 else "✗")
    fair_ok = "✓" if res['RL']['fairness'] >= 0.90 else "~"

    print(f"{name}:")
    print(f"  {lat_ok} Video latency : RL={rl_lat:.2f}  FIFO={fifo_lat:.2f}  "
          f"Priority={pq_lat:.2f}  (vs FIFO: {pct_fifo:+.1f}%)")
    print(f"  {fair_ok} Fairness      : RL={res['RL']['fairness']:.3f}  "
          f"FIFO={res['FIFO']['fairness']:.3f}  "
          f"Priority={res['Priority']['fairness']:.3f}")
    print(f"    Throughput    : RL={res['RL']['throughput']:.3f}  "
          f"FIFO={res['FIFO']['throughput']:.3f}  "
          f"Priority={res['Priority']['throughput']:.3f}")
    if name == 'Under Attack':
        atk_rl   = res['RL'].get('attack_packets_served', 0)
        atk_fifo = res['FIFO'].get('attack_packets_served', 0)
        atk_pq   = res['Priority'].get('attack_packets_served', 0)
        print(f"    Attack served : RL={atk_rl:.1f}  "
              f"FIFO={atk_fifo:.1f}  Priority={atk_pq:.1f}  (lower=better)")
    print()

print("✓ Graphs saved to results/")
