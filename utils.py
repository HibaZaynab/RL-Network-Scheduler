# utils.py
import numpy as np
import matplotlib.pyplot as plt
import json


def test_rl_agent(env, model, num_tests=20):
    """Test the trained RL agent"""
    all_results = []

    for test in range(num_tests):
        state, _ = env.reset()
        done = False

        while not done:
            if isinstance(state, np.ndarray):
                state = state.astype(np.float32)
            action, _ = model.predict(state, deterministic=True)
            state, reward, done, _, info = env.step(action)

        all_results.append(info)

    return {
        'video_latency': np.mean([r['video_latency'] for r in all_results]),
        'throughput':    np.mean([r['throughput'] for r in all_results]),
        'fairness':      np.mean([r['fairness'] for r in all_results]),
        'packet_drops':  np.mean([r['packet_drops'] for r in all_results])
    }


def test_fifo(env, num_tests=20):
    """
    True FIFO — serve whichever packet arrived earliest, across all queues.
    No priority given to any traffic type. Purely time-based.
    This causes video packets to get stuck behind bulk/web traffic,
    resulting in high video latency — the core problem RL solves.
    """
    all_results = []

    for test in range(num_tests):
        state, _ = env.reset()
        done = False

        while not done:
            from network_env import queue_0, queue_1, queue_2, queue_3

            # Find the queue whose head packet arrived earliest
            oldest_time = float('inf')
            action = 0  # default

            for i, q in enumerate([queue_0, queue_1, queue_2, queue_3]):
                if len(q) > 0 and q[0]['arrival_time'] < oldest_time:
                    oldest_time = q[0]['arrival_time']
                    action = i

            state, reward, done, _, info = env.step(action)

        all_results.append(info)

    return {
        'video_latency': np.mean([r['video_latency'] for r in all_results]),
        'throughput':    np.mean([r['throughput'] for r in all_results]),
        'fairness':      np.mean([r['fairness'] for r in all_results]),
        'packet_drops':  np.mean([r['packet_drops'] for r in all_results])
    }


def test_priority(env, num_tests=20):
    """
    Static Priority Queuing — always serve video first, then download, then web.
    Video gets great latency but web traffic starves under heavy load.
    Fairness index drops significantly — the starvation problem RL's
    Jain's Fairness Index reward term is designed to fix.
    Attack queue (queue 3) is never served — no security awareness.
    """
    all_results = []

    for test in range(num_tests):
        state, _ = env.reset()
        done = False

        while not done:
            from network_env import queue_0, queue_1, queue_2, queue_3

            # Strict priority: video > download > web, attack ignored
            if len(queue_0) > 0:
                action = 0
            elif len(queue_1) > 0:
                action = 1
            elif len(queue_2) > 0:
                action = 2
            else:
                action = 3

            state, reward, done, _, info = env.step(action)

        all_results.append(info)

    return {
        'video_latency': np.mean([r['video_latency'] for r in all_results]),
        'throughput':    np.mean([r['throughput'] for r in all_results]),
        'fairness':      np.mean([r['fairness'] for r in all_results]),
        'packet_drops':  np.mean([r['packet_drops'] for r in all_results])
    }


def make_comparison_graph(fifo_results, priority_results, rl_results, filename):
    """Create bar chart comparing all three"""

    metrics = ['video_latency', 'throughput', 'fairness', 'packet_drops']
    titles  = ['Video Latency (lower is better)', 'Throughput (higher is better)',
               'Fairness Index (higher is better)', 'Packet Drops (lower is better)']

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.flatten()

    for i, metric in enumerate(metrics):
        fifo_val     = fifo_results[metric]
        priority_val = priority_results[metric]
        rl_val       = rl_results[metric]

        axes[i].bar(
            ['FIFO', 'Priority', 'RL (Ours)'],
            [fifo_val, priority_val, rl_val],
            color=['#ff6b6b', '#4ecdc4', '#45b7d1']
        )

        axes[i].set_title(titles[i], fontsize=13, fontweight='bold')
        axes[i].set_ylabel('Value')
        axes[i].grid(axis='y', alpha=0.3)

        for j, val in enumerate([fifo_val, priority_val, rl_val]):
            axes[i].text(j, val, f'{val:.2f}', ha='center', va='bottom', fontweight='bold')

    plt.suptitle('RL Scheduler vs Baselines', fontsize=15, fontweight='bold', y=1.01)
    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    print(f"✓ Graph saved: {filename}")
    plt.close()


def save_results(all_results, filename):
    """Save results to JSON"""
    with open(filename, 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"✓ Results saved: {filename}")
