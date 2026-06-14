# network_env.py
import gymnasium as gym
from gymnasium import spaces
import numpy as np
import json

import traffic_generator

# ============================================
# ENVIRONMENT STATE
# ============================================

queue_0 = []  # Video
queue_1 = []  # Download
queue_2 = []  # Web
queue_3 = []  # Attack

MAX_QUEUE_SIZE = 100
BANDWIDTH      = 100
ATTACK_ENABLED = False

timestep           = 0
packets_served     = [0, 0, 0, 0]
total_latency      = [0, 0, 0, 0]
packet_drops       = 0
packets_arrived    = [0, 0, 0, 0]

queue_history          = [[], [], [], []]
latency_history        = []
video_latency_history  = []

thresholds = None


# ============================================
# GYMNASIUM ENVIRONMENT CLASS
# ============================================

class NetworkEnv(gym.Env):

    def __init__(self, max_queue_size=100, bandwidth=100, attack_enabled=False):
        super().__init__()

        # 14-dimensional observation:
        #   [q0_size .. q3_size]           4  — queue lengths (how backlogged)
        #   [q0_mean_age .. q3_mean_age]   4  — average wait time per queue
        #   [q0_max_age  .. q3_max_age]    4  — oldest packet age (urgency signal)
        #   [q0_norm_size, q1_norm_size]   2  — video & download as fraction of MAX
        # The max_age of queue_0 is the most critical signal: it tells the agent
        # "a video packet has been waiting N steps — serve it NOW."
        self.observation_space = spaces.Box(
            low=0, high=500, shape=(14,), dtype=np.float32
        )
        self.action_space = spaces.Discrete(4)

        global MAX_QUEUE_SIZE, BANDWIDTH, ATTACK_ENABLED
        MAX_QUEUE_SIZE = max_queue_size
        BANDWIDTH      = bandwidth
        ATTACK_ENABLED = attack_enabled

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        reset_environment()
        return get_current_state(), {}

    def step(self, action):
        reward = do_one_timestep(action)
        state  = get_current_state()
        done   = (timestep >= 1000)
        info   = get_metrics()
        return state, reward, done, False, info

    def load_thresholds(self, filepath='thresholds.json'):
        load_thresholds_from_file(filepath)

    def save_thresholds(self, filepath='thresholds.json'):
        save_thresholds_to_file(filepath)


# ============================================
# CORE FUNCTIONS
# ============================================

def reset_environment():
    global queue_0, queue_1, queue_2, queue_3
    global timestep, packets_served, total_latency
    global packet_drops, packets_arrived
    global queue_history, latency_history, video_latency_history

    queue_0, queue_1, queue_2, queue_3 = [], [], [], []

    timestep           = 0
    packets_served     = [0, 0, 0, 0]
    total_latency      = [0, 0, 0, 0]
    packet_drops       = 0
    packets_arrived    = [0, 0, 0, 0]

    queue_history         = [[], [], [], []]
    latency_history       = []
    video_latency_history = []

    traffic_generator.reset_timestep()


def add_packet_to_queue(packet):
    global queue_0, queue_1, queue_2, queue_3
    global packet_drops, packets_arrived

    is_attack = detect_if_attack(packet)

    if is_attack or packet['type'] == 'attack':
        if len(queue_3) < MAX_QUEUE_SIZE:
            queue_3.append(packet)
            packets_arrived[3] += 1
        else:
            packet_drops += 1

    elif packet['type'] == 'video':
        if len(queue_0) < MAX_QUEUE_SIZE:
            queue_0.append(packet)
            packets_arrived[0] += 1
        else:
            packet_drops += 1

    elif packet['type'] == 'download':
        if len(queue_1) < MAX_QUEUE_SIZE:
            queue_1.append(packet)
            packets_arrived[1] += 1
        else:
            packet_drops += 1

    else:  # web
        if len(queue_2) < MAX_QUEUE_SIZE:
            queue_2.append(packet)
            packets_arrived[2] += 1
        else:
            packet_drops += 1


def detect_if_attack(packet):
    global thresholds
    if thresholds is None:
        return False
    if packet['type'] == 'attack':
        return True
    key = packet['type'] + '_size_threshold'
    if key in thresholds:
        if packet['size'] > thresholds[key]:
            return True
    return False


# ============================================
# SERVING + REWARD
# ============================================

def serve_packet_from_queue(queue_number):
    global packets_served, total_latency, video_latency_history, latency_history

    queues = [queue_0, queue_1, queue_2, queue_3]
    queue  = queues[queue_number]

    # ---------- PROSPECTIVE PENALTY (before serving) ----------
    # Only penalise skipping video when it's genuinely urgent (age > URGENCY_THRESHOLD).
    # Below threshold: video is fresh, agent should freely serve other queues
    #   → preserves throughput and fairness at light/medium load.
    # Above threshold: penalty ramps up, making video the dominant choice.
    #
    # URGENCY_THRESHOLD = 3 steps:
    #   Below 3: no penalty — agent free to serve download/web (throughput/fairness).
    #   Above 3: penalty scales to 12.0 at age=MAX_LAT_PROSP, guaranteeing video wins.
    #   3 chosen because: at 70% load video inter-arrival ~1.4 steps,
    #   so age=3 means the agent has already skipped video ~2 times — urgent enough.
    URGENCY_THRESHOLD = 3
    MAX_LAT_PROSP     = 20.0
    prospective_penalty = 0.0
    if queue_number != 0 and queue_0:
        oldest_video_age = timestep - queue_0[0]['arrival_time']
        if oldest_video_age > URGENCY_THRESHOLD:
            excess      = oldest_video_age - URGENCY_THRESHOLD
            scale_range = MAX_LAT_PROSP - URGENCY_THRESHOLD
            norm_excess = min(excess / scale_range, 1.0)
            prospective_penalty = 10.0 * norm_excess

    # ---------- WASTED STEP ----------
    if len(queue) == 0:
        total_backlog = sum(len(q) for q in queues[:3])
        wasted_penalty = -0.5 * (1 + total_backlog / 20.0)
        return wasted_penalty - prospective_penalty

    # ---------- SERVE PACKET ----------
    packet = queue.pop(0)
    packets_served[queue_number] += 1

    latency = timestep - packet['arrival_time']
    total_latency[queue_number] += latency
    latency_history.append(latency)
    if queue_number == 0:
        video_latency_history.append(latency)

    r = calculate_reward(queue_number, latency)
    return r - prospective_penalty


def calculate_reward(queue_number, latency):
    """
    Multi-objective reward  R(t) = -α·L_video - β·J_video + γ·T + δ·F - ε·D - λ·A

    Key insight: α=12 makes video latency the DOMINANT term.
    At MAX_LAT=20, serving a video packet that waited 20 steps costs -12.
    The throughput reward (+1) and fairness reward (+0.4 max) together
    can never offset a high video latency — so the only winning strategy
    is to serve video early (latency ≤ 3 = only -1.8 penalty + 3.0 quick bonus = net +1.2).

    MAX_LAT=20 chosen because at 70% load, queues grow ~0.6/step.
    After 30+ steps the video queue has ~18 packets, so avg wait is ~9 steps.
    Normalising to 20 means the agent learns the practical urgency scale.
    """

    MAX_LAT  = 20.0
    norm_lat = min(latency / MAX_LAT, 1.0)

    alpha = 12.0   # video latency — dominant, enforced by prospective penalty when stale
    beta  = 0.5    # jitter (secondary)
    gamma = 1.0    # throughput (serve any legit packet)
    delta = 3.0    # fairness weight — calibrated for arrival-rate-proportional fairness
    eps   = 1.0    # drop penalty
    lam   = 5.0    # attack penalty

    r = 0.0

    # 1. Video latency penalty + video bonus
    # Fresh video (age<=2) net = +3.5. For download: +1.0(throughput) + delta*F_gain.
    # When fairness is low (F~0.5), improving it by serving download ~+0.1 gives
    # delta*0.1 = 0.3 — not enough to beat video alone. But over many steps the
    # agent learns to interleave: serve video 2x, then download 1x keeps F high,
    # which means the ongoing delta*F term (~3.0*0.9=2.7) benefits every future step.
    # When video is stale (age>3): prospective penalty (up to 12.0) makes video mandatory.
    if queue_number == 0:
        r -= alpha * norm_lat
        r += 1.5   # flat base
        if latency <= 2:
            r += 1.0    # net: +3.5 — download+fairness_gain can now reach ~3.5 too
        elif latency <= 5:
            r += 2.0    # net: +3.5
        elif latency <= 10:
            r += 1.0    # net: +2.5
        else:
            r += 0.5    # net: +2.0 — prospective penalty also active here

    # 2. Jitter (video only, needs enough history)
    if queue_number == 0 and len(video_latency_history) > 5:
        recent = video_latency_history[-10:]
        jitter = np.std(recent) / MAX_LAT
        r -= beta * jitter

    # 3. Throughput: reward for serving any legit packet
    if queue_number != 3:
        r += gamma

    # 4. Fairness (Jain's Index) — only after warm-up
    if sum(packets_served[:3]) > 20:
        r += delta * calculate_fairness()

    # 5. Drop penalty: queue near capacity
    for q in [queue_0, queue_1, queue_2]:
        if len(q) > MAX_QUEUE_SIZE * 0.8:
            r -= eps
            break

    # 6. Attack penalty — strongly discourage serving queue_3
    if queue_number == 3:
        r -= lam

    return r


def calculate_fairness():
    """
    Priority-weighted Jain's Fairness Index across Q0 (Video), Q1 (Download), Q2 (Web).

    Standard Jain's Fairness Index measures equal throughput across all queues,
    which is incorrect for QoS scheduling where traffic classes have different
    priority levels. We use priority weights (2, 1, 1): video has twice the
    scheduling priority of download and web, which are treated as equal
    best-effort traffic.

    Jain's index is computed over (served[i] / weight[i]). If each queue is
    served proportionally to its weight, all normalised values are equal and
    the index equals 1.0 (perfect weighted fairness).

    Example: served=(500, 250, 250) with weights (2, 1, 1)
      normalised = (250, 250, 250) — perfectly equal -> Jain = 1.0
    Example: served=(999, 1, 0) — starvation of lower queues -> Jain ~ 0.33
    Example: served=(333, 333, 333) — equal service ignoring priority -> Jain = 0.75

    This rewards the agent for serving video more than download/web while
    still preventing starvation of lower-priority queues.
    """
    WEIGHTS = (2.0, 1.0, 1.0)
    served  = packets_served[:3]

    if sum(served) == 0:
        return 0.0

    # Normalise by weight: fair = each normalised value is equal
    normalised = [max(served[i], 0.001) / WEIGHTS[i] for i in range(3)]
    s  = sum(normalised)
    sq = sum(x * x for x in normalised)
    return (s * s) / (3.0 * sq)


# ============================================
# STATE OBSERVATION
# ============================================

def get_current_state():
    """
    14-dimensional state vector:
      0-3  : queue sizes (q0..q3)
      4-7  : mean age of packets in each queue
      8-11 : max age (oldest packet) in each queue  ← urgency signal
      12-13: q0 and q3 size normalised by MAX_QUEUE_SIZE  ← saturation signal

    The max_age of queue_0 is the most actionable signal: it tells the agent
    exactly how long the oldest video packet has been waiting, which directly
    maps to the prospective penalty in serve_packet_from_queue.
    """
    qs = [queue_0, queue_1, queue_2, queue_3]
    sizes     = [float(len(q)) for q in qs]
    mean_ages = []
    max_ages  = []
    for q in qs:
        if q:
            ages = [timestep - p['arrival_time'] for p in q]
            mean_ages.append(float(np.mean(ages)))
            max_ages.append(float(max(ages)))
        else:
            mean_ages.append(0.0)
            max_ages.append(0.0)

    # Normalised saturation: how full are video and attack queues
    norm_video_fill  = sizes[0] / float(MAX_QUEUE_SIZE)
    norm_attack_fill = sizes[3] / float(MAX_QUEUE_SIZE)

    state = sizes + mean_ages + max_ages + [norm_video_fill, norm_attack_fill]
    return np.array(state, dtype=np.float32)


# ============================================
# MAIN TIMESTEP
# ============================================

def do_one_timestep(action):
    global timestep

    timestep += 1

    new_packets = traffic_generator.generate_all_traffic(attack_mode=ATTACK_ENABLED)
    for pkt in new_packets:
        pkt['arrival_time'] = timestep     # sync to env clock
        add_packet_to_queue(pkt)

    reward = serve_packet_from_queue(action)

    queue_history[0].append(len(queue_0))
    queue_history[1].append(len(queue_1))
    queue_history[2].append(len(queue_2))
    queue_history[3].append(len(queue_3))

    return reward


# ============================================
# METRICS
# ============================================

def get_metrics():
    avg_lat = [
        total_latency[i] / packets_served[i] if packets_served[i] > 0 else 0
        for i in range(4)
    ]
    throughput = sum(packets_served[:3]) / timestep if timestep > 0 else 0
    return {
        'video_latency':         avg_lat[0],
        'download_latency':      avg_lat[1],
        'web_latency':           avg_lat[2],
        'throughput':            throughput,
        'fairness':              calculate_fairness(),
        'packet_drops':          packet_drops,
        'attack_packets_served': packets_served[3]
    }


# ============================================
# THRESHOLD I/O
# ============================================

def load_thresholds_from_file(filepath='thresholds.json'):
    global thresholds
    try:
        with open(filepath, 'r') as f:
            thresholds = json.load(f)
        print(f"✓ Loaded thresholds from {filepath}")
    except Exception:
        print(f"⚠ Could not load thresholds from {filepath}")
        thresholds = None


def save_thresholds_to_file(filepath='thresholds.json'):
    global thresholds
    if thresholds:
        with open(filepath, 'w') as f:
            json.dump(thresholds, f, indent=2)
        print(f"✓ Saved thresholds to {filepath}")


# ============================================
# SELF-TEST
# ============================================

if __name__ == "__main__":
    import traffic_generator as tg
    tg.set_traffic_load(0.7)
    env   = NetworkEnv()
    state, _ = env.reset()
    print(f"State shape : {state.shape}")
    print(f"Initial state: {state}")
    for i in range(5):
        a = env.action_space.sample()
        s, r, done, _, info = env.step(a)
        print(f"Step {i+1}: action={a}  reward={r:.2f}  "
              f"video_lat={info['video_latency']:.1f}  "
              f"fairness={info['fairness']:.2f}")
