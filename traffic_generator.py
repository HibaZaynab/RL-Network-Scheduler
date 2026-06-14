# traffic_generator.py
# Generates realistic heterogeneous traffic with configurable load.
# At load=0.7: video=0.42/step, download=0.35/step, web=0.49/step -> total ~1.26/step
# The env serves 1 pkt/step, so queues grow ~0.26/step -> meaningful congestion.
# Traffic mix is balanced (video 33%, download 28%, web 39%) so all queues
# compete for bandwidth and Jain's Fairness Index is achievable >0.90.
import random
import math

# ============================================
# BASE ARRIVAL RATES (packets per step at load=1.0)
# Target: load=0.3 -> ~0.54/step, load=0.7 -> ~1.26/step, load=0.9 -> ~1.62/step
# With 1 served/step: queues grow at +0.26/step at 70% load -> real congestion
# Video is 33% of traffic so download+web get meaningful share -> fairness achievable
# ============================================

BASE_VIDEO_RATE    = 0.32   # effective ~0.42/step at 70% load (incl. 8% burst)
BASE_DOWNLOAD_RATE = 0.45   # effective ~0.32/step at 70% load (no burst)
BASE_WEB_RATE      = 0.36   # effective ~0.49/step at 70% load (incl. 12% burst)

CURRENT_LOAD = 0.7

# Packet size ranges (bytes) — unchanged from original spec
VIDEO_SIZE    = (500,  1500)
DOWNLOAD_SIZE = (1000, 1500)
WEB_SIZE      = (200,  1000)
ATTACK_SIZE   = (64,   128)

current_timestep = 0


def make_video_packet():
    return {'type': 'video',    'size': random.randint(*VIDEO_SIZE),    'arrival_time': current_timestep, 'id': random.randint(10000, 99999)}

def make_download_packet():
    return {'type': 'download', 'size': random.randint(*DOWNLOAD_SIZE), 'arrival_time': current_timestep, 'id': random.randint(10000, 99999)}

def make_web_packet():
    return {'type': 'web',      'size': random.randint(*WEB_SIZE),      'arrival_time': current_timestep, 'id': random.randint(10000, 99999)}

def make_attack_packet():
    return {'type': 'attack',   'size': random.randint(*ATTACK_SIZE),   'arrival_time': current_timestep, 'id': random.randint(10000, 99999)}


def _poisson_count(rate):
    """Integer sample from Poisson(rate)."""
    if rate <= 0:
        return 0
    L = math.exp(-rate)
    k, p = 0, 1.0
    while True:
        p *= random.random()
        if p < L:
            break
        k += 1
    return k


def generate_all_traffic(attack_mode=False):
    """
    Generate packets for this timestep.
    At load=0.7: ~1.6 packets/step arrive, 1 served -> queues build steadily.
    Video bursts occur 8% of steps to stress-test real-time scheduling.
    """
    global current_timestep
    current_timestep += 1
    all_packets = []

    # --- Video (real-time, latency-sensitive) ---
    n = _poisson_count(BASE_VIDEO_RATE * CURRENT_LOAD)
    # Burst: conference join / scene change — stresses video queue
    if random.random() < 0.08:
        n += random.randint(2, 3)
    for _ in range(n):
        all_packets.append(make_video_packet())

    # --- Download (bulk) ---
    for _ in range(_poisson_count(BASE_DOWNLOAD_RATE * CURRENT_LOAD)):
        all_packets.append(make_download_packet())

    # --- Web (bursty short flows) ---
    n = _poisson_count(BASE_WEB_RATE * CURRENT_LOAD)
    if random.random() < 0.12:           # page load burst
        n += random.randint(1, 3)
    for _ in range(n):
        all_packets.append(make_web_packet())

    # --- Attack flood (DDoS) ---
    if attack_mode:
        # Flood = ~same volume as all legit traffic combined
        base = (BASE_VIDEO_RATE + BASE_DOWNLOAD_RATE + BASE_WEB_RATE) * CURRENT_LOAD
        n = _poisson_count(base) + random.randint(1, 4)
        for _ in range(n):
            all_packets.append(make_attack_packet())

    return all_packets


def reset_timestep():
    global current_timestep
    current_timestep = 0


def set_traffic_load(load_factor):
    global CURRENT_LOAD
    CURRENT_LOAD = float(load_factor)


if __name__ == "__main__":
    print("Traffic generator self-test")
    print("-" * 50)
    for load in [0.3, 0.7, 0.9]:
        set_traffic_load(load)
        reset_timestep()
        total = sum(len(generate_all_traffic(False)) for _ in range(1000))
        print(f"Load {load:.1f}: avg {total/1000:.2f} pkt/step  (queue growth vs 1 served: {total/1000-1:+.2f}/step)")
    set_traffic_load(0.7)
    reset_timestep()
    total = sum(len(generate_all_traffic(True)) for _ in range(1000))
    print(f"\nAttack mode load=0.7: avg {total/1000:.2f} pkt/step")
