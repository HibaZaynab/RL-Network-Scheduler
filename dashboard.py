# dashboard.py - SIMPLIFIED VERSION
import streamlit as st
import plotly.graph_objects as go
import numpy as np
from stable_baselines3 import PPO
from network_env import NetworkEnv
import traffic_generator
import time

# Page setup
st.set_page_config(
    page_title="RL Network Scheduler",
    layout="wide"
)

# Title
st.title("🌐 RL Network Scheduler Dashboard")

# Sidebar
st.sidebar.header("⚙️ Controls")

# Load AI model
try:
    model = PPO.load("models/final_model")
    st.sidebar.success("✓ AI model loaded")
except:
    st.sidebar.error("❌ Model not found!")
    st.sidebar.info("Run train_agent.py first")
    st.stop()

# Settings
traffic_load = st.sidebar.slider(
    "Traffic Load",
    min_value=0.3,
    max_value=0.95,
    value=0.7,
    step=0.05
)

attack_mode = st.sidebar.checkbox("🔴 Enable DDoS Attack")

num_steps = st.sidebar.number_input(
    "Steps to Run",
    min_value=100,
    max_value=1000,
    value=500
)

run_button = st.sidebar.button("▶️ Start", type="primary")

# Layout
col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("📊 Queue Sizes")
    queue_graph = st.empty()

with col2:
    st.subheader("📈 Metrics")
    metrics_box = st.empty()

# Run simulation
if run_button:
    # Setup
    env = NetworkEnv(attack_enabled=attack_mode)
    env.load_thresholds('thresholds.json')
    traffic_generator.set_traffic_load(traffic_load)
    
    state, _ = env.reset()
    
    # Storage
    q0_history = []
    q1_history = []
    q2_history = []
    q3_history = []
    
    progress = st.progress(0)
    
    # Run
    for step in range(num_steps):
        # AI chooses action
        action, _ = model.predict(state, deterministic=True)
        
        # Step
        state, reward, done, _, info = env.step(action)
        
        # Get queue sizes
        from network_env import queue_0, queue_1, queue_2, queue_3
        q0_history.append(len(queue_0))
        q1_history.append(len(queue_1))
        q2_history.append(len(queue_2))
        q3_history.append(len(queue_3))
        
        # Update every 10 steps
        if step % 10 == 0:
            # Queue graph
            fig = go.Figure()
            fig.add_trace(go.Scatter(y=q0_history, name='Video', line=dict(color='blue')))
            fig.add_trace(go.Scatter(y=q1_history, name='Download', line=dict(color='green')))
            fig.add_trace(go.Scatter(y=q2_history, name='Web', line=dict(color='orange')))
            if attack_mode:
                fig.add_trace(go.Scatter(y=q3_history, name='Attack', line=dict(color='red', dash='dash')))
            
            fig.update_layout(height=400, xaxis_title="Step", yaxis_title="Packets")
            queue_graph.plotly_chart(fig, use_container_width=True)
            
            # Metrics
            with metrics_box.container():
                m1, m2 = st.columns(2)
                with m1:
                    st.metric("Video Latency", f"{info['video_latency']:.1f} ms")
                    st.metric("Throughput", f"{info['throughput']:.2f}")
                with m2:
                    st.metric("Fairness", f"{info['fairness']:.2f}")
                    st.metric("Drops", f"{info['packet_drops']}")
        
        # Progress
        progress.progress((step + 1) / num_steps)
        
        if done:
            state, _ = env.reset()
    
    st.success("✅ Complete!")
    
    # Final stats
    st.subheader("Final Results")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Latency", f"{info['video_latency']:.1f} ms")
    c2.metric("Throughput", f"{info['throughput']:.2f}")
    c3.metric("Fairness", f"{info['fairness']:.2f}")
    c4.metric("Drops", f"{info['packet_drops']}")

# Instructions
st.sidebar.markdown("---")
st.sidebar.markdown("""
**How to use:**
1. Adjust traffic load slider
2. Toggle attack mode if testing security
3. Click Start button
4. Watch real-time performance!

**Metrics explained:**
- **Latency**: Lower is better (target <50ms)
- **Throughput**: Higher is better
- **Fairness**: Closer to 1.0 is better
- **Drops**: Lower is better
""")
