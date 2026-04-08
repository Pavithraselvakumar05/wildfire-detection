import streamlit as st
import pandas as pd
import folium
from streamlit_folium import st_folium
from agentic import CoordinatorAgent

st.set_page_config(page_title="Wildfire AI Multi-Agent System", layout="wide")

# Initialize Session State
if "coordinator" not in st.session_state:
    st.session_state.coordinator = CoordinatorAgent()
    
if "system_state" not in st.session_state:
    st.session_state.system_state = None

st.title("🔥 Wildfire Spread Prediction & Resource Optimization")
st.markdown("A **Real-Time Agentic System** for dynamic wildfire management.")

# Sidebar Controls
with st.sidebar:
    st.header("Agent Orchestration")
    st.write("Click below to trigger a new cycle. The Coordinator Agent will dynamically engage sub-agents based on real-time data.")
    
    if st.button("🚀 Run Next Cycle", type="primary", use_container_width=True):
        with st.spinner("Coordinator Agent is orchestrating..."):
            st.session_state.system_state = st.session_state.coordinator.run_cycle()
            
    st.markdown("---")
    st.header("Available Resources")
    st.metric("Total Ground Crews", st.session_state.coordinator.total_crews)
    st.metric("Total Air Tankers", st.session_state.coordinator.total_tankers)

if st.session_state.system_state is None:
    st.info("👈 Click **Run Next Cycle** in the sidebar to start.")
else:
    state = st.session_state.system_state
    data = state["data"]
    logs = state["logs"]
    spread_triggered = state["spread_triggered"]

    col1, col2 = st.columns([1, 2])

    with col1:
        st.subheader("📜 Agent Decision Logs")
        with st.container(height=300):
            for log in logs:
                if log.startswith("🚀") or log.startswith("✅"):
                    st.markdown(f"**{log}**")
                elif log.startswith("⚠️") or log.startswith("🔥"):
                    st.warning(log)
                else:
                    st.info(log, icon="🤖")
                    
        st.subheader("🚒 Resource Allocation")
        alloc_data = data[["fire_id", "risk_level", "expected_damage", "allocated_crews", "allocated_tankers"]].copy()
        alloc_data.set_index("fire_id", inplace=True)
        st.dataframe(alloc_data.style.background_gradient(cmap="Reds", subset=["expected_damage"]), use_container_width=True)

    with col2:
        st.subheader("🗺️ Fire Spread Map")
        st.markdown(f"**Condition:** {'Spread Simulation TRIGGERED' if spread_triggered else 'Spread Simulation SKIPPED (Stable Conditions)'}")
        
        # Center map approximately around the generated data
        center_lat = data["lat"].mean()
        center_lon = data["lon"].mean()
        m = folium.Map(location=[center_lat, center_lon], zoom_start=6, tiles="CartoDB dark_matter")
        
        for idx, row in data.iterrows():
            # Color based on risk level
            color_map = {"Low": "green", "Medium": "orange", "High": "red"}
            color = color_map.get(row["risk_level"], "blue")
            
            # Initial fire point
            folium.CircleMarker(
                location=[row["lat"], row["lon"]],
                radius=6,
                color=color,
                fill=True,
                fill_color=color,
                popup=f"<b>Fire ID:</b> {row['fire_id']}<br>"
                      f"<b>Risk:</b> {row['risk_level']}<br>"
                      f"<b>Temp:</b> {row['temperature']:.1f}°C<br>"
                      f"<b>Wind:</b> {row['wind_speed']:.1f} km/h<br>"
                      f"<b>Crews:</b> {row.get('allocated_crews', 0)}<br>"
                      f"<b>Tankers:</b> {row.get('allocated_tankers', 0)}",
                tooltip=f"Fire {row['fire_id']} (Start Cycle)"
            ).add_to(m)
            
            # Simulated spread point (if triggered)
            if spread_triggered and ("spread_lat" in row) and ("spread_lon" in row):
                folium.CircleMarker(
                    location=[row["spread_lat"], row["spread_lon"]],
                    radius=4,
                    color="red" if row["risk_level"] == "High" else "yellow",
                    fill=True,
                    fill_opacity=0.4,
                    tooltip=f"Fire {row['fire_id']} (12-hour simulation)"
                ).add_to(m)
                
                # Draw a line between initial and spread point
                folium.PolyLine(
                    locations=[[row["lat"], row["lon"]], [row["spread_lat"], row["spread_lon"]]],
                    color="red" if row["risk_level"] == "High" else "yellow",
                    weight=2,
                    opacity=0.6,
                    dash_array='5, 5'
                ).add_to(m)
                
        st_folium(m, width="100%", height=500)
        
    st.subheader("📊 Detailed Agent Data Output")
    st.dataframe(data.style.highlight_max(axis=0, subset=["temperature", "wind_speed", "expected_damage"]), use_container_width=True)