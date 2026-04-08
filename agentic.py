import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import pulp
import math

class DataIngestionAgent:
    def __init__(self, seed=42):
        self.seed = seed
        
    def fetch_data(self, num_samples=20):
        # Simulate real-time data
        # np.random.seed(self.seed)
        
        data = pd.DataFrame({
            "fire_id": range(1, num_samples + 1),
            "lat": np.random.uniform(10, 20, num_samples),
            "lon": np.random.uniform(75, 85, num_samples),
            "temperature": np.random.uniform(20, 45, num_samples), # Celsius
            "humidity": np.random.uniform(10, 60, num_samples),    # Percentage
            "wind_speed": np.random.uniform(0, 30, num_samples),   # km/h
            "wind_direction": np.random.uniform(0, 360, num_samples), # Degrees
            "population_density": np.random.uniform(10, 1000, num_samples), # People per sq km
            "base_intensity": np.random.uniform(1, 5, num_samples)
        })
        return data

class PredictionAgent:
    def __init__(self):
        self.model = LogisticRegression(solver='lbfgs', max_iter=1000)
        self.scaler = StandardScaler()
        self._train_dummy_model()
        
    def _train_dummy_model(self):
        # Create some dummy training data to train the Logistic Regression
        target_conditions = []
        features = []
        for _ in range(500):
            t = np.random.uniform(20, 45)
            w = np.random.uniform(0, 30)
            h = np.random.uniform(10, 60)
            
            # Simple heuristic to generate training labels
            risk_score = (t / 45) + (w / 30) - (h / 100)
            if risk_score > 1.2:
                label = 'High'
            elif risk_score > 0.7:
                label = 'Medium'
            else:
                label = 'Low'
                
            features.append([t, w, h])
            target_conditions.append(label)
            
        X = np.array(features)
        y = np.array(target_conditions)
        
        X_scaled = self.scaler.fit_transform(X)
        self.model.fit(X_scaled, y)
        
    def predict_risk(self, data):
        X = data[["temperature", "wind_speed", "humidity"]]
        X_scaled = self.scaler.transform(X)
        data = data.copy()
        
        data["risk_level"] = self.model.predict(X_scaled)
        
        # Risk factor numerical
        risk_map = {'Low': 1, 'Medium': 2, 'High': 3}
        data["risk_factor"] = data["risk_level"].map(risk_map)
        return data

class FireSpreadAgent:
    def __init__(self, simulation_hours=12):
        self.simulation_hours = simulation_hours
        
    def simulate_spread(self, data):
        data = data.copy()
        # Roughly 1 km is 0.009 degrees of lat/lon
        degrees_per_km = 0.009
        
        # Calculate displacement based on wind speed (km/h) and time (hrs)
        # Using wind direction standard math angle (0 is East, 90 is North)
        # Convert meteorological angle to math angle: math_angle = 270 - meteor_angle mod 360
        math_angles = np.radians((270 - data["wind_direction"]) % 360)
        
        # Assume fire spreads at a fraction of wind speed (e.g., 5%)
        spread_distance_km = data["wind_speed"] * self.simulation_hours * 0.05
        
        data["spread_lat"] = data["lat"] + (spread_distance_km * np.sin(math_angles)) * degrees_per_km
        data["spread_lon"] = data["lon"] + (spread_distance_km * np.cos(math_angles)) * degrees_per_km
        
        # Spread intensity increases with wind and initial intensity
        data["spread_intensity"] = data["base_intensity"] * (1 + data["wind_speed"] / 20)
        
        return data

class DamageEstimationAgent:
    def estimate_damage(self, data):
        data = data.copy()
        
        if "spread_intensity" not in data.columns:
            data["spread_intensity"] = data["base_intensity"] # Fallback if spread didn't run
            
        # Damage = Spread Intensity × Population × Risk Factor
        data["expected_damage"] = data["spread_intensity"] * (data["population_density"] + 1) * data["risk_factor"]
        return data

class OptimizationAgent:
    def allocate_resources(self, data, total_crews=10, total_tankers=3):
        data = data.copy()
        num_fires = len(data)
        
        # Formulate LP
        prob = pulp.LpProblem("Wildfire_Resource_Allocation", pulp.LpMaximize)
        
        # Decision Variables
        # Crews assigned to each fire (integer, max 3 per fire)
        crew_vars = pulp.LpVariable.dicts("Crews", data["fire_id"], lowBound=0, upBound=3, cat='Integer')
        # Tankers assigned to each fire (integer, max 1 per fire)
        tanker_vars = pulp.LpVariable.dicts("Tankers", data["fire_id"], lowBound=0, upBound=1, cat='Integer')
        
        # Objective: Maximize mitigated damage
        # Assume 1 crew mitigates 10% of damage, 1 tanker mitigates 30% of damage
        prob += pulp.lpSum([
            (crew_vars[fid] * 0.10 + tanker_vars[fid] * 0.30) * damage
            for fid, damage in zip(data["fire_id"], data["expected_damage"])
        ])
        
        # Constraints
        prob += pulp.lpSum([crew_vars[fid] for fid in data["fire_id"]]) <= total_crews, "Max_Crews"
        prob += pulp.lpSum([tanker_vars[fid] for fid in data["fire_id"]]) <= total_tankers, "Max_Tankers"
        
        # Solve
        prob.solve(pulp.PULP_CBC_CMD(msg=0))
        
        # Extract Results
        allocated_crews = []
        allocated_tankers = []
        for fid in data["fire_id"]:
            allocated_crews.append(int(pulp.value(crew_vars[fid])))
            allocated_tankers.append(int(pulp.value(tanker_vars[fid])))
            
        data["allocated_crews"] = allocated_crews
        data["allocated_tankers"] = allocated_tankers
        
        return data

class CoordinatorAgent:
    def __init__(self, total_crews=15, total_tankers=4):
        self.data_agent = DataIngestionAgent()
        self.prediction_agent = PredictionAgent()
        self.fire_spread_agent = FireSpreadAgent()
        self.damage_agent = DamageEstimationAgent()
        self.opt_agent = OptimizationAgent()
        
        self.total_crews = total_crews
        self.total_tankers = total_tankers
        self.logs = []
        
    def log(self, message):
        self.logs.append(message)
        
    def run_cycle(self):
        self.logs = [] # Reset logs for this cycle
        self.log("🚀 Starting new Coordinator Cycle...")
        
        # Step 1: Data Ingestion
        self.log("📡 DataIngestionAgent: Fetching new spatial fire data.")
        data = self.data_agent.fetch_data(num_samples=12)
        
        # Step 2: Prediction
        self.log("🧠 PredictionAgent: Predicting risk levels using Logistic Regression.")
        data = self.prediction_agent.predict_risk(data)
        
        # Evaluate conditions for simulated spread
        max_temp = data["temperature"].max()
        max_wind = data["wind_speed"].max()
        
        # Step 3: Conditional Fire Spread Simulation
        trigger_spread = False
        if max_temp > 35 or max_wind > 15:
            self.log(f"🔥 Condition Met (Max Temp: {max_temp:.1f}°C, Max Wind: {max_wind:.1f} km/h). FireSpreadAgent triggered.")
            data = self.fire_spread_agent.simulate_spread(data)
            trigger_spread = True
        else:
            self.log(f"❄️ Conditions stable. FireSpreadAgent NOT triggered.")
            data["spread_lat"] = data["lat"]
            data["spread_lon"] = data["lon"]
            data["spread_intensity"] = data["base_intensity"]
            
        # Step 4: Damage Estimation
        self.log("💥 DamageEstimationAgent: Calculating expected damage for all points.")
        data = self.damage_agent.estimate_damage(data)
        
        # Step 5: Optimization
        total_damage = data["expected_damage"].sum()
        if total_damage > 1000:
            self.log(f"⚠️ High Total Damage Predicted ({total_damage:.0f}). OptimizationAgent triggered.")
            data = self.opt_agent.allocate_resources(data, self.total_crews, self.total_tankers)
        else:
            self.log(f"✅ Total Damage Low ({total_damage:.0f}). Applying default resource allocation.")
            data["allocated_crews"] = 1
            data["allocated_tankers"] = 0
            
        self.log("✅ Cycle Complete.")
        
        state = {
            "data": data,
            "logs": self.logs,
            "spread_triggered": trigger_spread
        }
        return state
