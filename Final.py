import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

# --- ML Part: Synthetic data generation and model training ---

def generate_and_save_synthetic_data(filename='synthetic_blood_data.csv', n_samples=1000, random_state=42):
    np.random.seed(random_state)
    rbc = np.random.normal(loc=5.0, scale=0.75, size=n_samples)
    rbc = np.clip(rbc, 3.5, 7.0)
    wbc = np.random.normal(loc=8.0, scale=3.0, size=n_samples)
    wbc = np.clip(wbc, 2.0, 20.0)
    platelets = np.random.normal(loc=275, scale=75, size=n_samples)
    platelets = np.clip(platelets, 100, 450)

    labels = []
    for i in range(n_samples):
        if rbc[i] < 4.5:
            labels.append(0)  # HBOC
        elif wbc[i] > 12:
            labels.append(1)  # PFC
        else:
            labels.append(2)  # Encapsulated Hb

    data = pd.DataFrame({
        'RBC': rbc,
        'WBC': wbc,
        'Platelets': platelets,
        'Formulation': labels
    })
    data.to_csv(filename, index=False)
    print(f"Synthetic dataset saved as {filename}")

# Preset formulation info with oxygen capacity in mL O2 per mL blood
formulations = {
    0: {
        "name": "Hemoglobin-Based Oxygen Carrier (HBOC)",
        "composition": "Polymerized bovine hemoglobin (10g/dL), saline (0.9%), dextran (2g/dL)",
        "o2_capacity": 0.8
    },
    1: {
        "name": "Perfluorocarbon Emulsion (PFC)",
        "composition": "Perfluorodecalin (20% v/v), egg yolk phospholipids, saline",
        "o2_capacity": 0.072
    },
    2: {
        "name": "Encapsulated Hemoglobin (Liposome-Encapsulated)",
        "composition": "Stroma-free human Hb encapsulated in phospholipid vesicles, PEG, electrolytes",
        "o2_capacity": 0.12
    }
}

# Generate dataset (run once)
generate_and_save_synthetic_data()

# Load dataset and train model
df = pd.read_csv('synthetic_blood_data.csv')
X = df[['RBC', 'WBC', 'Platelets']]
y = df['Formulation']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = RandomForestClassifier(n_estimators=50, random_state=42)
model.fit(X_train, y_train)

# --- MODEL PERFORMANCE METRICS ---
y_pred = model.predict(X_test)
print("\n=== MODEL PERFORMANCE METRICS ===")
print(f"Accuracy: {accuracy_score(y_test, y_pred)*100:.2f}%")
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("Classification Report:\n", classification_report(y_test, y_pred))

def predict_formulation(rbc, wbc, platelets):
    input_df = pd.DataFrame([[rbc, wbc, platelets]], columns=['RBC', 'WBC', 'Platelets'])
    pred_array = model.predict(input_df)
    pred = int(pred_array[0])
    return formulations[pred]

# --- Simulation functions ---

def carreau_viscosity(mu_0, mu_inf, lambda_c, n, gamma_dot):
    return mu_inf + (mu_0 - mu_inf) * (1 + (lambda_c * gamma_dot)**2)**((n - 1) / 2)

def oxygen_saturation(pO2, p50, hill_n):
    return (pO2**hill_n) / (p50**hill_n + pO2**hill_n)

def flow_rate(radius, length, viscosity, delta_P):
    delta_P_pa = delta_P * 133.322
    return (np.pi * radius**4 * delta_P_pa) / (8 * viscosity * length)

# --- MAIN SIMULATION ---
if __name__ == "__main__":
    print("\n=== ARTIFICIAL BLOOD FORMULATION AND PERFORMANCE SIMULATION ===\n")

    rbc = float(input("Enter RBC count (10^6/uL): "))
    wbc = float(input("Enter WBC count (10^3/uL): "))
    platelets = float(input("Enter Platelets count (10^3/uL): "))

    result = predict_formulation(rbc, wbc, platelets)
    print(f"\nRecommended Artificial Blood Formulation: {result['name']}")
    print(f"Composition: {result['composition']}")
    print(f"Oxygen Carrying Capacity: {result['o2_capacity']} mL O2/mL blood\n")

    cardiac_output = float(input("Enter cardiac output (L/min): "))
    artery_length = float(input("Enter artery length (m): "))
    artery_radius = float(input("Enter artery radius (m): "))
    blood_pressure_in = float(input("Enter inlet blood pressure (mmHg): "))
    tissue_o2_demand = float(input("Enter tissue oxygen demand (mL O2/min): "))

    mu_0 = float(input("Enter viscosity at zero shear μ₀ (Pa·s): "))
    mu_inf = float(input("Enter viscosity at infinite shear μ∞ (Pa·s): "))
    lambda_c = float(input("Enter Carreau model λ (s): "))
    n = float(input("Enter shear-thinning index n: "))

    p50 = float(input("Enter P50 (mmHg): "))
    hill_n = float(input("Enter Hill coefficient: "))

    shear_rate = float(input("Enter shear rate (1/s): "))
    arterial_pO2 = float(input("Enter arterial pO2 (mmHg): "))

    o2_capacity = result['o2_capacity']

    viscosity = carreau_viscosity(mu_0, mu_inf, lambda_c, n, shear_rate)
    Q_m3_s = flow_rate(artery_radius, artery_length, viscosity, blood_pressure_in)
    Q_L_min = Q_m3_s * 1000 * 60
    SaO2 = oxygen_saturation(arterial_pO2, p50, hill_n)
    O2_delivery = Q_L_min * 1000 * o2_capacity * SaO2
    performance_index = O2_delivery / tissue_o2_demand

    print("\n=== SIMULATION RESULTS ===")
    print(f"Effective Viscosity: {viscosity*1000:.3f} mPa·s")
    print(f"Predicted Flow Rate: {Q_L_min:.2f} L/min")
    print(f"Oxygen Saturation: {SaO2*100:.1f} %")
    print(f"Oxygen Delivery: {O2_delivery:.1f} mL O2/min")
    print(f"Performance Index: {performance_index:.2f} (1.0 = meets demand)")

    # --- OXYGEN DELIVERY VISUALIZATION ---
    print("\nGenerating Oxygen Delivery Visualization...")

    pO2_values = np.linspace(10, 120, 100)
    SaO2_values = [oxygen_saturation(p, p50, hill_n) for p in pO2_values]
    O2_delivery_values = [Q_L_min * 1000 * o2_capacity * s for s in SaO2_values]

    plt.figure(figsize=(8, 5))
    plt.plot(pO2_values, O2_delivery_values, color='crimson', linewidth=2)
    plt.xlabel("Arterial pO₂ (mmHg)")
    plt.ylabel("O₂ Delivery (mL O₂/min)")
    plt.title("Oxygen Delivery vs Arterial pO₂")
    plt.grid(True)
    plt.show()

    # --- 2D Blood Flow Animation ---
    vessel_radius = artery_radius * 100
    vessel_length = 100
    num_cells = int(np.clip(np.pi * vessel_radius**2 * 10, 10, 100))
    flow_speed = np.clip(cardiac_output / 10, 0.01, 0.1)

    np.random.seed(42)
    x_positions = np.random.uniform(0, vessel_length, num_cells)
    y_positions = np.random.uniform(-vessel_radius, vessel_radius, num_cells)

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.set_xlim(0, vessel_length)
    ax.set_ylim(-vessel_radius*1.2, vessel_radius*1.2)
    ax.set_aspect('equal')
    ax.set_title("2D Blood Flow Animation Reflecting Simulation Inputs")
    ax.set_xlabel("Vessel Length (scaled units)")
    ax.set_ylabel("Radius (scaled units)")

    ax.plot([0, vessel_length], [vessel_radius, vessel_radius], 'k--')
    ax.plot([0, vessel_length], [-vessel_radius, -vessel_radius], 'k--')

    scat = ax.scatter(x_positions, y_positions, s=60, c='red', alpha=0.8)

    def update(frame):
        global x_positions, y_positions
        x_positions += flow_speed
        x_positions = np.where(x_positions > vessel_length, 0, x_positions)
        scat.set_offsets(np.column_stack((x_positions, y_positions)))
        return scat,

    ani = FuncAnimation(fig, update, frames=300, interval=50, blit=True)
    plt.show()

