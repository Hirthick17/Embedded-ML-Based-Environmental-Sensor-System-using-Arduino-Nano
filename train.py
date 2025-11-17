# Colab: train_mlp_and_export.ipynb (or .py)
!pip install -q tensorflow pandas numpy

import numpy as np
import pandas as pd
import json
from tensorflow import keras
from tensorflow.keras import layers
from pathlib import Path

# ---------- 1) Load dataset ----------
# Put data.csv in Colab (upload or mount drive). Expected columns: temp, light, humidity, activate
DATA_PATH = "data.csv"
if not Path(DATA_PATH).exists():
    # example synthetic dataset fallback
    df = pd.DataFrame({
      "temp":[0.2,0.9,0.4,0.1,0.8],
      "light":[0.5,0.3,0.7,0.2,0.6],
      "humidity":[0.3,0.4,0.6,0.1,0.7],
      "activate":[0,1,1,0,1]
    })
    df.to_csv(DATA_PATH, index=False)
else:
    df = pd.read_csv(DATA_PATH)

X = df[["temp","light","humidity"]].values.astype(np.float32)
y = df["activate"].values.astype(np.float32)

# ---------- 2) Build and train tiny MLP ----------
hidden_neurons = 4   # change smaller/larger as needed (2..6 recommended for Nano)
model = keras.Sequential([
    layers.Input(shape=(3,)),
    layers.Dense(hidden_neurons, activation='relu', name='hidden'),
    layers.Dense(1, activation='sigmoid', name='out')
])

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
model.fit(X, y, epochs=300, batch_size=8, verbose=0)  # verbose=1 to see training

loss, acc = model.evaluate(X, y, verbose=0)
print("Train accuracy:", acc)

# ---------- 3) Extract weights & biases ----------
# Keras Dense layer: weights shape: (in_features, out_features)
W1, b1 = model.get_layer('hidden').get_weights()  # W1 shape (3, H), b1 shape (H,)
W2, b2 = model.get_layer('out').get_weights()     # W2 shape (H,1), b2 shape (1,)

params = {
  "n_input": 3,
  "n_hidden": int(W1.shape[1]),
  "n_output": 1,
  "W1": W1.tolist(),
  "b1": b1.tolist(),
  "W2": W2.flatten().tolist(),  # shape -> (H,)
  "b2": float(b2[0])
}

# write JSON for verification
with open("mlp_params.json","w") as f:
    json.dump(params, f, indent=2)
print("Saved mlp_params.json")

# ---------- 4) Generate C header (mlp_weights.h) ----------
def c_array_2d(name, arr):
    r = len(arr); c = len(arr[0])
    s = f"// {name}: {r}x{c}\nstatic const float {name}[{r}][{c}] = {{\n"
    for i in range(r):
        s += "  { " + ", ".join(f"{v:.8f}f" for v in arr[i]) + " },\n"
    s += "};\n\n"
    return s

def c_array_1d(name, arr):
    s = f"// {name}: {len(arr)}\nstatic const float {name}[{len(arr)}] = {{ " + ", ".join(f"{v:.8f}f" for v in arr) + " };\n\n"
    return s

c_code = "// Auto-generated mlp_weights.h\n\n"
c_code += c_array_2d("W1", params["W1"])      # W1[3][H]
c_code += c_array_1d("b1", params["b1"])      # b1[H]
c_code += c_array_1d("W2", params["W2"])      # W2[H]
c_code += f"// output bias\nstatic const float b2 = {params['b2']:.8f}f;\n\n"
c_code += f"// architecture\nstatic const int N_INPUT = {params['n_input']};\nstatic const int N_HIDDEN = {params['n_hidden']};\nstatic const int N_OUTPUT = {params['n_output']};\n"

with open("mlp_weights.h","w") as f:
    f.write(c_code)

print("Saved mlp_weights.h (copy this file into Arduino project)")
print("Preview:\n")
print(c_code[:800])   # show beginning for quick preview
