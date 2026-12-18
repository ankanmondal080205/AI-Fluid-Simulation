
import numpy as np
import matplotlib.pyplot as plt

# Load the first simulation
data = np.load(
    "dataset/raw/simulation_000.npy"
)

# Select one frame
frame = data[50]

# Extract density
density = frame[0]

plt.figure(figsize=(7, 7))

plt.imshow(
    density,
    cmap="gray",
    origin="lower"
)

plt.title("Saved Smoke Simulation - Frame 50")

plt.colorbar(label="Smoke Density")

plt.show()
