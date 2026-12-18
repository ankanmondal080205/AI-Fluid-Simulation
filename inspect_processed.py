
import numpy as np
import matplotlib.pyplot as plt

data = np.load("dataset/processed/train.npz")

X = data["X"]
Y = data["Y"]

# Select a different training example
index = 50

current = X[index]
change = Y[index]

fig, axes = plt.subplots(2, 2, figsize=(11, 9))

# 1. Current density
axes[0, 0].imshow(
    current[0],
    cmap="gray",
    origin="lower"
)
axes[0, 0].set_title("Current Density")

# 2. Change in density
limit = max(np.max(np.abs(change[0])), 1e-8)

im1 = axes[0, 1].imshow(
    change[0],
    cmap="coolwarm",
    origin="lower",
    vmin=-limit,
    vmax=limit
)
axes[0, 1].set_title("Change in Density")
plt.colorbar(im1, ax=axes[0, 1])

# 3. Change in horizontal velocity
limit = max(np.max(np.abs(change[1])), 1e-8)

im2 = axes[1, 0].imshow(
    change[1],
    cmap="coolwarm",
    origin="lower",
    vmin=-limit,
    vmax=limit
)
axes[1, 0].set_title("Change in Velocity X")
plt.colorbar(im2, ax=axes[1, 0])

# 4. Change in vertical velocity
limit = max(np.max(np.abs(change[2])), 1e-8)

im3 = axes[1, 1].imshow(
    change[2],
    cmap="coolwarm",
    origin="lower",
    vmin=-limit,
    vmax=limit
)
axes[1, 1].set_title("Change in Velocity Y")
plt.colorbar(im3, ax=axes[1, 1])

plt.tight_layout()
plt.show()
