
import numpy as np
import torch
import matplotlib.pyplot as plt

from training.model import FluidCNN


# --------------------------------
# 1. Select computing device
# --------------------------------

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)


# --------------------------------
# 2. Load trained model
# --------------------------------

model = FluidCNN().to(device)

model.load_state_dict(
    torch.load(
        "models/best_fluid_model.pth",
        map_location=device,
        weights_only=True
    )
)

model.eval()

print("Trained model loaded successfully!")


# --------------------------------
# 3. Load unseen test data
# --------------------------------

test_data = np.load(
    "dataset/processed/test.npz"
)

X_test = test_data["X"]
Y_test = test_data["Y"]

scales = np.load(
    "dataset/processed/scales.npy"
)

print("Test input shape:", X_test.shape)
print("Test target shape:", Y_test.shape)


# --------------------------------
# 4. Convert test data into tensors
# --------------------------------

X_tensor = torch.from_numpy(
    X_test.astype(np.float32)
).to(device)

Y_tensor = torch.from_numpy(
    Y_test.astype(np.float32)
).to(device)


# --------------------------------
# 5. Predict fluid changes
# --------------------------------

with torch.no_grad():

    predicted_changes = model(X_tensor)


# Move predictions back to CPU
predicted_changes = predicted_changes.cpu().numpy()


# --------------------------------
# 6. Reconstruct next fluid states
# --------------------------------

# Actual next state
actual_next = X_test + Y_test

# AI predicted next state
predicted_next = X_test + predicted_changes


print("\nPrediction completed!")
print("Actual next state:", actual_next.shape)
print("Predicted next state:", predicted_next.shape)


# --------------------------------
# 7. Calculate prediction errors
# --------------------------------

# Error between actual and predicted changes
error = predicted_changes - Y_test

# Overall metrics
mae = np.mean(np.abs(error))

mse = np.mean(error ** 2)

print("\n========== OVERALL RESULTS ==========")

print("Mean Absolute Error:", mae)

print("Mean Squared Error:", mse)


# --------------------------------
# 8. Calculate error for each channel
# --------------------------------

channel_names = [
    "Density",
    "Velocity X",
    "Velocity Y"
]

print("\n========== CHANNEL-WISE RESULTS ==========")

for channel in range(3):

    channel_error = error[:, channel]

    channel_mae = np.mean(
        np.abs(channel_error)
    )

    channel_mse = np.mean(
        channel_error ** 2
    )

    print(f"\n{channel_names[channel]}")

    print("MAE:", channel_mae)

    print("MSE:", channel_mse)


# --------------------------------
# 9. Compare against zero-change baseline
# --------------------------------

# Baseline assumes fluid does not change
baseline_mae = np.mean(np.abs(Y_test))
baseline_mse = np.mean(Y_test ** 2)

print("\n========== BASELINE COMPARISON ==========")

print("Zero-change MAE:", baseline_mae)
print("AI MAE:", mae)

print("Zero-change MSE:", baseline_mse)
print("AI MSE:", mse)


# --------------------------------
# 10. Select one test example
# --------------------------------

index = min(10, len(X_test) - 1)

# Convert normalized values back to original scales
actual = actual_next[index] * scales[:, None, None]

predicted = predicted_next[index] * scales[:, None, None]

absolute_error = np.abs(actual - predicted)


# --------------------------------
# 11. Plot comparisons
# --------------------------------

fig, axes = plt.subplots(
    3, 3,
    figsize=(14, 12)
)

row_names = [
    "Density",
    "Velocity X",
    "Velocity Y"
]

for channel in range(3):

    # Actual
    vmin = min(
        actual[channel].min(),
        predicted[channel].min()
    )

    vmax = max(
        actual[channel].max(),
        predicted[channel].max()
    )

    im1 = axes[channel, 0].imshow(
        actual[channel],
        cmap="gray" if channel == 0 else "coolwarm",
        origin="lower",
        vmin=vmin,
        vmax=vmax
    )

    axes[channel, 0].set_title(
        f"Actual {row_names[channel]}"
    )

    # AI prediction
    im2 = axes[channel, 1].imshow(
        predicted[channel],
        cmap="gray" if channel == 0 else "coolwarm",
        origin="lower",
        vmin=vmin,
        vmax=vmax
    )

    axes[channel, 1].set_title(
        f"AI Predicted {row_names[channel]}"
    )

    # Absolute error
    im3 = axes[channel, 2].imshow(
        absolute_error[channel],
        cmap="magma",
        origin="lower"
    )

    axes[channel, 2].set_title(
        f"Absolute Error {row_names[channel]}"
    )

    plt.colorbar(im1, ax=axes[channel, 0])
    plt.colorbar(im2, ax=axes[channel, 1])
    plt.colorbar(im3, ax=axes[channel, 2])


plt.tight_layout()

plt.savefig(
    "models/prediction_comparison.png",
    dpi=150
)

plt.show()
