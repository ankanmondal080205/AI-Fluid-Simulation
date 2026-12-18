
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
# 2. Load trained CNN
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

print("Trained CNN loaded successfully!")


# --------------------------------
# 3. Load test dataset
# --------------------------------

data = np.load(
    "dataset/processed/test.npz"
)

X_test = data["X"].astype(np.float32)

scales = np.load(
    "dataset/processed/scales.npy"
)

print("Test data shape:", X_test.shape)


# --------------------------------
# 4. Configure autonomous rollout
# --------------------------------

ROLLOUT_STEPS = 50

if len(X_test) < ROLLOUT_STEPS + 1:
    raise ValueError("Not enough test frames for rollout.")

# Start from an actual unseen test state
initial_state = X_test[0].copy()

# Store AI predictions
predicted_states = [initial_state.copy()]

# Current state begins with the initial frame
current_state = initial_state.copy()


# --------------------------------
# 5. Run autonomous simulation
# --------------------------------

print("\nStarting autonomous AI simulation...")

with torch.no_grad():

    for step in range(ROLLOUT_STEPS):

        # Convert current state to a tensor
        input_tensor = torch.from_numpy(
            current_state.copy()
        ).unsqueeze(0).to(device)

        # Predict change in fluid state
        predicted_change = model(input_tensor)

        predicted_change = (
            predicted_change.squeeze(0)
            .cpu()
            .numpy()
        )

        # Update state using AI prediction
        current_state = (
            current_state + predicted_change
        ).astype(np.float32)

        # Store predicted state
        predicted_states.append(
            current_state.copy()
        )

        if (step + 1) % 10 == 0:

            print(
                f"AI completed frame {step + 1}"
            )


predicted_states = np.stack(predicted_states)

print("\nAUTONOMOUS SIMULATION COMPLETE!")

print("Generated frames:", len(predicted_states))
print("Generated shape:", predicted_states.shape)


# --------------------------------
# 6. Get actual reference frames
# --------------------------------

# The test examples are consecutive within
# each simulation file. Our 50-step rollout
# stays within the first 99-frame sequence.

actual_states = X_test[:ROLLOUT_STEPS + 1]


# --------------------------------
# 7. Calculate rollout errors
# --------------------------------

# Convert normalized errors to original units
error = (
    predicted_states - actual_states
) * scales[None, :, None, None]

print("\n========== ROLLOUT EVALUATION ==========")

channel_names = [
    "Density",
    "Velocity X",
    "Velocity Y"
]

for step in [1, 5, 10, 25, 50]:

    step_error = error[step]

    print(f"\nFrame {step}")

    for channel in range(3):

        channel_mae = np.mean(
            np.abs(step_error[channel])
        )

        print(
            f"{channel_names[channel]} MAE: "
            f"{channel_mae:.6f}"
        )

    overall_mae = np.mean(
        np.abs(step_error)
    )

    print(
        f"Overall MAE: {overall_mae:.6f}"
    )


# Check for numerical instability
print(
    "\nContains NaN:",
    np.isnan(predicted_states).any()
)

print(
    "Contains infinity:",
    np.isinf(predicted_states).any()
)

print(
    "Minimum predicted density:",
    predicted_states[:, 0].min()
)

print(
    "Maximum predicted density:",
    predicted_states[:, 0].max()
)


# Save rollout data
np.savez_compressed(
    "models/rollout_results.npz",
    predicted=predicted_states,
    actual=actual_states,
    scales=scales
)

# --------------------------------
# 8. Convert states back to original units
# --------------------------------

actual_physical = (
    actual_states * scales[None, :, None, None]
)

predicted_physical = (
    predicted_states * scales[None, :, None, None]
)

# Select frames to visualize
selected_steps = [0, 1, 5, 10, 25, 50]

# Common density scale for comparison
density_min = min(
    0.0,
    predicted_physical[:, 0].min()
)

density_max = max(
    actual_physical[:, 0].max(),
    predicted_physical[:, 0].max()
)


# --------------------------------
# 9. Create comparison visualization
# --------------------------------

fig, axes = plt.subplots(
    3, 6,
    figsize=(18, 9)
)

for col, step in enumerate(selected_steps):

    actual_density = actual_physical[step, 0]

    ai_density = predicted_physical[step, 0]

    density_error = np.abs(
        actual_density - ai_density
    )

    # Actual smoke
    axes[0, col].imshow(
        actual_density,
        cmap="gray",
        origin="lower",
        vmin=density_min,
        vmax=density_max
    )

    axes[0, col].set_title(
        f"Actual - Frame {step}"
    )

    # AI smoke
    axes[1, col].imshow(
        ai_density,
        cmap="gray",
        origin="lower",
        vmin=density_min,
        vmax=density_max
    )

    axes[1, col].set_title(
        f"AI - Frame {step}"
    )

    # Error
    axes[2, col].imshow(
        density_error,
        cmap="magma",
        origin="lower"
    )

    axes[2, col].set_title(
        f"Error - Frame {step}"
    )

for ax in axes.flat:
    ax.set_xticks([])
    ax.set_yticks([])

axes[0, 0].set_ylabel("Actual")
axes[1, 0].set_ylabel("AI")
axes[2, 0].set_ylabel("Absolute Error")

plt.suptitle(
    "Autonomous AI Fluid Simulation",
    fontsize=16
)

plt.tight_layout()

plt.savefig(
    "models/autonomous_simulation.png",
    dpi=150
)

plt.show()

