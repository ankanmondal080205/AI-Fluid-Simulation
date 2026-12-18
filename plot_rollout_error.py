
import numpy as np
import matplotlib.pyplot as plt

data = np.load("models/rollout_results.npz")

predicted = data["predicted"]
actual = data["actual"]
scales = data["scales"]

# Convert to original physical units
predicted = predicted * scales[None, :, None, None]
actual = actual * scales[None, :, None, None]

# Calculate MAE at every frame
errors = np.mean(
    np.abs(predicted - actual),
    axis=(1, 2, 3)
)

plt.figure(figsize=(10, 5))

plt.plot(
    np.arange(len(errors)),
    errors,
    label="AI Prediction Error"
)

plt.xlabel("Simulation Frame")
plt.ylabel("Mean Absolute Error")

plt.title("Autonomous AI Simulation Error Over Time")

plt.legend()
plt.grid(True)

plt.savefig(
    "models/rollout_error.png",
    dpi=150
)

plt.show()

print("Initial error:", errors[1])
print("Final error:", errors[-1])
