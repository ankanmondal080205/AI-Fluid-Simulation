
import numpy as np
import matplotlib.pyplot as plt

from matplotlib.animation import FuncAnimation, PillowWriter


# --------------------------------
# 1. Load autonomous simulation
# --------------------------------

data = np.load("models/rollout_results.npz")

predicted = data["predicted"]
actual = data["actual"]
scales = data["scales"]


# --------------------------------
# 2. Convert to original units
# --------------------------------

actual = actual * scales[None, :, None, None]

predicted = predicted * scales[None, :, None, None]


# --------------------------------
# 3. Check data
# --------------------------------

num_frames = min(
    len(actual),
    len(predicted)
)

print("Actual frames:", len(actual))
print("AI frames:", len(predicted))
print("Frames to animate:", num_frames)

print("Grid size:", actual.shape[-2:])


# --------------------------------
# 4. Extract density channels
# --------------------------------

actual_density = actual[:num_frames, 0]

ai_density = predicted[:num_frames, 0]

density_error = np.abs(
    actual_density - ai_density
)


# --------------------------------
# 5. Set common visualization scales
# --------------------------------

density_max = max(
    float(np.max(actual_density)),
    float(np.max(ai_density)),
    1e-6
)

error_max = max(
    float(np.max(density_error)),
    1e-6
)


# --------------------------------
# 6. Create three panels
# --------------------------------

fig, axes = plt.subplots(
    1, 3,
    figsize=(15, 5)
)

fig.suptitle(
    "Traditional Fluid Solver vs AI Fluid Simulation",
    fontsize=15
)

# Traditional solver
image_actual = axes[0].imshow(
    actual_density[0],
    cmap="gray",
    origin="lower",
    vmin=0,
    vmax=density_max
)

axes[0].set_title("Traditional Solver")

# AI simulation
image_ai = axes[1].imshow(
    ai_density[0],
    cmap="gray",
    origin="lower",
    vmin=0,
    vmax=density_max
)

axes[1].set_title("AI Simulation")

# Difference
image_error = axes[2].imshow(
    density_error[0],
    cmap="magma",
    origin="lower",
    vmin=0,
    vmax=error_max
)

axes[2].set_title("Absolute Error")

# Add colorbars
fig.colorbar(
    image_actual,
    ax=axes[0],
    fraction=0.046
)

fig.colorbar(
    image_ai,
    ax=axes[1],
    fraction=0.046
)

fig.colorbar(
    image_error,
    ax=axes[2],
    fraction=0.046
)


# --------------------------------
# 7. Animation update function
# --------------------------------

def update(frame):

    image_actual.set_data(
        actual_density[frame]
    )

    image_ai.set_data(
        ai_density[frame]
    )

    image_error.set_data(
        density_error[frame]
    )

    fig.suptitle(
        f"Fluid Simulation Comparison - Frame {frame}",
        fontsize=15
    )

    return (
        image_actual,
        image_ai,
        image_error
    )


# --------------------------------
# 8. Create animation
# --------------------------------

animation = FuncAnimation(
    fig,
    update,
    frames=range(num_frames),
    interval=100,
    blit=False,
    repeat=True,
    cache_frame_data=False
)

print("Number of frames:", num_frames)

animation.save(
    "models/fluid_comparison.gif",
    writer=PillowWriter(fps=10),
    dpi=100
)

print("Animated GIF saved successfully!")


# --------------------------------
# 9. Save animation
# --------------------------------

animation.save(
    "models/fluid_comparison.gif",
    writer=PillowWriter(fps=10)
)

print("\nAnimation saved successfully!")

plt.tight_layout()

plt.show()

