
import numpy as np
from pathlib import Path

from simulation.fluid_solver import FluidSimulator


# --------------------------------
# 1. Dataset configuration
# --------------------------------

NUM_SIMULATIONS = 10
FRAMES_PER_SIMULATION = 100

OUTPUT_DIR = Path("dataset/raw")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

rng = np.random.default_rng(42)


# --------------------------------
# 2. Generate multiple simulations
# --------------------------------

for simulation_id in range(NUM_SIMULATIONS):

    print(f"Starting simulation {simulation_id + 1}")

    # Create a fresh simulator
    simulator = FluidSimulator(64, 64)

    # Random initial smoke position
    center_x = rng.integers(15, 49)
    center_y = rng.integers(15, 49)

    # Introduce a small smoke region
    for y in range(center_y - 2, center_y + 3):

        for x in range(center_x - 2, center_x + 3):

            simulator.add_smoke(x, y, 0.2)

    # Initial random stirring
    force_x = rng.uniform(-0.05, 0.05)
    force_y = rng.uniform(-0.05, 0.05)

    simulator.add_force(
        center_x,
        center_y,
        force_x,
        force_y
    )

    # Store frames from this simulation
    frames = []

    # --------------------------------
    # 3. Run the fluid simulation
    # --------------------------------

    for frame in range(FRAMES_PER_SIMULATION):

        # Randomly stir the fluid
        # Continuously inject smoke
        for y in range(center_y - 2, center_y + 3):

            for x in range(center_x - 2, center_x + 3):

                simulator.add_smoke(x, y, 0.03)

                simulator.add_force(
                    x, y,
                    rng.uniform(-0.02, 0.02),
                    0.04
                )

        # Additional random stirring
        if frame % 5 == 0:

            x = rng.integers(10, 54)
            y = rng.integers(10, 54)

            simulator.add_force(
                x, y,
                rng.uniform(-0.05, 0.05),
                rng.uniform(-0.05, 0.05)
            )

        # Update the physics simulation
        simulator.step(dt=0.1)

        # Capture the current fluid state
        state = simulator.get_state()

        frames.append(state)

    # --------------------------------
    # 4. Save the simulation
    # --------------------------------

    frames = np.stack(frames)

    filename = OUTPUT_DIR / (
        f"simulation_{simulation_id:03d}.npy"
    )

    np.save(filename, frames)

    print(
        f"Saved: {filename} | "
        f"Shape: {frames.shape}"
    )


print("DATASET GENERATION COMPLETE!")
