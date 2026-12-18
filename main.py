from simulation.fluid_solver import FluidSimulator
from simulation.visualization import visualize


# Create simulator
simulator = FluidSimulator(
    width=64,
    height=64
)
simulator.add_smoke(32, 32)
simulator.add_force(32, 32, 0, 1)


simulator.step()
visualize(simulator)

print("Divergence:", simulator.calculate_divergence())

