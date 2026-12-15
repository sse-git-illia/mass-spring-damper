"""Mass-spring-damper simulation using scipy.integrate.solve_ivp.

Model: m * x'' + c * x' + k * x = 0
State vector: [x, v], where x is displacement from equilibrium.
"""

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # Plot without a GUI / display.

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp

REQUIRED_FIELDS = (
    "mass",
    "damping",
    "stiffness",
    "initial_position",
    "initial_velocity",
    "duration",
    "output_step",
)


def load_config(path):
    """Load and validate a JSON configuration file."""
    with open(path, "r", encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, dict):
        raise ValueError("Input JSON must be an object.")

    missing = [name for name in REQUIRED_FIELDS if name not in data]
    if missing:
        raise ValueError(f"Missing required field(s): {', '.join(missing)}")

    config = {}
    for name in REQUIRED_FIELDS:
        value = data[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"Field '{name}' must be a number.")
        if not math.isfinite(value):
            raise ValueError(f"Field '{name}' must be finite.")
        config[name] = float(value)

    for name in ("mass", "stiffness", "duration", "output_step"):
        if config[name] <= 0:
            raise ValueError(f"Field '{name}' must be positive.")
    if config["damping"] < 0:
        raise ValueError("Field 'damping' must be nonnegative.")

    return config


def build_time_grid(duration, output_step):
    """Return sample times from 0 to duration (inclusive) spaced by output_step."""
    times = np.arange(0.0, duration, output_step)
    if times.size == 0:
        return np.array([0.0, duration])
    if times.size == 1 or duration - times[-1] > 1e-9 * max(1.0, duration):
        times = np.append(times, duration)
    else:
        times[-1] = duration
    return times


def simulate(config):
    """Solve the ODE system and return time, position, velocity arrays."""
    mass = config["mass"]
    damping = config["damping"]
    stiffness = config["stiffness"]

    def derivatives(_time, state):
        position, velocity = state
        acceleration = -(damping * velocity + stiffness * position) / mass
        return [velocity, acceleration]

    times = build_time_grid(config["duration"], config["output_step"])
    initial_state = [config["initial_position"], config["initial_velocity"]]

    solution = solve_ivp(
        derivatives,
        (0.0, config["duration"]),
        initial_state,
        t_eval=times,
        method="RK45",
        rtol=1e-9,
        atol=1e-12,
    )
    if not solution.success:
        raise RuntimeError(f"ODE solver failed: {solution.message}")

    return solution.t, solution.y[0], solution.y[1]


def write_csv(path, times, positions, velocities):
    """Write time, position, velocity columns to a CSV file."""
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["time", "position", "velocity"])
        for time, position, velocity in zip(times, positions, velocities):
            writer.writerow([f"{time:.10g}", f"{position:.10g}", f"{velocity:.10g}"])


def write_plot(path, times, positions, velocities):
    """Save a plot of position and velocity versus time."""
    figure, axis = plt.subplots(figsize=(8, 4.5))
    axis.plot(times, positions, label="position x(t) [m]")
    axis.plot(times, velocities, label="velocity v(t) [m/s]")
    axis.set_xlabel("time [s]")
    axis.set_ylabel("response")
    axis.set_title("Mass-spring-damper response")
    axis.grid(True, alpha=0.3)
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=120)
    plt.close(figure)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Simulate a mass-spring-damper system.")
    parser.add_argument("--input", required=True, help="Path to input JSON file.")
    parser.add_argument("--output-dir", required=True, help="Directory for results.csv and motion.png.")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    try:
        config = load_config(args.input)
    except (OSError, json.JSONDecodeError, ValueError) as error:
        raise SystemExit(f"Input error: {error}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    times, positions, velocities = simulate(config)
    write_csv(output_dir / "results.csv", times, positions, velocities)
    write_plot(output_dir / "motion.png", times, positions, velocities)
    print(f"Wrote {output_dir / 'results.csv'} and {output_dir / 'motion.png'}")


if __name__ == "__main__":
    main()
