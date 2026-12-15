"""Tests for the mass-spring-damper simulation."""

import csv
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import simulate

BASE_CONFIG = {
    "mass": 2.0,
    "damping": 0.5,
    "stiffness": 8.0,
    "initial_position": 1.0,
    "initial_velocity": 0.0,
    "duration": 5.0,
    "output_step": 0.01,
}


def write_config(tmp_path, changes=None, drop=None):
    config = dict(BASE_CONFIG)
    if changes:
        config.update(changes)
    if drop:
        config.pop(drop)
    path = tmp_path / "input.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    return path


@pytest.mark.parametrize(
    "changes",
    [
        {"mass": 0},
        {"mass": -1},
        {"stiffness": 0},
        {"stiffness": -4},
        {"duration": 0},
        {"duration": -1},
        {"output_step": 0},
        {"output_step": -0.01},
        {"damping": -0.1},
        {"mass": float("nan")},
        {"stiffness": float("inf")},
        {"initial_position": float("-inf")},
        {"initial_velocity": float("nan")},
        {"damping": "0.5"},
        {"mass": True},
    ],
)
def test_invalid_inputs_are_rejected(tmp_path, changes):
    path = write_config(tmp_path, changes=changes)
    with pytest.raises(ValueError):
        simulate.load_config(path)


def test_missing_and_non_object_config_are_rejected(tmp_path):
    path = write_config(tmp_path, drop="mass")
    with pytest.raises(ValueError):
        simulate.load_config(path)

    path.write_text("[1, 2, 3]", encoding="utf-8")
    with pytest.raises(ValueError):
        simulate.load_config(path)


@pytest.mark.parametrize(
    ("duration", "output_step"),
    [
        (1e-10, 1.0),
        (1e-12, 1.0),
        (1e-10, 1e-10),
        (1.0, 1.0),
    ],
)
def test_time_grid_preserves_zero_and_final_duration(duration, output_step):
    times = simulate.build_time_grid(duration, output_step)

    np.testing.assert_array_equal(times, [0.0, duration])


def test_equilibrium_stays_at_rest(tmp_path):
    path = write_config(
        tmp_path,
        changes={"initial_position": 0.0, "initial_velocity": 0.0},
    )
    config = simulate.load_config(path)
    times, positions, velocities = simulate.simulate(config)

    assert len(times) > 0
    assert np.allclose(positions, 0.0, atol=1e-12)
    assert np.allclose(velocities, 0.0, atol=1e-12)


def test_undamped_motion_matches_analytical_solution(tmp_path):
    mass = 2.0
    stiffness = 8.0
    x0 = 0.7
    v0 = -0.3
    duration = 4.0
    path = write_config(
        tmp_path,
        changes={
            "mass": mass,
            "damping": 0.0,
            "stiffness": stiffness,
            "initial_position": x0,
            "initial_velocity": v0,
            "duration": duration,
            "output_step": 0.01,
        },
    )
    config = simulate.load_config(path)
    times, positions, velocities = simulate.simulate(config)

    omega = math.sqrt(stiffness / mass)
    expected_positions = x0 * np.cos(omega * times) + (v0 / omega) * np.sin(omega * times)
    expected_velocities = -x0 * omega * np.sin(omega * times) + v0 * np.cos(omega * times)

    assert np.allclose(positions, expected_positions, atol=1e-7, rtol=1e-7)
    assert np.allclose(velocities, expected_velocities, atol=1e-7, rtol=1e-7)


def test_cli_writes_csv_and_plot(tmp_path):
    input_path = write_config(tmp_path, changes={"duration": 1.0, "output_step": 0.1})
    output_dir = tmp_path / "out"

    subprocess.run(
        [
            sys.executable,
            str(Path(__file__).with_name("simulate.py")),
            "--input",
            str(input_path),
            "--output-dir",
            str(output_dir),
        ],
        check=True,
    )

    csv_path = output_dir / "results.csv"
    plot_path = output_dir / "motion.png"
    assert csv_path.is_file()
    assert plot_path.is_file()
    assert plot_path.stat().st_size > 0

    with open(csv_path, newline="", encoding="utf-8") as file:
        rows = list(csv.reader(file))
    assert rows[0] == ["time", "position", "velocity"]
    assert len(rows) == 12  # header + 11 samples from 0 to 1 inclusive
    assert float(rows[-1][0]) == pytest.approx(1.0)
