# Mass-Spring-Damper Simulation

Small Python simulation of the damped harmonic oscillator

```text
m * x'' + c * x' + k * x = 0
```

where `x` is displacement from equilibrium. The ODE is integrated with
`scipy.integrate.solve_ivp`.

## Input and units

The input is a JSON object with SI units:

| Field | Meaning | Unit | Constraint |
|---|---|---|---|
| `mass` | Mass `m` | kg | positive |
| `damping` | Damping coefficient `c` | N·s/m | nonnegative |
| `stiffness` | Spring stiffness `k` | N/m | positive |
| `initial_position` | Initial displacement `x(0)` | m | finite |
| `initial_velocity` | Initial velocity `x'(0)` | m/s | finite |
| `duration` | Simulation duration | s | positive |
| `output_step` | Time between output samples | s | positive |

All values must be finite numbers. See `input.json` for a sample.

Outputs written to `--output-dir`:

- `results.csv` — columns `time` (s), `position` (m), `velocity` (m/s)
- `motion.png` — position and velocity versus time (headless Agg backend)

## Local commands (Windows CMD)

```cmd
py -m pip install -r requirements.txt
py simulate.py --input input.json --output-dir output
py -m pytest
```

## Docker commands (Windows CMD)

Build the image:

```cmd
docker build -t mass-spring-damper .
```

Run the sample and save outputs to `.\output` on the host by mounting the
current directory at `/data`:

```cmd
docker run --rm -v "%cd%:/data" mass-spring-damper --input /data/input.json --output-dir /data/output
```

To use another input file, place it in a host directory and mount that
directory:

```cmd
docker run --rm -v "C:\path\to\data:/data" mass-spring-damper --input /data/my_input.json --output-dir /data/output
```
