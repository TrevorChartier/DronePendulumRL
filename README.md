# DronePendulumRL

The three dynamics MLPs live in [models](models/). The four MPC implementations are
[random shooting](planners/RandomShooting/), [beam search](planners/BeamSearch/),
[CEM](planners/CEM/), and [MPPI](planners/MPPI/). Shared evaluation code and results
live in [planners](planners/).

[Point and figure-eight evaluation (PDF)](Planner_Evaluation.pdf) compares all twelve model/planner combinations.
To rerun with the saved point-tuned settings and rebuild the report from the repository root:

```bash
PYTHONPATH=.:src python -m planners.evaluate_combined
python -m planners.report_combined
```

This is Percy's work on MBRL.
This branch is implementation in 3D space MBRL, similar to hw4.

# Work Plan
1. Implement Mujoco Simulation (drone, pendulum, environment with no obstacles). Assume the drone has a low-level controller which takes in the following inputs:
T: collective thrust (scalar)
p: desired roll rate (scalar)
q: desired pitch rate (scalar)
r: desired yaw rate (scalar)

For simplicity, assume that the drone reacts instantaneously for now (i.e. given a setpoint, it is reached immediately at the next tick in the simulation.)

To test the simulation, have the following scenario:
-Let the drone take on a random thrust, roll, pitch, and yaw (fixed throughout the simulation) and let it run with those values; do not fix the seed, just use a random one every time

Run the obstacle-free Starling 2 Max demo from the repository root:

```bash
python -m pip install -r requirements.txt
PYTHONPATH=src python scripts/run_ideal_rate.py
```

The MuJoCo viewer opens by default and runs for 60 simulated seconds.
`--duration 5` to change the run length.

Use `--backforth` to fly above the floor along the pendulum's swing plane.
Each round trip takes 3.6 seconds.

```bash
PYTHONPATH=src python scripts/run_ideal_rate.py --backforth
```

2. Define state and action variables:

State Variables: pos [roll, pitch, yaw, theta1, theta2], vel [vx, vy, vz, p, q, r, omega1, omega2]
Note: theta and omegas refer to the double pendulum joint angles and angular velocities
Note: p,q, and r are the angular velocities of roll, pitch, and yaw

To start, let the policy know the pendulum angles and velocities. Lets call this "Simple Model".
Later on, try removing the pendulum angles/velocities and replacing it with a k-length history instead of the other variables. Lets call this "Advanced Model".
The advanced model shouldn't need accelerations because with a k-length history, the difference in velocities is the acceleration.

Action Variables: thrust (collective), p_des, q_des, r_des

3. Define the bounds of the variables in training randomization

Drone
>Position: Start at 5m above the floor; x=[-1,1], y=[-1,1]; the drone should never collide with the floor
>Angular Position: [-30,30] degrees in roll and pitch; full [0,360] in yaw, encode yaw as cos(yaw) and sin(yaw) to avoid discontinuity when the angles circle back from 359 to 0; uniformly sampled
>Velocities: [-1,1] m/s for vx, vy, and vz; uniformly sampled

Pendulum
>Position: [-50,50] degrees from vertical for theta1 relative to the drone, where 0 is straight down from the drone; [-120,120] relative to theta1 for theta2; uniformly sampled
>Angular Velocities: [-60,60] degrees/s for omega1, omega2; uniformly sampled

Actions
>Collective Thrust: [0,15] newtons; uniformly sampled
>Desired Body Rates: [-100,100] degrees/s for p and q, and [-60,60] degrees/s for r; uniformly sampled

Control Interval
>Let's start with 0.1s for now (~10Hz control seems reasonable for random shooting?)

Pendulum Parameters:
>Link 1 Length: 100mm
>Link 2 Length: 75mm
>Link 1 assembly mass: 164.6g
>Link 2 assembly mass: 67g
>Drone mass: 600g

The MuJoCo scenes share the CAD meshes, joint geometry, and inertial properties from
`urdf/drone_pendulum_description`.

Note: gravity always 9.81 downwards; air resistance enabled

4. Train prediction model s' (s,a) on randomly generated poses
See AdvancedModel (s, a) -> (s') where s does not observe pendulum,
AdvancedModel2 (s, a) -> (s') where s does not observe pendulum but s' makes a prediction about pendulum, and
SimpleModel (s,a) -> (s') where the pendulum is observed.

To regenerate bounded trajectories and retrain all three MLPs, run:

```bash
PYTHONPATH=.:src python -m models.SimpleModel.generate_prefixes
python -m models.SimpleModel.train_prefixes
```

The generator checks every physics tick against twice the starting magnitudes. It saves completed 0.1 s transitions up to the first violation, excluding the command and endpoint of the interrupted interval. Each prefix stays in one dataset split. At the start of an episode the history models repeat the reset observation and use zero for unavailable past commands. All three models train on normalized one-step prediction error. AdvancedModel2 uses ten observations as input and predicts the next encoded drone and pendulum state. Validation at one step selects the checkpoint. Each model writes its checkpoint and per-horizon held-out errors to its own `runs/prefixes/` directory.

5. Define a reward function.
General Ideas:
>Penalize the state; want to zero out all states (s^T Q s)
>Penalize control effort; want to reduce the effort exerted by the drone to some extent (a^T R a)
>Penalize large changes in control effort; make it smooth (da^T T da)
>Penalize displacement in x y z (p^T U p)
>Have two scaling parameters: one to normalize based on the range of that state/action variable, another as a relative weight.

Hyperparameters: gamma [0.9,1.0], nSampled [100,10000], horizonLength[1,20], weight matrices Q, R, T, U
Other variables: which prediction model to use
Fixed: Action sampling range


See [Planner](planners/RandomShooting/README.md) for the state, effort, slew, and displacement costs used by random-shooting MPC, plus viewer and SimpleModel evaluation commands.

Individual mutation MPC samples 512 bounded command sequences. At each replan, one candidate starts with the unexecuted commands of the previous winner and ends with freshly sampled commands. Each of 16 elites generates eight children per cycle. Every child receives independent Gaussian noise scaled to 0.15 times each action's half-range and is clipped to the action bounds. The next cycle retains the lowest-cost parents and children. With 128 cycles, one decision scores 16,896 trajectories.

The mutation viewer defaults to AdvancedModel, a horizon of ten commands, and execution of the first three commands (0.3 s). Pass a count to `--execution`, or use `first`, `half`, or `full`.

```bash
PYTHONPATH=.:src python -m planners.RandomShooting.visualize --planner mutation --model advanced --horizon 10 --execution 3 --cycles 128
```

The evaluation runs the point-hold cases from `origin/startingConfigs` and the seeded point-hold and figure-eight trials with the same planner settings.

```bash
PYTHONPATH=.:src python -m planners.IndividualMutation.evaluate_execution
```

The AdvancedModel2 settling comparison tunes CEM and individual mutation with either direct velocity penalties or mount-relative pendulum swing energy plus joint-angle penalties. Each setting uses a ten-command horizon and executes three commands. The sweep selects each group's lowest mean settling time on ten separate starts, assigning eight seconds to misses. It then evaluates the winners on all 200 `startingConfigs` cases.

```bash
PYTHONPATH=.:src python -m planners.evaluate_settling
PYTHONPATH=.:src python -m planners.evaluate_settling --view cem_energy_angle --seed 0
```

The other viewer choices are `cem_velocity`, `mutation_velocity`, and `mutation_energy_angle`. Each loads that group's selected configuration from the sweep.


6. Check that we aren't going out of domain after training on random dataset, otherwise we are going to have to train based on actions chosen by model like in homework 4

7. Run the policy and see how well it works

Evaluation Criteria:
For point mode, "settling" is defined as:
-Position error in x, y, AND z all under 0.1m
-Attitude tilts: pitch and roll < 5 degs
-Pendulum angles theta1 and theta2: < 5 degs
*Tune hyperparameters to minimize settling time.

For Tracking
-RMSE
*Tune hyperparameters to minimize RMSE.



