# Go2 moving-obstacle yard: WITH MAKEUP (MuJoCo + PyBullet)

A 12 x 20 m test yard for a quadruped such as the Unitree Go2, with 13 obstacles that
really move. Plain flat colours only: no textures, no PBR materials. This is the version
for video. Its 41 decoration parts (painted lane, hazard stripes, zone numbers, signs,
control station, housings...) can be switched off at any time, which leaves exactly the
light yard for training.

Start pad (green): centre (0, -8.9). Goal pad (blue): centre (0, +8.9). The robot
travels along +Y. Units are metres, Z is up, gravity 9.81.

## Run it

PyBullet (`pip install pybullet`):

    python run_pybullet.py                       # window, everything on
    python run_pybullet.py --fast                # training look: no decoration, no shadows
    python run_pybullet.py --no-motion           # obstacles frozen
    python run_pybullet.py --remove cart_b_fast,sweeper_arm   # carve a path
    python run_pybullet.py --robot go2.urdf      # your robot, standing on the start pad
    python run_pybullet.py --list                # names of every part
    python run_pybullet.py --headless            # short check without a window

(play_pybullet.py is the same player under another name.)

Keys in the PyBullet window. Click inside the 3D view first so it has the keyboard:

| Key | Toggle |
|---|---|
| M | moving obstacles on / off. Off freezes every obstacle exactly where it is |
| N | decoration on / off |
| R | restart the obstacles from t = 0 |

PyBullet's own window keys still work and are not used by the yard: w wireframe,
s shadows, g side panels, i pause, o single step, v visual meshes, d sleeping,
a / c / j collision boxes, contacts, frames. Mouse: ctrl + left-drag orbits,
ctrl + middle-drag pans, wheel zooms, plain left-drag pulls an object.

MuJoCo 3.x (`pip install mujoco`):

    python run_mujoco.py                         # viewer, everything on
    python run_mujoco.py --no-motion             # obstacles frozen
    python run_mujoco.py --no-decor              # decoration left out
    python run_mujoco.py --remove cart_b_fast,sweeper_arm
    python run_mujoco.py --headless              # 10 s check without a window

Keys in the MuJoCo viewer: M moving obstacles on / off, R restart them from t = 0,
1 decoration on / off (MuJoCo's own geom-group key).

Run the scripts from this folder. Opening environment.xml in a bare MuJoCo viewer shows
the world standing still: the runners drive the obstacles from motion_program.json.

## Use it in your own PyBullet script (training)

    import pybullet as p
    import nova_yard                          # this folder on your Python path

    p.connect(p.DIRECT)                       # no window while training
    p.setGravity(0, 0, -9.81)
    p.setTimeStep(0.002)
    yard = nova_yard.load(p, decor=False)     # no decoration while training
    robot = p.loadURDF("go2.urdf")
    # set your robot's starting joint angles here, then:
    yard.place_robot(robot)                   # feet 1 cm above the start pad, facing +Y
    while True:
        yard.step()                           # call once before every stepSimulation()
        p.stepSimulation()

Everything can be switched live, at any step:

    yard.set_motion(False)                    # freeze all obstacles; True resumes
    yard.set_decor(True)                      # decoration back for a video
    yard.set_shadows(True)                    # GUI only
    yard.set_rendering(False)                 # GUI only: stop drawing, keep simulating
                                              # (keys pause too until set_rendering(True))
    yard.remove("cart_a_slow", "turnstile_rotor")   # carve a path, nothing else changes
    yard.restore("cart_a_slow")               # put it back, in step with the others
    yard.reset()                              # obstacles back to t = 0 (new episode)
    yard.obstacles(), yard.parts()            # names you can remove
    yard.handle_keys()                        # in a GUI loop: the M / N / R keys

nova_yard.load(p, decor=True, motion=True, remove=(...)) sets the same things at load time.
A frozen obstacle is held exactly in place (it does not fall or coast); resuming
continues the trajectory from where it stopped.

For video: connect with p.GUI, load with decor=True and call yard.set_shadows(True), or
record from p.DIRECT with p.getCameraImage.

## Robot spawn height

The right spawn height depends on the robot model and the joint pose it starts in, so no
single number fits everyone. Measured with Unitree's Go2 URDF (unitree_ros):

| Go2 starting pose | base height that puts the feet on the floor |
|---|---|
| standing, thigh 0.8, calf -1.5 rad | 0.33 |
| standing, thigh 0.9, calf -1.8 rad (MuJoCo Menagerie) | 0.29 |
| legs straight, all joints 0 | 0.44 |

Too high and the robot appears in the air and drops; too low and it starts inside the
floor and is pushed out. Use yard.place_robot(robot), or run_pybullet.py --robot: it
measures your robot in whatever pose it is in and puts its feet 1 cm above the floor at
the start pad, facing the goal. Set the starting joint angles first, then call it.
pybullet_scene.json "spawn" (0, -8.9, 0.35) is only a fallback that is safe for the
standing poses above (legs straight needs 0.46). If the robot stays in the air, check it
is not loaded with useFixedBase=True.

Checked in PyBullet with the Go2 URDF: place_robot starts the feet exactly 1.0 cm above
the floor in both poses and the robot settles on the surface; it never sinks into the
floor. The MuJoCo Menagerie Go2 stands upright at its spawn too.

## Adding a Go2 in MuJoCo

No robot is included. Take `unitree_go2` from MuJoCo Menagerie
(https://github.com/google-deepmind/mujoco_menagerie):

    import math, mujoco, run_mujoco
    yard = mujoco.MjSpec.from_file("environment.xml")
    go2 = mujoco.MjSpec.from_file("mujoco_menagerie/unitree_go2/go2.xml")
    base = go2.body("base")
    base.pos = [0, 0, 0]                      # go2.xml lifts its base 0.445 m; the frame sets the height
    yaw = [math.cos(math.pi / 4), 0, 0, math.sin(math.pi / 4)]      # face +Y
    yard.worldbody.add_frame(pos=[0, -8.9, 0.29], quat=yaw).attach_body(base, "go2_", "")
    model = yard.compile()
    data = mujoco.MjData(model)
    legs = model.jnt_qposadr[model.body("go2_base").jntadr[0]] + 7
    data.qpos[legs:legs + 12] = [0, 0.9, -1.8] * 4    # standing pose (go2.xml keyframe "home")
    mujoco.mj_forward(model, data)
    _, _, driven = run_mujoco.load()          # the obstacle drives; the attach keeps their indices
    while True:
        run_mujoco.apply_motion(data, driven, data.time)
        # your controller writes data.ctrl for the go2_ actuators (torque motors)
        mujoco.mj_step(model, data)

Base height 0.29 with this standing pose puts the feet 2 mm above the floor. Do not
leave base.pos at go2.xml's 0.445: on top of the frame height that starts the robot
45 cm in the air.

To freeze the obstacles here: hold = run_mujoco.freeze(data, driven), then pass
hold=hold to apply_motion with the time you froze at.

## The moving obstacles

From start to goal (names as used by --remove and yard.remove):

| # | Obstacle | Name | Motion |
|---|---|---|---|
| 1 | 4-arm turnstile (arms at ~0.30 m) | turnstile_rotor | spins 0.5 rad/s |
| 2 | Cart A | cart_a_slow | patrols across the lane, 0.4 m/s |
| 3 | Cart B | cart_b_fast | patrols across the lane, 0.7 m/s, opposite phase |
| 4 | Cart C | cart_c_diagonal | patrols diagonally, 0.5 m/s |
| 5 | Forklift | forklift_patrol | loops a 4-waypoint circuit beside the lane, 0.4 m/s |
| 6 | Sweeper arm (2.5 m, ~0.30 m high) | sweeper_arm | spins 0.4 rad/s on a central post |
| 7-8 | Double sliding gate in the cross wall | slide_gate_panel, slide_gate_panel_east | each panel shuttles +/-1 m, 6 s period, opposite phase |
| 9-10 | Twin pendulum blocks on a gantry | pendulum_block, pendulum_block_2 | swing +/-0.8 rad, 4 s period, alternating |
| 11 | Floor sweep bar (~0.12 m high) | floor_sweep_bar | swings +/-0.25 rad, 3.2 s period |
| 12-13 | Flag poles near the goal | flag_pole_west, flag_pole_east | sway gently |

Static parts (walls, cones, boxes, posts...) can be removed the same way; `--list` prints
every name.

## Checked before sending

- MuJoCo, 24 s: every obstacle moves its full range (joint tracking within 0.06 rad /
  1.4 cm) and no moving obstacle touches any wall, floor or other part.
- PyBullet, in a real GUI window and headless: all 13 obstacles move; frozen for 2-3 s
  they drift 0.0 m and all 13 resume; decoration off and on, removing and restoring
  obstacles all work, and real key presses M / N / R in the PyBullet window respond at
  once.
- MuJoCo frozen for 2 s: joints and carts drift 0.0.

## Files

| File | What it is |
|---|---|
| run_pybullet.py, play_pybullet.py | PyBullet player with the toggles (same program) |
| nova_yard.py | load and control the yard from your own PyBullet script |
| run_mujoco.py | MuJoCo player with the toggles |
| environment.xml | MuJoCo scene (MJCF) |
| pybullet_scene.json | PyBullet scene description, robot spawn |
| meshes/ | geometry (OBJ) used by both |
| motion_program.json | every obstacle's exact trajectory |
| nova_motion.py | trajectory functions shared by both engines |
| scene_spec.json, manifest.json | object list and build record |
| preview_overview.jpg, preview_top.jpg, preview_pybullet.png | pictures of the yard |
