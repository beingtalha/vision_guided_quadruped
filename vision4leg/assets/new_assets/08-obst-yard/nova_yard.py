"""Load this obstacle yard into YOUR PyBullet world, with toggles for training.

    import pybullet as p
    import nova_yard

    p.connect(p.DIRECT)                     # training: no window
    p.setGravity(0, 0, -9.81)
    p.setTimeStep(0.002)
    yard = nova_yard.load(p, decor=False)   # no decoration for fast training
    robot = p.loadURDF("go2.urdf")
    yard.place_robot(robot)                 # on the start pad, feet on the floor, facing +Y
    while True:
        yard.step()                         # obstacles to the current simulation time
        p.stepSimulation()

Toggles (all live, any time):
    yard.set_motion(False / True)     freeze every moving obstacle where it is / resume
    yard.set_decor(False / True)      hide / show the decoration (markings, signs, ...)
    yard.set_rendering(False / True)  GUI only: stop / resume drawing (fast stepping)
    yard.set_shadows(False / True)    GUI only: shadows off / on
    yard.remove("cart_b_fast", ...)   take obstacles out to carve a path; yard.restore(...)
    yard.obstacles(), yard.parts()    names of the moving obstacles / of every part
    yard.place_robot(robot)           stand any robot on the start pad, any joint pose
    yard.handle_keys()                in a GUI loop: M motion, N decoration, R restart

The obstacles follow motion_program.json exactly, at simulation time. Call yard.step()
once before every p.stepSimulation().
"""

import importlib.util
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
START_XY = (0.0, -8.9)   # start pad centre; the course runs along +Y to the goal
GOAL_XY = (0.0, 8.9)


def _launcher():
    spec = importlib.util.spec_from_file_location("nova_yard_launcher", HERE / "run_pybullet.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Yard:
    def __init__(self, p, timestep):
        self.p = p
        self.timestep = timestep
        self.time = 0.0
        self.moving = True
        self._launcher = _launcher()
        self._motion = self._launcher.load_motion(HERE)
        config = json.loads((HERE / "pybullet_scene.json").read_text())
        self._items = {item["name"]: item for item in config["objects"]}
        self._ids = {}          # part name -> body id, for everything currently loaded
        self.start = (*START_XY, float(config.get("spawn", [0, 0, 0.45])[2]))
        self.goal = (*GOAL_XY, 0.0)

    # -- loading --------------------------------------------------------------------
    def _load(self, name):
        item = self._items[name]
        if item.get("body"):
            uid = self._launcher.load_movable(self.p, HERE, item)
        else:
            uid = self._launcher.load_static(self.p, HERE, item)
        self._ids[name] = uid
        return uid

    def _unload(self, name):
        uid = self._ids.pop(name, None)
        if uid is not None:
            self.p.removeBody(uid)

    @property
    def bodies(self):
        """{part name: body id} for the moving parts currently in the world."""
        return {n: i for n, i in self._ids.items() if self._items[n].get("body")}

    @property
    def driven(self):
        return [(i, self._items[n]["body"]) for n, i in self._ids.items()
                if self._items[n].get("body") and self._items[n]["body"].get("drive")]

    def obstacles(self):
        """Names of the moving obstacles."""
        return [n for n, item in self._items.items() if item.get("body")]

    def parts(self):
        """Names of every part (static and moving) that remove() accepts."""
        return list(self._items)

    def decor_parts(self):
        return [n for n, item in self._items.items() if item.get("decor")]

    # -- motion ---------------------------------------------------------------------
    def _pose(self, t, hold):
        p, motion = self.p, self._motion
        for uid, spec in self.driven:
            drive = spec["drive"]
            if spec["motion"] == "kinematic":
                position, yaw = motion.patrol_pose(drive, t)
                p.resetBasePositionAndOrientation(uid, list(position),
                                                  p.getQuaternionFromEuler([0, 0, yaw]))
                continue
            for joint in range(p.getNumJoints(uid)):
                if p.getJointInfo(uid, joint)[2] not in {p.JOINT_REVOLUTE, p.JOINT_PRISMATIC}:
                    continue
                p.resetJointState(uid, joint, targetValue=motion.joint_position(drive, t),
                                  targetVelocity=0.0 if hold else motion.joint_velocity(drive, t))

    def step(self):
        """Pose every obstacle for the yard's clock, then advance the clock (unless frozen)."""
        self._pose(self.time, hold=not self.moving)
        if self.moving:
            self.time += self.timestep

    def reset(self):
        self.time = 0.0
        self._pose(0.0, hold=not self.moving)

    def set_motion(self, on):
        """False freezes every obstacle exactly where it is (held, not falling); True resumes."""
        self.moving = bool(on)

    def toggle_motion(self):
        self.set_motion(not self.moving)
        return self.moving

    # -- what is in the world ---------------------------------------------------------
    def _batch(self):
        """Pause drawing while many bodies are added or removed: in a GUI every single
        change otherwise waits for a redraw, which made the D key take seconds."""
        yard = self

        class Batch:
            def __enter__(self):
                self.draw = yard._gui() and getattr(yard, "_drawing", True)
                if self.draw:
                    yard.p.configureDebugVisualizer(yard.p.COV_ENABLE_RENDERING, 0)

            def __exit__(self, *exc):
                if self.draw:
                    yard.p.configureDebugVisualizer(yard.p.COV_ENABLE_RENDERING, 1)

        return Batch()

    def set_decor(self, on):
        """Show or hide decoration (painted markings, signs, housings...). Never touches
        anything a robot collides with in the obstacle course itself."""
        with self._batch():
            for name in self.decor_parts():
                if on and name not in self._ids:
                    self._load(name)
                elif not on:
                    self._unload(name)

    def remove(self, *names):
        """Take parts out of the world, e.g. obstacles, to carve a path for the robot."""
        for name in names:
            if name not in self._items:
                raise KeyError(f"no part named {name!r}; parts: {', '.join(self.parts())}")
        with self._batch():
            for name in names:
                self._unload(name)

    def restore(self, *names):
        with self._batch():
            for name in names:
                if name not in self._ids:
                    self._load(name)
        self._pose(self.time, hold=not self.moving)

    # -- display ----------------------------------------------------------------------
    def _gui(self):
        return self.p.getConnectionInfo()["connectionMethod"] == self.p.GUI

    def set_rendering(self, on):
        """GUI only. Off skips drawing so stepping runs much faster; the window also stops
        reading keys until it is switched back on from code."""
        self._drawing = bool(on)
        if self._gui():
            self.p.configureDebugVisualizer(self.p.COV_ENABLE_RENDERING, int(bool(on)))

    def set_shadows(self, on):
        if self._gui():
            self.p.configureDebugVisualizer(self.p.COV_ENABLE_SHADOWS, int(bool(on)))

    def handle_keys(self):
        """Keyboard toggles for a GUI loop: M motion, N decoration, R restart. These are
        letters the PyBullet window does not use itself (its d and v already toggle
        sleeping and visual meshes). There is deliberately no key for set_rendering(False):
        while drawing is off the window stops passing keys, so no key could turn it back on."""
        p = self.p
        for key, state in p.getKeyboardEvents().items():
            if not state & p.KEY_WAS_TRIGGERED:
                continue
            if key in (ord("m"), ord("M")):
                print("moving obstacles", "ON" if self.toggle_motion() else "OFF (frozen)")
            elif key in (ord("n"), ord("N")):
                if not self.decor_parts():
                    print("no decoration in this yard (light version)")
                    continue
                show = not all(n in self._ids for n in self.decor_parts())
                self.set_decor(show)
                print("decoration", "ON" if show else "OFF")
            elif key in (ord("r"), ord("R")):
                self.reset()
                print("obstacles restarted from t = 0")

    # -- robot ------------------------------------------------------------------------
    def _floor(self, xy):
        """(body id, height) of the walkable surface at xy; painted markings are not
        surfaces."""
        hit = self.p.rayTest([xy[0], xy[1], 5.0], [xy[0], xy[1], -5.0])[0]
        return (hit[0], hit[3][2]) if hit[0] >= 0 else (-1, 0.0)

    def floor_height(self, xy=START_XY):
        return self._floor(xy)[1]

    def place_robot(self, robot, xy=START_XY, yaw=math.pi / 2, clearance=0.01):
        """Stand a robot on the start pad: its lowest point `clearance` above the floor,
        facing +Y (yaw pi/2 turns a robot whose forward is +X toward the goal). Works for
        any URDF in any joint pose, so no spawn height needs tuning. Call it after you
        set the robot's starting joint angles."""
        p = self.p
        quat = p.getQuaternionFromEuler([0, 0, yaw])
        p.resetBasePositionAndOrientation(robot, [xy[0], xy[1], 10.0], quat)
        floor_id, floor = self._floor(xy)
        lowest = min(p.getAABB(robot, link)[0][2] for link in range(-1, p.getNumJoints(robot)))
        z = 10.0 - lowest + floor + clearance
        p.resetBasePositionAndOrientation(robot, [xy[0], xy[1], z], quat)
        # Bounding boxes carry a collision margin; close the last centimetres on the
        # true distance between the robot's collision shapes and the floor.
        if floor_id >= 0:
            p.performCollisionDetection()
            gaps = [c[8] for c in p.getClosestPoints(robot, floor_id, 0.2)]
            if gaps:
                z += clearance - min(gaps)
                p.resetBasePositionAndOrientation(robot, [xy[0], xy[1], z], quat)
        p.resetBaseVelocity(robot, [0, 0, 0], [0, 0, 0])
        return p.getBasePositionAndOrientation(robot)[0]


def load(p, decor=True, motion=True, remove=(), timestep=None):
    """Build the yard in the connected PyBullet world and return a Yard."""
    if timestep is None:
        timestep = p.getPhysicsEngineParameters()["fixedTimeStep"]
    yard = Yard(p, timestep)
    for name, item in yard._items.items():
        if name in remove or (item.get("decor") and not decor):
            continue
        yard._load(name)
    yard.set_motion(motion)
    yard.reset()
    return yard
