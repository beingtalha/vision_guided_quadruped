"""Play this environment, with its prescribed motion, in MuJoCo.

    pip install mujoco
    python run_mujoco.py                       # viewer, obstacles moving
    python run_mujoco.py --no-motion           # obstacles frozen
    python run_mujoco.py --no-decor            # training: decoration left out (with_makeup)
    python run_mujoco.py --remove cart_b_fast,sweeper_arm   # carve a path
    python run_mujoco.py --headless            # bounded check, prints a summary

In the viewer:  M  moving obstacles on/off (frozen in place)    R  restart from t = 0
                1  decoration on/off (MuJoCo's own geom-group key; with_makeup only)

Opening environment.xml in a bare MuJoCo viewer shows a STATIC world: nothing there
evaluates the motion program. This runner is that evaluator - the same trajectory
functions (nova_motion.py) the PyBullet runner uses, at simulation time.
"""

import argparse
import json
import time
from pathlib import Path

import mujoco
import nova_motion

HERE = Path(__file__).resolve().parent
TIMESTEP = 0.002


def scene_parts():
    """[(part name, MJCF name key object_NNNN, is decoration)] from the shared scene."""
    scene = json.loads((HERE / "pybullet_scene.json").read_text())
    return [(o["name"], Path(o["mesh"]).stem, bool(o.get("decor"))) for o in scene["objects"]]


def load(remove=(), decor=True):
    model = mujoco.MjModel.from_xml_path(str(HERE / "environment.xml"))
    parts = scene_parts()
    keys = {name: key for name, key, _ in parts}
    gone = set() if decor else {key for _, key, is_decor in parts if is_decor}
    for name in remove:
        if name not in keys:
            raise SystemExit(f"no part named {name!r}; parts: {', '.join(sorted(keys))}")
        gone.add(keys[name])
    # A removed part stays in the file but stops colliding and is not drawn.
    for g in range(model.ngeom):
        geom = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
        body = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, model.geom_bodyid[g]) or ""
        if any(geom == k or geom.startswith(k + "_") or body == k + "_body" for k in gone):
            model.geom_contype[g] = model.geom_conaffinity[g] = 0
            model.geom_rgba[g][3] = 0.0
    data = mujoco.MjData(model)
    driven = []
    program_path = HERE / "motion_program.json"
    if program_path.is_file():
        for body in json.loads(program_path.read_text())["bodies"]:
            names = body["mujoco"]
            if names["body"].removesuffix("_body") in gone:
                continue
            if names.get("mocap"):
                body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, names["body"])
                if body_id >= 0 and model.body_mocapid[body_id] >= 0:
                    driven.append(("mocap", int(model.body_mocapid[body_id]), body["drive"]))
            elif names.get("actuator"):
                actuator = mujoco.mj_name2id(
                    model, mujoco.mjtObj.mjOBJ_ACTUATOR, names["actuator"]
                )
                if actuator >= 0:
                    joint = model.actuator_trnid[actuator][0]
                    driven.append(("ctrl", actuator, body["drive"],
                                   (int(model.jnt_qposadr[joint]), int(model.jnt_dofadr[joint]))))
    return model, data, driven


def freeze(data, driven):
    """The joint angles to hold every driven obstacle at while motion is off."""
    return {entry[3]: float(data.qpos[entry[3][0]]) for entry in driven if entry[0] == "ctrl"}


def apply_motion(data, driven, t, hold=None):
    """Prescribed drives at time t: actuator targets for joints, poses for mocap.
    With `hold` (from freeze()) every obstacle stays exactly where it was: carts at
    their pose for t, joints pinned at the held angle with zero velocity."""
    for mode, index, drive, *joint in driven:
        if mode == "mocap":
            position, yaw = nova_motion.patrol_pose(drive, t)
            data.mocap_pos[index] = list(position)
            data.mocap_quat[index] = nova_motion.yaw_quaternion_wxyz(yaw)
        elif hold is not None:
            (qpos, dof), = joint
            data.qpos[qpos] = hold[(qpos, dof)]
            data.qvel[dof] = 0.0
            data.ctrl[index] = 0.0 if drive["kind"] == "spin" else hold[(qpos, dof)]
        elif drive["kind"] == "spin":
            data.ctrl[index] = drive["rate_rad_s"]
        else:
            data.ctrl[index] = nova_motion.joint_position(drive, t)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--seconds", type=float, default=10.0,
                        help="headless duration (default 10)")
    parser.add_argument("--no-motion", action="store_true", help="start with obstacles frozen")
    parser.add_argument("--remove", default="", help="comma-separated parts to leave out")
    parser.add_argument("--no-decor", action="store_true", help="leave the decoration out")
    args = parser.parse_args()
    model, data, driven = load([n for n in args.remove.split(",") if n], decor=not args.no_decor)
    state = {"moving": not args.no_motion, "clock": 0.0, "hold": None}
    if not state["moving"]:
        apply_motion(data, driven, 0.0)
        mujoco.mj_forward(model, data)
        state["hold"] = freeze(data, driven)

    def advance():
        apply_motion(data, driven, state["clock"], hold=state["hold"])
        mujoco.mj_step(model, data)
        if state["moving"]:
            state["clock"] += TIMESTEP

    if args.headless:
        steps = max(1, int(args.seconds / TIMESTEP))
        for _ in range(steps):
            advance()
        print(
            f"Passive MuJoCo playback finished after {steps} steps with "
            f"{len(driven)} driven bodies, motion {'on' if state['moving'] else 'frozen'}. "
            "No controller or policy was run."
        )
        return
    import mujoco.viewer as mujoco_viewer

    def key(keycode):
        if keycode in (ord("M"), ord("m")):
            state["moving"] = not state["moving"]
            state["hold"] = None if state["moving"] else freeze(data, driven)
            state["pressed_m"] = True
            print("moving obstacles", "ON" if state["moving"] else "OFF (frozen)")
        elif keycode in (ord("R"), ord("r")):
            state["clock"] = 0.0
            print("obstacles restarted from t = 0")

    print("keys: M motion on/off, R restart, 1 decoration on/off")
    with mujoco_viewer.launch_passive(model, data, key_callback=key) as viewer:
        # Physics is paced to the wall clock; the obstacles follow the yard's own clock,
        # which stops while they are frozen.
        # M is also the viewer's own centre-of-mass shortcut; keep that display as it was.
        com = int(viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_COM])
        start = time.monotonic()
        while viewer.is_running():
            if state.pop("pressed_m", False):
                with viewer.lock():
                    viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_COM] = com
            target = time.monotonic() - start
            budget = time.monotonic() + 0.05
            while data.time < target and time.monotonic() < budget:
                advance()
            if data.time < target:
                start += target - data.time
            viewer.sync()
            ahead = data.time - (time.monotonic() - start)
            if ahead > 0:
                time.sleep(ahead)


if __name__ == "__main__":
    main()
