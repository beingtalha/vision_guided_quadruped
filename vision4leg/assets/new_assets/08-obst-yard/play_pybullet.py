"""Play the obstacle yard in PyBullet, with toggles.

    python play_pybullet.py                      # window, everything on
    python play_pybullet.py --fast               # training look: no decoration, no shadows
    python play_pybullet.py --no-motion          # obstacles frozen
    python play_pybullet.py --remove cart_b_fast,sweeper_arm   # carve a path
    python play_pybullet.py --headless           # 2 s check without a window
    python play_pybullet.py --list               # names of every part
    python play_pybullet.py --robot go2.urdf     # your robot, standing on the start pad

In the window (click inside the 3D view first so it has the keyboard):
    M  moving obstacles on/off      N  decoration on/off      R  restart the obstacles
PyBullet's own window keys are left alone (w wireframe, s shadows, g panels, i pause,
d sleeping, v visual meshes...), so the yard uses letters PyBullet does not.
"""

import argparse
import time

import pybullet as p

import nova_yard


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--headless", action="store_true", help="no window, 2 s check")
    parser.add_argument("--fast", action="store_true", help="no decoration, no shadows")
    parser.add_argument("--no-motion", action="store_true", help="start with obstacles frozen")
    parser.add_argument("--remove", default="", help="comma-separated parts to leave out")
    parser.add_argument("--list", action="store_true", help="print the names of every part")
    parser.add_argument("--robot", help="URDF to stand on the start pad (feet 1 cm above the floor)")
    args = parser.parse_args()

    p.connect(p.DIRECT if args.headless else p.GUI)
    p.setGravity(0, 0, -9.81)
    p.setTimeStep(0.002)
    p.setRealTimeSimulation(0)
    if not args.headless:
        p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0)
        p.configureDebugVisualizer(p.COV_ENABLE_SHADOWS, 0 if args.fast else 1)
        p.resetDebugVisualizerCamera(17, 35, -40, [0, -1, 0])
    remove = [n for n in args.remove.split(",") if n]
    yard = nova_yard.load(p, decor=not args.fast, motion=not args.no_motion, remove=remove)
    if args.robot:
        robot = p.loadURDF(args.robot, flags=p.URDF_USE_INERTIA_FROM_FILE)
        position = yard.place_robot(robot)
        # Hold the joints where they are, so the robot stands instead of folding up.
        for joint in range(p.getNumJoints(robot)):
            if p.getJointInfo(robot, joint)[2] in {p.JOINT_REVOLUTE, p.JOINT_PRISMATIC}:
                p.setJointMotorControl2(robot, joint, p.POSITION_CONTROL,
                                        targetPosition=p.getJointState(robot, joint)[0])
        print(f"robot placed on the start pad, base at {[round(v, 3) for v in position]}")
    if args.list:
        print("moving obstacles:", ", ".join(yard.obstacles()))
        print("static parts:", ", ".join(n for n in yard.parts() if n not in yard.obstacles()))
    if not args.headless:
        print("keys (click in the 3D view first): M motion on/off, N decoration on/off, "
              "R restart")
    steps = 0
    while p.isConnected() and (not args.headless or steps < 1000):
        if not args.headless:
            yard.handle_keys()
        yard.step()
        p.stepSimulation()
        steps += 1
        if not args.headless:
            time.sleep(0.002)
    print(f"Played {steps} steps: {len(yard.driven)} obstacles driven, motion "
          f"{'on' if yard.moving else 'frozen'}, decoration "
          f"{'off' if args.fast else 'on'}, removed: {', '.join(remove) or 'none'}.")
    if p.isConnected():
        p.disconnect()


if __name__ == "__main__":
    main()
