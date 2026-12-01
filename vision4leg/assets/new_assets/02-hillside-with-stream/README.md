# Nova environment-only package

Extract the entire ZIP. No robot is included.

- mujoco: environment.xml
- pybullet: run_pybullet.py

Open USD in Isaac Sim, XML in MuJoCo, SDF in Gazebo. For PyBullet install pybullet and run python run_pybullet.py. Follow only your selected target.
No simulation was run and no replay or robot controller is included. MuJoCo receives a native model-load check only; other runtimes are untested. Movable bodies: 1 hinge(s), 0 slider(s), 28 free prop(s); 172 static objects. Hinges/sliders are passive joints to the world with limits, damping and friction; free props fall, slide and can be picked up. No latches, closers or driven joints. Robot clearance, controllers and training are not validated. Read scene_spec.json and validation.json for exact checks.
