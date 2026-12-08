# Vision-guided quadruped locomotion in Nova3D environments

Talha Bin Riaz, University of Stirling

This repository trains vision-guided locomotion policies for the Unitree A1 quadruped in PyBullet, in seven new simulation environments generated with [Nova3D](https://github.com/RareSense/Nova3D) by Rare Sense. It is built on [vision4leg](https://github.com/Mehooz/vision4leg), the code release for LocoTransformer (ICLR 2022) and MMDR (IROS 2022). See [Credits and citation](#credits-and-citation).

![Renders of the environments](media/environments.webp)

## Results

Distance travelled before the episode ends: the robot falls, stops against an obstacle, or reaches the 1,000-step limit. The baseline policy was trained on a simple environment. The second policy was trained in the environment it is tested in.

| Environment | Baseline (m) | Trained in the environment (m) | Ratio |
|---|---:|---:|---:|
| Demolition Yard | 1.034 | 2.028 | 2.0× |
| Go2 Obstacle Yard | 0.508 | 2.799 | 5.5× |
| Warehouse-Bay | 8.539 | 38.805 | 4.5× |
| Wavy Training Pad | 1.089 | 7.308 | 6.7× |
| Narrow Corridor | 0.385 | 1.729 | 4.5× |
| Open-Plan Office | 1.010 | 5.360 | 5.3× |

![Distance travelled in each environment](media/results-distance.png)

## Environments

The scenes are in `vision4leg/assets/new_assets/`. Each folder is a complete export: `pybullet_scene.json` with meshes and heightfields for PyBullet, `environment.xml` for MuJoCo, `scene_spec.json` with the full scene description, and `validation.json` with the checks run at export. Hinged and sliding parts are passive joints with limits, damping and friction. Loose props fall and slide when pushed.

| Preview | Folder | Scene | Static objects | Movable parts |
|---|---|---|---:|---|
| <img src="media/thumb-wavy.png" width="160" alt="Wavy Training Pad"> | `01-wavy-training-pad` | Outdoor pad, 15.2 × 22.8 m, with a regular ground wave (2.2 m long, 100 mm deep) and fine rubble | 227 | 19 loose props |
| <img src="media/thumb-hillside.png" width="160" alt="Hillside with Stream"> | `02-hillside-with-stream` | Hillside rising 7.8 m over about 50 m, with a wading ford and a field gate across the route | 172 | 1 hinge, 28 loose props |
| <img src="media/thumb-demolition.png" width="160" alt="Demolition Yard"> | `03-demolition-yard-rubble` | Demolition yard, 32 × 26 m, with four broken terraces, potholes and rubble | 140 | 98 loose props |
| <img src="media/thumb-tile.png" width="160" alt="Locomotion Curriculum Tile"> | `04-locomotion-curriculum-tile` | 18 × 18 m tile with four terrain bays around a stone start pad | 95 | 1 hinge, 6 loose props |
| <img src="media/thumb-warehouse.png" width="160" alt="Warehouse Bay"> | `05-warehouse-bay` | Warehouse bay, 28 × 18 m, with a dock face, an 8.6° ramp and a roller-shutter door | 433 | 5 hinges, 1 slider, 45 loose props |
| <img src="media/thumb-office.png" width="160" alt="Open-Plan Office"> | `06-open-plan-office` | Office floor, 24 × 16 m, with desks, chairs, glazed meeting rooms and a kitchenette | 145 | 15 hinges, 15 sliders, 37 loose props |
| <img src="media/thumb-corridor.png" width="160" alt="Narrow Corridor"> | `07-narrow-corridor` | Dog-leg service corridor, 1.40 m wide and 30.9 m long, with two blind corners | 106 | 7 hinges, 11 loose props |

## Setup

Developed with Python 3.9 and a CUDA GPU. `pip install -e .` compiles the MPC solver extension, so a C++ compiler is needed. Some versions are pinned in `requirements.txt`, with the reason next to each.

```bash
conda create -n vision4leg python=3.9
conda activate vision4leg
pip install -r requirements.txt
pip install -e .
```

or with **Conda**
```
conda env create -f environment.yaml
```

## Training

Each environment has a visual-MPC config in `config/mpc/locotransformer/` and an RL config in `config/rl/static/locotransformer/`. The MPC configs are recommended (see [Known issues](#known-issues)). The visual-MPC policy outputs forward and turning speeds for an MPC controller. The RL policy outputs joint angles directly. There is no goal position: the goal reward is off (`goal=False` in `vision4leg/envs/env_builder.py`).

```bash
python starter/ppo_locotransformer.py \
  --config config/mpc/locotransformer/narrow-corridor.json \
  --seed 0 \
  --log_dir weights \
  --id narrow_corridor \
  --vec_env_nums 32 \
  --proc_nums 32
```

Batch size, episode length and saving options are set in each config file.

The model has been trained on MPC config, on ThinWide environment and then further trained on Go2 Obstacle Yard for better results. 


## Evaluation

```bash
python starter/locotransformer_diff_env.py \
  --config config/mpc/locotransformer/narrow-corridor.json \
  --log_dir weights \
  --id narrow_corridor \
  --seed 0 \
  --env_name A1MoveGroundMPC \
  --env_seed 1 \
  --video_dir Video \
  --snap_check best
```

The script runs five episodes. It writes a video (the simulator view beside the depth input) and a `.pkl` file with the reward and distance of each episode to `Video/<id>/A1MoveGroundMPC/<seed>/`. Change `--config` to test the policy in another environment, and set `--snap_check` to an episode number to load an earlier checkpoint. `--add_tag` adds a label to the output file names. The policy is loaded on `cuda:0`. The video is written with FFmpeg, which must be installed.

`weights/one4all` contains a policy trained in one of the environments. To evaluate it, use `--log_dir weights --id one4all`.

[`Weights (one4all)`](weights/one4all/A1MoveGroundMPC/0/model) refers to the model trained on the Go2 Obstacle Yard environment, while [`Weights (baseline)`](weights/baseline/A1MoveGroundMPC/0/model) refers to the baseline model trained on the ThinWide environment. The baseline is the snapshot from the end of training, so evaluate it with `--id baseline --snap_check finish`.

## Adding an environment

1. Put the exported scene folder in `vision4leg/assets/new_assets/`.
2. In `vision4leg/envs/utilities/a1_randomizer_ground.py`, add a terrain type with its spawn position and heading, and a loader. The `_generate_...` functions for the existing scenes can be copied.
3. Add the new terrain to `vision4leg/envs/locomotion_gym_env_with_rich_information.py` and `vision4leg/envs/locomotion_gym_mpc_env_with_rich_information.py`, which set the start pose and the camera view.
4. Copy a config such as `config/mpc/locotransformer/narrow-corridor.json`, set `terrain_type` to the new terrain, and pass it with `--config`.

## Known issues

- Use the MPC configs for training. The RL configs also train, but the agent finds a loophole in their termination rule, and a stricter rule lowers performance.
- If an evaluation episode ends as soon as the robot spawns, change `if done:` to `if step == 999:` near the end of `starter/locotransformer_diff_env.py`. This happens in the warehouse bay and the hillside.
- MPC and RL policies are not interchangeable, because their actions differ: velocity commands for MPC, joint angles for RL.

## Credits and citation

The training code, the A1 simulation environments and the real-robot deployment code (`a1_hardware/`, not used here) come from [vision4leg](https://github.com/Mehooz/vision4leg). Its RL code is based on [TorchRL](https://github.com/RchalYang/torchrl), and its environments on Google's [motion_imitation](https://github.com/google-research/motion_imitation). If you use this code, please cite the original papers:

```bibtex
@inproceedings{yang2022learning,
  title     = {Learning Vision-Guided Quadrupedal Locomotion End-to-End with Cross-Modal Transformers},
  author    = {Ruihan Yang and Minghao Zhang and Nicklas Hansen and Huazhe Xu and Xiaolong Wang},
  booktitle = {International Conference on Learning Representations},
  year      = {2022},
  url       = {https://openreview.net/forum?id=nhnJ3oo6AB}
}

@inproceedings{Imai2021VisionGuidedQL,
  title     = {Vision-Guided Quadrupedal Locomotion in the Wild with Multi-Modal Delay Randomization},
  author    = {Chieko Imai and Minghao Zhang and Yuchen Zhang and Marcin Kierebinski and Ruihan Yang and Yuzhe Qin and Xiaolong Wang},
  booktitle = {2022 IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)},
  year      = {2022}
}
```

The environments in `vision4leg/assets/new_assets/` were generated with Nova3D by Rare Sense. If you use them, please cite:

```bibtex
@article{noor2026nova3d,
  title   = {Nova3D: Code-Native Generation of Programmable 3D Assets},
  author  = {Nimra Noor and Muhammad Bilal and Abdullah Hussain and Hassan Baig},
  journal = {arXiv preprint arXiv:2607.22738},
  year    = {2026}
}
```

## Licence

The vision4leg repository has no licence file, and its code is used here as released there. Files derived from motion_imitation keep their Apache 2.0 notices. The libraries in `third_party/` and the A1 robot model in `vision4leg/assets/a1/` keep their own licences.
