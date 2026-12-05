# Toolkit for Vision-Guided Quadrupedal Locomotion Research (Pybullet)

## Setup

It is assumed that you have access to a GPU with CUDA >=9.2 support. All dependencies can then be installed with the following commands:
Use Python 3.9
```
pip install -e .
pip install -r requirements.txt
```

or with **Conda**
```
conda env create -f environment.yml
```

## Configuration for enviornments

#### RL training
We use config files in folder `config` to configure the parameters of training and environment.
In `config/rl/`, there are three types of config files:
- `static`: Train in basic plane ground or uneven terrain with static obstacles.

In each folder, we have subfolders for different algorithms:
- `naive_baseline`: Train a naive baseline policy. No frame-extraction, no delay randomization.
- `frame_extract4`: Train a policy with frame-extraction (k=4 in the MMDR paper). No delay randomization.
- `frame_extract4_fixed_delay`: Train a policy with frame-extraction (k=4 in the MMDR paper) and fixed delay in all episodes.
- `frame_extract4_random_delay`: Train a policy with frame-extraction (k=4 in the MMDR paper) and random delay in each episodes.
- `locotransformer`: Train a LocoTransformer policy.
- `locotransformer_random_delay`: Train a LocoTransformer policy with random delay in each episodes.

**All new environment configs are all in `static/locotransformer/`**

Batch size , Episode Length and Save History details can be found in respective config files.

#### Visual-MPC Training
While RL can navigate from proprioception and vision by outputing the joint angles directly, we also provide a visual-MPC training to output the control command (linear and angular velocity). 

To reproduce, we use the following config folders:
- `mpc`: Train a visual-MPC policy with both proprioception and vision as input.
- `mpc_vision_only`: Train a visual-MPC policy with only vision as input.

**All new environment configs are all in `locotransformer/`**

Batch size , Episode Length and Save History details can be found in respective config files.

## Training & Evaluation

The `starter` directory contains training and evaluation scripts for all the included algorithms. The `config` directory contains training configuration files for all the experiments. You can use the python scripts, e.g. for training call. For just inference the best saved model provided has an id `one4all`.

```
python starter/ppo_locotransformer.py \
  --config config/mpc/locotransformer/narrow-corridor.json \
  --seed 0 \
  --log_dir weights \
  --id My_First_Training_on_NarrowCorridor \
  --vec_env_nums=32 \ 
  --proc_nums=32 \
```

to run PPO+LocoTransformer on the environment, **trained on**. And you can use

```
python starter/locotransformer_diff_env.py \
  --seed 0 \
  --config config/mpc/locotransformer/narrow-corridor.json \
  --save_dir Video/ \
  --video_dir Video \
  --log_dir weights \
  --id My_First_training_on_NarrowCorridor \
  --add_tag {You_can_use_your_own_tag_here_for_identifying_the_video} \
  --env_name A1MoveGroundMPC
  --env_seed 1 \
  --snap_check best
```
to test the trained model on the same environment. Arguments like `config, save_dir video_dir, add_tag and snap_check` can be skipped. 
If you want to check the same policy on different env change the config directory. If you have trained your own model and want to load model from different episode change best to episode_number.

## Adding New Environments
Save new environments in `vision4leg/assets/new_assets/`.

To make code adjust to new environment add changes like I did in the following files:
`vision4leg/envs/utilities/a1_randomizer_ground.py` add new environment and its spawn location and orientation. Follow the same format.

Similarly to view the simulation when inferencing the model, add env to change the camera view in these files:
`vision4leg/envs/locomotion_gym_env_with_rich_information.py`
`vision4leg/envs/locomotion_gym_mpc_env_with_rich_information.py`

Finally create a new `.json` file with the same name as that of env in MPC or RL config and call that.


## Results

Vision-Based Obstacle Avoidance – Results
All distances are measured in meters (m).

Model trained on the Environment refers to model trained on 'Go2 Obstacle Yard', while Baseline model refers to model trained on 'ThinWide'. 

[`Weights[weights/one4all/A1MoveGroundMPC/0/model]`](weights/one4all/A1MoveGroundMPC/0/model) refers to the model trained on the Go2 Obstacle Yard environment, while [`Weights[weights/baseline/A1MoveGroundMPC/0/model]`](weights/baseline/A1MoveGroundMPC/0/model) refers to the baseline model trained on the ThinWide environment.


**1. Demolition Yard**

Baseline Model Trained on Simple Environment: **1.0342 m**

Model Trained on the Environment: **2.0279 m**

**2. Go2 Obstacle Yard**


Baseline Model Trained on Simple Environment: **0.508 m**

Model Trained on the Environment: **2.799 m**

**3. Warehouse Bay**

Baseline Model Trained on Simple Environment: **8.539 m**

Model Trained on the Environment: **38.805 m**

**4. Wavy Training Pad**

Baseline Model Trained on Simple Environment: **1.089 m**

Model Trained on the Environment: **7.308 m**

**5. Narrow Corridor**

Baseline Model Trained on Simple Environment: **0.385 m**

Model Trained on the Environment: **1.729 m**

**6. Open Office Plan**

Baseline Model Trained on Simple Environment: **1.010 m**

Model Trained on the Environment: **5.360 m**

![Results](results.jpeg)

## Some Known Issues

For training try to use `MPC` config. `RL` config needs termination criteria adjustment. Both configuration trainings work but agent find a loophole in `RL` config. Making criteria strict would lead to poor performance.

If env terminates as soon as robot spawns on inference. Change the condition in the last few lines of:
`starter/locotransformer_diff_env.py` from `if done:` -> `if step==999:`.

MPC and RL config agents can not be used interchangably due to different implementation logic.