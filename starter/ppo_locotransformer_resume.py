import argparse
import faulthandler
faulthandler.enable()
import os
import time
import sys
import os.path as osp
import numpy as np
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from vision4leg.get_env import get_subprocvec_env, get_vec_env
from torchrl.env import get_vec_env
import random
import gym
from torchrl.collector.on_policy import VecOnPolicyCollector
from torchrl.algo import PPO, VMPO
import torchrl.networks as networks
import torchrl.policies as policies
from torchrl.utils import Logger
from torchrl.replay_buffers.on_policy import OnPolicyReplayBuffer
from torchrl.utils import get_params
from torchrl.utils import get_args
import torch

# ==============================================================================
# CUSTOM ARGUMENT INTERCEPTION
# ==============================================================================
# We parse --resume ourselves and remove it from sys.argv so torchrl's get_args doesn't crash
custom_parser = argparse.ArgumentParser(add_help=False)
custom_parser.add_argument('--resume', type=str, default=None, help='Path to model to resume from')
custom_args, remaining_argv = custom_parser.parse_known_args()

# Overwrite sys.argv for torchrl
sys.argv = [sys.argv[0]] + remaining_argv

args = get_args()
params = get_params(args.config)

# ==============================================================================
# STRICT DETERMINISM FUNCTION
# ==============================================================================
def set_all_seeds(seed=0):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# If resuming, we offset the seed so the environment doesn't repeat epoch 0's exact randomness.
# If starting fresh, we use the standard seed.
current_seed = args.seed if custom_args.resume is None else args.seed + 10000
set_all_seeds(current_seed)
# ==============================================================================


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())

def count_trainable_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def experiment(args):

    device = torch.device(
        "cuda:{}".format(args.device) if args.cuda else "cpu")
    
    params["env"]["env_build"]["enable_rendering"] = False
    params["net"]["transformer_params"] = [[1, 256] for _ in range(2)]
    
    # Note: Keep Domain Randomization ON for training to learn robust policies!
    
    env = get_subprocvec_env(
        params["env_name"],
        params["env"],
        args.vec_env_nums,
        args.proc_nums
    )
    eval_env = get_subprocvec_env(
        params["env_name"],
        params["env"],
        max(2, args.vec_env_nums),
        max(2, args.proc_nums),
    )

    if hasattr(env, "_obs_normalizer"):
        eval_env._obs_normalizer = env._obs_normalizer

    # ==========================================================================
    # 2. VECTORIZED ENVIRONMENT SEEDING
    # Ensure each parallel worker gets a UNIQUE but DETERMINISTIC seed.
    # Worker 0 gets seed, Worker 1 gets seed+1, Worker 2 gets seed+2, etc.
    # ==========================================================================
    env_seeds = [args.seed + i for i in range(args.vec_env_nums)]
    eval_env_seeds = [args.seed + 1000 + i for i in range(max(2, args.vec_env_nums))]
    
    # Most Gym Vectorized wrappers support passing a list of seeds
    try:
        env.seed(env_seeds)
        eval_env.seed(eval_env_seeds)
    except:
        # Fallback if the wrapper only accepts a single int (it usually distributes seed+i internally)
        env.seed(args.seed)
        eval_env.seed(args.seed + 1000)

    buffer_param = params['replay_buffer']

    experiment_name = os.path.split(
        os.path.splitext(args.config)[0])[-1] if args.id is None \
        else args.id
    logger = Logger(
        experiment_name, params['env_name'],
        args.seed, params, args.log_dir, args.overwrite)
    params['general_setting']['env'] = env

    replay_buffer = OnPolicyReplayBuffer(
        env_nums=args.vec_env_nums,
        max_replay_buffer_size=int(buffer_param['size']),
        time_limit_filter=buffer_param['time_limit_filter']
    )
    params['general_setting']['replay_buffer'] = replay_buffer

    params['general_setting']['logger'] = logger
    params['general_setting']['device'] = device

    params['net']['base_type'] = networks.MLPBase

    # Networks will now be deterministically initialized because set_all_seeds() 
    # was called at the top of the script
    encoder = networks.LocoTransformerEncoder(
        in_channels=env.image_channels,
        state_input_dim=env.observation_space.shape[0],
        **params["encoder"]
    )

    pf = policies.GaussianContPolicyLocoTransformer(
        encoder=encoder,
        state_input_shape=env.observation_space.shape[0],
        visual_input_shape=(env.image_channels, 64, 64),
        output_shape=env.action_space.shape[0],
        **params["net"],
        **params["policy"]
    )

    vf = networks.LocoTransformer(
        encoder=encoder,
        state_input_shape=env.observation_space.shape[0],
        visual_input_shape=(env.image_channels, 64, 64),
        output_shape=1,
        **params["net"]
    )

    print(pf)
    print(vf)
    print(type(env))

    print(f"PF total params: {count_parameters(pf):,}")
    print(f"PF trainable params: {count_trainable_parameters(pf):,}")

    print(f"VF total params: {count_parameters(vf):,}")
    print(f"VF trainable params: {count_trainable_parameters(vf):,}")

    params['general_setting']['collector'] = VecOnPolicyCollector(
        vf, env=env, eval_env=eval_env, pf=pf,
        replay_buffer=replay_buffer, device=device,
        train_render=False,
        **params["collector"]
    )
    params['general_setting']['save_dir'] = osp.join(
        logger.work_dir, "model")
        
    agent = PPO(
        pf=pf,
        vf=vf,
        **params["ppo"],
        **params["general_setting"]
    )
    
    # ==========================================================================
    # RESUME LOGIC (Handles separate pf and vf files)
    # ==========================================================================
    if custom_args.resume:
        resume_target = custom_args.resume

        # If user passed "model_pf_1490.pth", derive both pf and vf paths
        if "_pf_" in resume_target:
            pf_path = resume_target
            vf_path = resume_target.replace("_pf_", "_vf_")
        elif "_vf_" in resume_target:
            vf_path = resume_target
            pf_path = resume_target.replace("_vf_", "_pf_")
        else:
            # If user passed a prefix like ".../model/model_" or iteration number
            pf_path = f"{resume_target}_pf.pth" if not resume_target.endswith(".pth") else resume_target
            vf_path = f"{resume_target}_vf.pth" if not resume_target.endswith(".pth") else resume_target

        print(f"\n[INFO] Loading Policy (pf) from: {pf_path}")
        print(f"[INFO] Loading Value (vf) from:  {vf_path}\n")

        if os.path.exists(pf_path):
            pf.load_state_dict(torch.load(pf_path, map_location=device))
            print("[INFO] Successfully loaded Policy network!")
        else:
            print(f"[WARNING] Policy checkpoint not found at {pf_path}")

        if os.path.exists(vf_path):
            vf.load_state_dict(torch.load(vf_path, map_location=device))
            print("[INFO] Successfully loaded Value network!")
        else:
            print(f"[WARNING] Value checkpoint not found at {vf_path}")
    # ==========================================================================
    # ==========================================================================

    agent.train()

if __name__ == "__main__":
    experiment(args)