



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


def set_all_seeds(seed=0):
    # Python & NumPy
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    
    # PyTorch CPU & GPU
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    
    # Force deterministic CUDA operations
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

args = get_args()
params = get_params(args.config)

# Lock in global seeds BEFORE network initialization and env building
set_all_seeds(args.seed)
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
    agent.train()

if __name__ == "__main__":
    experiment(args)