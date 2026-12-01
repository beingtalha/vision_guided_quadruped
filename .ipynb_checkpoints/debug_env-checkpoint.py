import json
from vision4leg.get_env import make_env

def debug():
    print("1. Loading config...")
    with open("config/mpc/locotransformer/narrow-corridor.json", "r") as f:
        config = json.load(f)

    print("2. Building environment in MAIN thread...")
    env_params = config["env"]["env_build"]
    # Turn off rendering temporarily to isolate if this is a graphics/EGL crash or a physics crash
    env_params["enable_rendering"] = False 
    
    # This directly builds the env in the main thread (no SubProcVecEnv)
    env = make_env("A1MoveGroundMPC", env_params)

    print("3. Resetting environment...")
    obs = env.reset()
    
    print("4. Taking 50 physics steps...")
    for i in range(50):
        action = env.action_space.sample()
        obs, rew, done, info = env.step(action)
        if i % 10 == 0:
            print(f"   Step {i} completed successfully.")
            
    print("\n✅ Debug completed successfully! No segfaults.")

if __name__ == "__main__":
    debug()