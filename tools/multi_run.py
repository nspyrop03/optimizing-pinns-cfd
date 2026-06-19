import os
import time
import json
import shutil
import argparse
import subprocess

def dict_to_cli_args(args_dict):
    cmd_args = []
    for key, value in args_dict.items():
        if isinstance(value, bool):
            if value:
                cmd_args.append(f"--{key}")
        else:
            cmd_args.append(f"--{key}")
            cmd_args.append(str(value))
    return cmd_args

def execute_command(cmd, log_filename, tmp_dir, display_name):
    """Helper to run a command, log it, and return success status."""
    run_env = os.environ.copy()
    run_env["TMPDIR"] = tmp_dir
    
    print(f"  -> Launching: {display_name}")
    print(f"  -> Command: {' '.join(cmd)}")
    print(f"  -> Log: {log_filename}")
    
    start_time = time.time()
    
    with open(log_filename, "w") as log_file:
        process = subprocess.run(
            cmd, 
            stdout=log_file, 
            stderr=subprocess.STDOUT,
            env=run_env
        )
        
    end_time = time.time()
    run_time_min = (end_time - start_time) / 60
    
    if process.returncode == 0:
        print(f"  -> Status: SUCCESS in {run_time_min:.2f} minutes")
        return True
    else:
        print(f"  -> Status: FAILED with exit code: {process.returncode}")
        return False

def sequential_run(configs, global_script):
    num_models = len(configs)
    print(f"Starting sequential queue for {num_models} experiments...\n")
    
    script_dir = os.path.dirname(os.path.abspath(__file__))
    queue_start_time = time.time()
    
    for i, config in enumerate(configs):
        run_name = config.get("name", f"experiment_{i+1}")
        
        run_options = config.pop("run-options", {})
        
        script_name = run_options.get("script", global_script)
        mode = run_options.get("mode", "default")
        
        train_path = os.path.join(script_dir, script_name)
        
        tmp_dir = f"/home/users/nspyrop/tmp/{run_name}"
        os.makedirs(tmp_dir, exist_ok=True)

        base_args = ["python3", train_path] + dict_to_cli_args(config)
        
        print("-" * 80)
        print(f"[{i+1}/{num_models}] Setup: {run_name} | Script: {script_name} | Mode: {mode}")
        
        all_successful = True
        
        if mode in ["default", "both"]:
            cmd = base_args.copy()
            log_file = f"{run_name}.out"
            
            step_success = execute_command(cmd, log_file, tmp_dir, f"{run_name} (Default)")
            all_successful = all_successful and step_success
            
        if mode in ["nsys", "both"]:
            nsys_prefix = [
                "nsys", "profile", 
                "--trace=nvtx", 
                "--gpu-metrics-device=all", 
                "--sample=none", 
                f"--output={run_name}-nsys"
            ]
            cmd = nsys_prefix + base_args.copy() + ["--nsys"]
            log_file = f"{run_name}_nsys.out"
            
            step_success = execute_command(cmd, log_file, tmp_dir, f"{run_name} (Nsys)")
            all_successful = all_successful and step_success

        if all_successful:
            shutil.rmtree(tmp_dir, ignore_errors=True)
        else:
            print(f"  -> Keeping tmp dir for debugging: {tmp_dir}")
            
        print("-" * 80 + "\n")

    queue_end_time = time.time()
    total_time_min = (queue_end_time - queue_start_time) / 60
        
    print(f"Queue finished!")
    print(f"Total time for all experiments: {total_time_min:.2f} minutes")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--configs", type=str, required=True)
    args = parser.parse_args()

    with open(args.configs, "r") as f:
        settings = json.load(f)

    configs = settings.get("configs", [])
    global_script = settings.get("script", "generic_train.py")

    sequential_run(configs, global_script)

    print("Okay, bye.")
