"""Run a resumable pilot. Network access is explicit."""
import argparse
import subprocess
import sys

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--profile", default="pilot")
    args = parser.parse_args()
    def step(module, *extra):
        subprocess.run([sys.executable, "-m", "scripts."+module, "--profile", args.profile, *extra], check=True)
    if args.download:
        step("download_data")
    step("prepare_data")
    step("validate_data")
    if args.profile == "pilot":
        step("run_benchmark", "--epochs", "2", "--models", "B3", "B7", "B10", "--seeds", "42", "123")
        step("run_benchmark", "--epochs", "2", "--models", "B0", "B1", "B2", "B6")
        subprocess.run([sys.executable, "-m", "scripts.pilot_controls"], check=True)
    elif args.profile != "smoke":
        step("run_benchmark")
    if args.profile != "smoke":
        step("generate_report")
