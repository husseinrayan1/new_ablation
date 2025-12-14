import subprocess
import sys
import os

ROOT = os.path.dirname(os.path.abspath(__file__))

CONFIGS = [
    "oc_base",
    "oc_macro",
    "oc_micro",
    "oc_stations",
    "oc_starts",
]

def run(cmd):
    print("\n" + "=" * 80)
    print("RUNNING:", " ".join(cmd))
    print("=" * 80)
    subprocess.run(cmd, check=True)

def main():
    os.chdir(ROOT)

    # -------- TRAIN --------
    for cfg in CONFIGS:
        print(f"\n### TRAINING: {cfg}")
        run([
            sys.executable,
            "ippo_general.py",
            "--config-path", "config",
            "--config-name", cfg,
        ])

    # -------- TEST (ZSC) --------
    for cfg in CONFIGS:
        print(f"\n### TESTING (ZSC): {cfg}")
        run([
            sys.executable,
            "test_general.py",
            "--config-path", "config",
            "--config-name", cfg,
        ])

    print("\nALL EXPERIMENTS COMPLETED SUCCESSFULLY.")

if __name__ == "__main__":
    main()
