#!/usr/bin/env python3
import argparse
import shutil
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Install the UniVLA RoboTwin policy adapter.")
    parser.add_argument("--robotwin-root", required=True, help="Path to a RoboTwin 2.0 checkout.")
    parser.add_argument("--policy-name", default="univla", help="Policy package name under RoboTwin/policy.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite an existing policy directory.")
    args = parser.parse_args()

    source_dir = Path(__file__).resolve().parent / "policy" / "univla"
    robotwin_root = Path(args.robotwin_root).expanduser().resolve()
    target_dir = robotwin_root / "policy" / args.policy_name

    if not (robotwin_root / "script" / "eval_policy.py").exists():
        raise FileNotFoundError(f"{robotwin_root} does not look like a RoboTwin checkout.")
    if target_dir.exists() and not args.overwrite:
        raise FileExistsError(f"{target_dir} already exists. Re-run with --overwrite to replace it.")
    if target_dir.exists():
        shutil.rmtree(target_dir)

    shutil.copytree(source_dir, target_dir)
    eval_sh = target_dir / "eval.sh"
    eval_sh.chmod(eval_sh.stat().st_mode | 0o111)

    print(f"Installed UniVLA policy adapter to {target_dir}")
    print("Example:")
    print(
        f"  cd {target_dir}\n"
        "  bash eval.sh move_can_pot demo_randomized "
        "<POLICY_CHECKPOINT> <ACTION_DECODER> 0 0 "
        "<ACTION_STATS_PATH> <PROJECT_ROOT> qpos False"
    )


if __name__ == "__main__":
    main()
