"""Person D: one-command rebuild and demo launcher.

    python run_all.py --check     # Check inputs and package versions.
    python run_all.py             # Rebuild forecasts and figures.
    python run_all.py --demo      # Launch the Streamlit application.

Every step reads other people's artefacts; nothing here refits except the
horizons 2/4/5/6 that B's script does not ship, and those are verified against
B's zips at h = 1/3/7 before any figure is drawn.
"""
import argparse
import importlib
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

NEEDED = {
    "data/zhuhai_weather.csv": "A · cleaned observations",
    "b_handoff.zip": "B/C · horizon-1 handoff zip",
    "b_handoff_h3.zip": "B/C · horizon-3 handoff zip",
    "b_handoff_h7.zip": "B/C · horizon-7 handoff zip",
    "evaluation_utils.py": "shared · date alignment / features",
    "figures.py": "shared · palette + C's figures",
}
# The handoffs contain predictions and fitted attribution inputs.
# evaluate_b.py rebuilds the evaluation tables if the cache is incomplete.
DERIVED = ["b_evaluation/predictions.csv", "b_evaluation/policy_choice.csv"]
PACKAGES = ["numpy", "pandas", "sklearn", "xgboost", "lightgbm", "matplotlib", "streamlit"]


def check():
    ok = True
    print("== interpreter ==")
    print(f"  {sys.executable}")
    print(f"  Python {sys.version.split()[0]}")
    inside_base = "anaconda" in sys.executable.lower() or "miniconda" in sys.executable.lower()
    if inside_base:
        print("  Use a project virtual environment to keep analysis dependencies isolated.")

    print("== files ==")
    for rel, owner in NEEDED.items():
        path = ROOT / rel
        mark = "OK  " if path.exists() else "MISS"
        if not path.exists():
            ok = False
        print(f"[{mark}] {rel:<42} {owner}")

    print("== derived files (rebuilt from handoffs if missing) ==")
    for rel in DERIVED:
        print(f"[{'OK  ' if (ROOT / rel).exists() else 'AUTO'}] {rel}")

    print("== packages ==")
    broken = []
    for name in PACKAGES:
        try:
            mod = importlib.import_module(name)
            ver = getattr(mod, "__version__", "?")
            print(f"[OK  ] {name:<12} {ver}")
        except Exception as exc:  # Import packages to catch binary compatibility errors.
            ok = False
            first = str(exc).strip().splitlines()[0][:100] if str(exc).strip() else ""
            print(f"[FAIL] {name:<12} {type(exc).__name__}: {first}")
            broken.append(name)

    if not ok:
        print()
        if broken:
            print("Reinstall the project requirements in the active virtual environment.")
            print(f"  {ROOT / '.venv' / 'Scripts' / 'python.exe'} -m pip install -r requirements.txt")
        missing = [r for r in NEEDED if not (ROOT / r).exists()]
        if missing:
            print("Missing input files. Extract the complete archive and retry.")
            for rel in missing:
                print(f"  {rel}")
            print("Check the code directory for the files listed above.")
    return ok


def run(script):
    print(f"\n>>> python {script}")
    result = subprocess.run([sys.executable, str(ROOT / script)], cwd=ROOT)
    if result.returncode:
        sys.exit(f"{script} failed with code {result.returncode}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="only verify inputs and packages")
    parser.add_argument("--demo", action="store_true", help="launch the Streamlit demo")
    args = parser.parse_args()

    if args.check:
        sys.exit(0 if check() else 1)
    if not check():
        sys.exit(1)
    if args.demo:
        result = subprocess.run([sys.executable, "-m", "streamlit", "run", "app_d.py"], cwd=ROOT)
        if result.returncode:
            sys.exit("Streamlit failed to start. Install requirements.txt in the active environment.")
        return

    if any(not (ROOT / rel).exists() for rel in DERIVED):
        print("\n>>> Rebuilding the missing evaluation tables from the saved handoffs.")
        run("evaluate_b.py")
    run("d_forecast.py")
    run("d_viz.py")
    print("\nDone. Figures in d_figures/.  Demo:  python run_all.py --demo")


if __name__ == "__main__":
    main()
