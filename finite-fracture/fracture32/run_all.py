"""Verify global fracture, static barriers and physical observables in the supplied cells."""
from pathlib import Path
import subprocess
import sys

DIRECTORY = Path(__file__).resolve().parent
CHECKS = (
    ("gap_classes.py",),
    ("short_gap_support.py",),
    ("mid_gap.py",),
    ("large_gap.py",),
    ("branch.py",),
    ("force_box_certificate.py",),
    ("independent_crossing.py",),
    ("observables.py",),
    ("uniform_stability.py",),
    ("barrier_lower.py",),
    ("barrier_saddle.py",),
    ("path_upper.py",),
    ("path_upper.py", "--coexistence"),
    ("saddle_path.py",),
    ("finite_sizes.py",),
)


def main():
    if not __debug__:
        raise RuntimeError("Run Python normally so that certificate assertions are enabled.")
    for script, *args in CHECKS:
        print(f"\n=== {' '.join([script, *args])} ===", flush=True)
        subprocess.run([sys.executable, "-B", str(DIRECTORY / script), *args],
                       check=True, cwd=DIRECTORY)
    print(f"\nAll {len(CHECKS)} verification steps passed.", flush=True)


if __name__ == "__main__":
    main()
