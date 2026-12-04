"""Register a Jupyter kernel that starts R correctly.

VS Code can start the interpreter without the pixi activation scripts.
R_HOME is then empty, rpy2 finds the CRAN R in the Windows registry, and R
dies with "unable to initialize the JIT".

This kernel carries R_HOME in its own definition, so it works in VS Code,
in JupyterLab and in any other front end.
"""

import json
import shutil
import sys
from pathlib import Path

PREFIX = Path(sys.prefix)
PROJECT = Path(__file__).resolve().parent.parent
KERNEL_NAME = "c3s-451"
DISPLAY_NAME = "C3S 451 (Python and R)"


def launch_command() -> list:
    """Start the kernel through pixi, so the environment is fully active."""
    pixi = shutil.which("pixi")
    if pixi:
        return [
            pixi,
            "run",
            "--manifest-path",
            str(PROJECT / "pixi.toml"),
            "python",
        ]
    python = PREFIX / ("python.exe" if sys.platform == "win32" else "bin/python")
    return [str(python)]


def main() -> int:
    r_home = PREFIX / "lib" / "R"
    if not r_home.is_dir():
        print(f"ERROR: no R found at {r_home}")
        return 1

    kernel = {
        "argv": launch_command() + [
            "-m",
            "ipykernel_launcher",
            "-f",
            "{connection_file}",
        ],
        "display_name": DISPLAY_NAME,
        "language": "python",
        "env": {
            "R_HOME": str(r_home),
            "R_LIBS_USER": str(r_home / "library"),
        },
    }

    folder = PREFIX / "share" / "jupyter" / "kernels" / KERNEL_NAME
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / "kernel.json"
    target.write_text(json.dumps(kernel, indent=1) + "\n", encoding="utf-8")

    print(f"Kernel '{DISPLAY_NAME}' registered.")
    print(f"Definition: {target}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
