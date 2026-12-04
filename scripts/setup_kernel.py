"""Set up VS Code: a Jupyter kernel that starts R, and the interpreter.

VS Code can start the interpreter without the pixi activation scripts.
R_HOME is then empty, rpy2 finds the CRAN R in the Windows registry, and R
dies with "unable to initialize the JIT".

This kernel starts through pixi and carries R_HOME in its own definition, so
it works in VS Code, in JupyterLab and in any other front end.

The kernel goes in the Jupyter folder of the user, not in the environment.
VS Code shows the kernels of an environment only after it finds that
environment, which needs the pixi extension. It always reads the folder of
the user. Each copy of the project writes the same kernel name, so the last
setup wins.
"""

import json
import shutil
import sys
from pathlib import Path

from jupyter_core.paths import jupyter_data_dir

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


def write_vscode_settings() -> None:
    """Point VS Code at this environment, so the code checker finds imports.

    The kernel runs the code. The checker reads it with the interpreter of the
    workspace. Without this setting the checker uses another Python and marks
    every import as unresolved. The folder is in .gitignore.
    """
    python = PREFIX / ("python.exe" if sys.platform == "win32" else "bin/python")
    wanted = {
        "python.defaultInterpreterPath": str(python),
        "jupyter.notebookFileRoot": "${fileDirname}",
    }

    target = PROJECT / ".vscode" / "settings.json"
    settings = {}
    if target.is_file():
        try:
            settings = json.loads(target.read_text(encoding="utf-8"))
        except ValueError:
            print(f"NOTE: {target} is not plain JSON. Add by hand:")
            for key, value in wanted.items():
                print(f'  "{key}": "{value}"')
            return

    settings.update(wanted)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(settings, indent=4) + "\n", encoding="utf-8")
    print(f"VS Code interpreter set in {target}")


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

    folder = Path(jupyter_data_dir()) / "kernels" / KERNEL_NAME
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / "kernel.json"
    target.write_text(json.dumps(kernel, indent=1) + "\n", encoding="utf-8")

    # A copy in the environment gives a second entry with the same name
    stale = PREFIX / "share" / "jupyter" / "kernels" / KERNEL_NAME
    if stale.is_dir():
        shutil.rmtree(stale, ignore_errors=True)

    print(f"Kernel '{DISPLAY_NAME}' registered.")
    print(f"Definition: {target}")
    print("In VS Code: Select Kernel, then Jupyter Kernel, then this name.")

    write_vscode_settings()
    return 0


if __name__ == "__main__":
    sys.exit(main())
