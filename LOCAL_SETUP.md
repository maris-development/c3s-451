# Run the analyses on your own computer

This guide sets up the notebook templates on a laptop. Use it when the
JupyterHub at <https://event-attribution.copernicus-climate.eu/jupyterlab>
is not available to you.

You do not need Python, R or admin rights. One tool installs everything.

## Before you start

| Item | Requirement |
|---|---|
| Operating system | Windows 10 or 11, macOS, or Linux |
| Free disk space | 5 GB |
| Network | Access to `prefix.dev`, `conda.anaconda.org`, `pypi.org` and `github.com` |
| Time | 15 minutes, most of it download |

## Step 1. Install pixi

Pixi creates a private environment inside the project folder. It installs
Python, R and all packages. It changes nothing else on your computer.

On Windows, open PowerShell and run:

```powershell
powershell -ExecutionPolicy ByPass -c "irm -useb https://pixi.sh/install.ps1 | iex"
```

On macOS or Linux, open a terminal and run:

```bash
curl -fsSL https://pixi.sh/install.sh | sh
```

**Now close the terminal window. Open a new one.**

The installer adds pixi to your PATH. A window that is already open keeps the
old PATH. It cannot find pixi.

In the new window, confirm the install:

```powershell
pixi --version
```

The answer is a version number, for example `pixi 0.86.0`.

If the answer is `The term 'pixi' is not recognized`, add pixi to the window
by hand:

```powershell
$env:Path = "$env:USERPROFILE\.pixi\bin;$env:Path"
```

On macOS or Linux, use this instead:

```bash
export PATH="$HOME/.pixi/bin:$PATH"
```

## Step 2. Get the project

Open <https://github.com/maris-development/c3s-451>. Click **Code**, then
**Download ZIP**. Unpack the ZIP.

Put the folder in a simple path. Use letters, numbers and dashes only.
A path with spaces or accents can break the R install.

Good: `C:\c3s-451`
Bad: `C:\Users\Jane Doe\My Documents\Événements\c3s 451`

## Step 3. Build the environment

Open a terminal in the project folder. Run:

```powershell
pixi run check
```

The first run downloads about 3 GB. It takes 5 to 15 minutes.
Later runs start in seconds.

The command does five things:

1. It creates the environment in `.pixi/`.
2. It copies `00_BASE_DATA` to your home folder, where the notebooks read it.
3. It installs `rwwa` at the pinned commit `6e21321`, from the source
   archive on GitHub.
4. It registers the Jupyter kernel **C3S 451 (Python and R)**.
5. It prints a `PASS` or `FAIL` line per item.

Every line must show `PASS` before you start an analysis.

### Apple Silicon Macs

Conda-forge has no `r-copula` build for Apple Silicon. Use the Intel
environment under Rosetta 2. Add `--platform osx-64` to every command:

```bash
pixi run --platform osx-64 check
```

macOS installs Rosetta 2 on first use. If it does not, run
`softwareupdate --install-rosetta`.

## Step 4. Open the templates

### In VS Code

1. Install VS Code, plus the Python extension and the Jupyter extension.
2. Open the project folder.
3. Open `01_TEMPLATES/00_Check_setup.ipynb`.
4. Click **Select Kernel**, then **Jupyter Kernel**, then
   **C3S 451 (Python and R)**.
5. Run the first cell. All lines must show `PASS`.

Pick that kernel, not an entry under **Python Environments**. The C3S kernel
starts R correctly. A plain interpreter does not.

VS Code can ask to install a pixi extension. You do not need it. The C3S
kernel starts pixi itself.

The cells can run while the imports have a yellow line and the text
`Import "xarray" could not be resolved`. The kernel runs the code. The code
checker reads it with the interpreter of the workspace, which is another
Python. `pixi run setup` writes the correct interpreter in
`.vscode/settings.json`. Reload the window to apply it.

### In JupyterLab

```powershell
pixi run lab
```

The browser opens in the templates folder.

## Step 5. Add your CDS key

The notebooks download data from the Climate Data Store. You need your own
key. Create an account at <https://cds.climate.copernicus.eu/>, open your
profile page, and copy the key.

The key goes in the notebook, not in a file. Open the settings cell near the
top and fill the field:

```python
your_api_key = 'your key here'
```

Do that in every notebook you run. The templates pass the value straight to
the data client, so no `.cdsapirc` file is read.

Keep the key to yourself. Clear the field before you share a notebook.

## What the environment contains

| Component | Why |
|---|---|
| Python 3.12 and the geospatial stack | The analysis code |
| `iris` and `cf-units` | Notebook 03, circulation analogues |
| R, with `copula`, `extRemes`, `gsl`, `plyr` and `MASS` | The statistical fits |
| `rpy2` | The bridge between Python and R |
| `rwwa` at commit `6e21321` | The World Weather Attribution functions |

`pixi.lock` pins every version. Each user gets the same packages.

## Troubleshooting

| Message or symptom | Cause and fix |
|---|---|
| `The term 'pixi' is not recognized` | The window started before the install, so it has the old PATH. Close the window and open a new one. |
| `Fatal error: unable to initialize the JIT` | R started with the wrong home folder. You run a plain interpreter, not the C3S kernel. Select **C3S 451 (Python and R)** in Step 4. |
| `cannot open URL 'https://api.github.com/...'` | A notebook tried to install `rwwa` itself. Run `pixi run setup-r` in a terminal, then restart the kernel. |
| `failed to lock directory ... 00LOCK-rwwa` | An earlier R install stopped halfway. Run `pixi run setup-r`. It clears the lock. |
| `PackageNotInstalledError: The R package "rwwa" is not installed` | The R step did not finish. Run `pixi run setup-r` and read the output. |
| `ModuleNotFoundError: No module named 'iris'` | The notebook uses the wrong kernel. Select **C3S 451 (Python and R)**. |
| **C3S 451 (Python and R)** is not in the kernel list | Run `pixi run setup-kernel`. Then reload the VS Code window. |
| `Import "xarray" could not be resolved`, but the cell runs | Only the code checker complains. Reload the window. If the line stays, press F1, select **Python: Select Interpreter**, and pick the one in `.pixi/envs/default`. |
| `FileNotFoundError: ~/00_BASE_DATA/...` | The base data is not in your home folder. Run `pixi run setup-data`. |
| Output files appear in the wrong folder | The notebooks write to `./data`, next to the notebook. In VS Code, keep the setting `jupyter.notebookFileRoot` at `${fileDirname}`. |
| `SSL` or `proxy` error during the first run | Your network blocks the package servers. Set `HTTPS_PROXY`, or ask IT to allow the four hosts in the table at the top. |
| The first run is very slow | It downloads about 3 GB. Use a wired or home network for the first run. |

## Keep up to date

The templates change. Download the new ZIP and unpack it over your folder.
Then run `pixi run check` again. Your own result files stay in `data/`.

## Support

Run this command and paste the full output into your request:

```powershell
pixi run check
```
