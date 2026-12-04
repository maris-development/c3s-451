"""Report whether the local setup is complete.

Run it with:   pixi run check
Or from a notebook cell:   %run ../scripts/check_setup.py

Every line shows PASS or FAIL. Send the full output with a support request.
"""

import os
import platform
import sys
from pathlib import Path

RWWA_COMMIT = "6e2132199bd78b7ca7ef7e58e4bed638d2a46eb5"
BASE_DATA_FILES = [
    "elev.0.25-deg.nc",
    "koppen_geiger_0p1.nc",
    "legend.txt",
    "projections_cordex_domains_single_levels-ZARR-Access-new.txt",
]

results = []


def record(name, ok, detail=""):
    """Record one check. ok=None marks a check that does not apply here."""
    results.append((name, ok, detail))
    status = {True: "PASS", False: "FAIL", None: "SKIP"}[ok]
    print(f"[{status}] {name:28} {detail}")


def check_python():
    version = platform.python_version()
    record("Python", sys.version_info >= (3, 10), f"{version} on {platform.system()}")


def check_library():
    try:
        import importlib.metadata as metadata
        import c3s_event_attribution_tools as library
        try:
            version = metadata.version("c3s-event-attribution-tools")
        except metadata.PackageNotFoundError:
            version = "unknown"
        # A copy of the source next to the notebooks hides the installed one.
        folder = Path(library.__file__).resolve().parent
        inside_env = str(folder).startswith(str(Path(sys.prefix).resolve()))
        origin = "installed" if inside_env else f"local source, {folder}"
        record("c3s_event_attribution_tools", True, f"version {version} ({origin})")
    except Exception as error:
        record("c3s_event_attribution_tools", False, str(error))


def check_iris():
    try:
        import iris
        record("iris", True, f"version {iris.__version__}")
    except Exception as error:
        record("iris", False, f"{error}. Notebook 03 cannot run.")


def check_r():
    try:
        import rpy2
        import rpy2.robjects as ro
        r_version = ro.r("paste(R.version$major, R.version$minor, sep='.')")[0]
        home = os.environ.get("R_HOME", "not set")
        record("rpy2 and R", True, f"rpy2 {rpy2.__version__}, R {r_version}")
        record("R_HOME", True, home)
        return ro
    except Exception as error:
        record("rpy2 and R", False, str(error))
        return None


def check_rwwa(ro):
    if ro is None:
        record("rwwa", False, "skipped, R is not available")
        return
    # The braces matter. At top level R parses "else" on a new line as an error.
    read_commit = r"""{
        field <- function(name) {
          value <- tryCatch(packageDescription("rwwa", fields = name),
                            error = function(e) NA)
          if (length(value) != 1 || is.na(value)) NA else value
        }
        sha <- field("RemoteSha")
        if (!is.na(sha)) sha
        else {
          url <- field("RemoteUrl")
          if (!is.na(url)) sub("[.]tar[.]gz$", "", basename(url))
          else "unknown"
        }
    }"""
    try:
        installed = ro.r(read_commit)[0]
        ok = installed == RWWA_COMMIT
        detail = installed if ok else f"{installed}, expected {RWWA_COMMIT}"
        record("rwwa commit", ok, detail)
    except Exception as error:
        record("rwwa commit", False, f"{error}. Run: pixi run setup-r")


def check_base_data():
    folder = Path.home() / "00_BASE_DATA"
    missing = [name for name in BASE_DATA_FILES if not (folder / name).is_file()]
    if missing:
        record("base data", False, f"missing in {folder}: {', '.join(missing)}")
    else:
        record("base data", True, str(folder))


def check_cds_key():
    key_file = Path.home() / ".cdsapirc"
    if os.environ.get("C3S_CHECK_NO_CDS") == "1":
        record("CDS key", None, "not checked, C3S_CHECK_NO_CDS is set")
    elif key_file.is_file():
        record("CDS key", True, str(key_file))
    else:
        record("CDS key", False, f"{key_file} not found. See LOCAL_SETUP.md step 5.")


def check_output_folder():
    folder = Path.cwd() / "data"
    created = not folder.exists()
    try:
        folder.mkdir(exist_ok=True)
        probe = folder / ".write_test"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
        record("output folder", True, str(folder))
    except Exception as error:
        record("output folder", False, f"{folder}: {error}")
    finally:
        # Leave no empty folder behind when the check made it.
        if created and folder.is_dir() and not any(folder.iterdir()):
            folder.rmdir()


def main():
    print("C3S 451 local setup check")
    print("-" * 70)
    check_python()
    check_library()
    check_iris()
    ro = check_r()
    check_rwwa(ro)
    check_base_data()
    check_cds_key()
    check_output_folder()
    print("-" * 70)
    failed = [name for name, ok, _ in results if ok is False]
    if failed:
        print(f"{len(failed)} check(s) failed: {', '.join(failed)}")
        print("Read LOCAL_SETUP.md, section Troubleshooting.")
        return 1
    print("All checks passed. You can run the templates.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
