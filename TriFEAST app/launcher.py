"""Start the Food Explorer on this computer (no server needed).

Called by the start scripts ("Start Food Explorer (Mac).command", "Start Food Explorer (Windows).bat",
"start_food_explorer_linux.sh"). Uses only the Python standard library. It:
  1. creates a private Python environment in the folder .venv (first time only);
  2. installs the packages of requirements.txt in it (first time, and again if requirements.txt changes);
  3. checks the data file (df_food_lemm.tsv or df_food_clean_lemm.tsv), unpacking it from its .zip if needed;
  4. starts the app, which opens in the browser. Close this window (or press Ctrl+C) to stop it.
"""
import subprocess
import sys
import venv
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
VENV = HERE / ".venv"
VPY = VENV / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
REQ = HERE / "requirements.txt"
MARK = VENV / "installed-requirements.txt"
# the app loads the first of these that it finds (same order as DATA_NAMES in app.py)
DATA_NAMES = "df_food_lemm.tsv"


def say(msg):
    print(f"\n>>> {msg}", flush=True)


def fail(msg):
    print(f"\n*** {msg}\n", flush=True)
    try:
        input("Press Enter to close this window.")
    except EOFError:
        pass
    sys.exit(1)


def main():
    if sys.version_info < (3, 11):
        fail(f"Python 3.11 or newer is needed (this is {sys.version.split()[0]}). "
             "Install Python 3.12 from https://www.python.org/downloads/ and try again.")

    if not VPY.exists():
        say("First start: creating the Python environment (.venv). This happens only once.")
        venv.EnvBuilder(with_pip=True, clear=True).create(VENV)

    req = REQ.read_text(encoding="utf-8")
    if not MARK.exists() or MARK.read_text(encoding="utf-8") != req:
        say("Installing the packages (needs internet, a few minutes the first time)...")
        r = subprocess.run([str(VPY), "-m", "pip", "install", "--disable-pip-version-check", "-r", str(REQ)])
        if r.returncode != 0:
            fail("Installing the packages failed. Check the internet connection and try again. "
                 "If it keeps failing, delete the folder .venv and start again.")
        MARK.write_text(req, encoding="utf-8")

    if not any((HERE / n).exists() for n in DATA_NAMES):
        zips = [HERE / (n + ".zip") for n in DATA_NAMES if (HERE / (n + ".zip")).exists()]
        if not zips:
            fail(f"Data file not found: put {DATA_NAMES[0]} (or its .zip) in this folder.")
        say("Unpacking the data (first time only)...")
        with zipfile.ZipFile(zips[0]) as z:
            z.extract(zips[0].stem, HERE)

    say("Starting the Food Explorer. It opens in your browser; if it does not, go to http://localhost:8501\n"
        "    To stop it, close this window or press Ctrl+C.")
    try:
        subprocess.run([str(VPY), "-m", "streamlit", "run", str(HERE / "app.py")], cwd=HERE)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
