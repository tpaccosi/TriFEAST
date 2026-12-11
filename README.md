# Food Explorer — local version (no server needed)

The Food Explorer app with its data, ready to run on your own computer. Nothing is sent anywhere: the app
runs in your browser at `http://localhost:8501`, served by your own computer.

## What you need

**Python 3.11 or newer** (3.12 recommended). If you don't have it, install it from
<https://www.python.org/downloads/>. On Windows, tick **"Add python.exe to PATH"** during the installation.

The first start also needs an **internet connection** (to download the packages, about 150 MB); after that the
app works offline.

## Start

| system | double-click |
|---|---|
| macOS | `Start Food Explorer (Mac).command` |
| Windows | `Start Food Explorer (Windows).bat` |
| Linux | run `bash start_food_explorer_linux.sh` in a terminal |

A terminal window opens. **The first time** it creates a private Python environment in the folder `.venv`,
installs the packages and unpacks the data: this takes a few minutes. The following times the app starts
in a few seconds. The app opens in your browser; if it does not, go to <http://localhost:8501>.

**To stop the app**, close the terminal window (or press `Ctrl+C` in it).

**macOS: "cannot be opened because it is from an unidentified developer".** Right-click (or Ctrl-click) the
`.command` file → **Open** → **Open**. You need to do this only once. If macOS says the file is not
executable, open the Terminal in this folder and run `chmod +x "Start Food Explorer (Mac).command"`.

## What is in the folder

| file | what it is |
|---|---|
| `app.py`, `core.py`, `network.py`, `normalization.py` | the app |
| `df_food_clean_lemm.tsv.zip` | the annotated sentences (unpacked automatically at the first start) |
| `metadata.tsv` | title, author, year and genre of each book |
| `food_categories_mapping.tsv` | food term → category map (Food Categories tab) |
| `requirements.txt` | the packages, with the tested versions |
| `APP_GUIDE.md` | guide to all the tabs and settings of the app |
| `launcher.py` | what the start files run: environment, packages, data, app |
| `.streamlit/config.toml` | app settings (no usage statistics, large uploads allowed) |
| `assets/` | logos shown in the app |

The folder `.venv` (created at the first start) can be deleted at any time: it is recreated at the next start.

## Using your own data

Replace `df_food_clean_lemm.tsv` with your file (same format, see `data_preprocessing_eng/` in the repository)
or enter its path in the sidebar under **📁 Data**. To use a different `metadata.tsv` or category map, replace
the files or enter their paths in the same place.

## Balancing the corpus

The sidebar has three settings to check whether a pattern is shared by many books or comes from one long book:
**Max. sentences per book**, the measure **per 1000, books weighted equally**, and **Min. books per period**.
They apply to every tab. Hover over a point of a chart over time to see in how many books the term occurs.
See `APP_GUIDE.md` for all the other features of the app.

## If something goes wrong

- **"Python 3.11 or newer was not found"**: install Python (see above) and start again.
- **Installing the packages failed**: check the internet connection; if it keeps failing, delete the folder
  `.venv` and start again.
- **The browser shows an error about port 8501**: another copy of the app is already running. Close its terminal
  window, or use the browser tab that is already open.
