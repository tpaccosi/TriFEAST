# Food Explorer — local

The Food Explorer app with its data, ready to run on your own computer. Nothing is sent anywhere: the app
runs in your browser at `http://localhost:8501`, served by your own computer.

## What you need

**Python 3.11 or newer** (3.12 recommended).

## Start

- Create an environment, `pip install -r requirements.txt`
- Unzip the data tsv (`df_food_lemm.tsv`)
- Run the app with: `streamlit run app.py`.

**To stop the app**, close the terminal window (or press `Ctrl+C` in it).

## What is in the folder TriFEAST

| file | what it is |
|---|---|
| `app.py`, `core.py`, `network.py`, `normalization.py` | the app |
| `df_food_lemm.tsv.zip` | the annotated sentences to be unzipped|
| `metadata.tsv` | title, author, year and genre of each book |
| `food_categories_mapping.tsv` | food term → category map (Food Categories tab) |
| `APP_GUIDE.md` | guide to all the tabs and settings of the app |
| `launcher.py` | what the start files run: environment, packages, data, app |
| `.streamlit/config.toml` | app settings|
| `assets/` | logos shown in the app |

## Extract your own data with food models 
In the folder `model`, you will find the code necessary to extract the food-related data. We will release the models in Zenodo or Github upon acceptance. 

## Using your own data

Replace `df_food_lemm.tsv` with your own model output (same format, use `data_preprocessing_eng/`)
or enter its path in the sidebar under **📁 Data**. To use a different `metadata.tsv` or category map, replace
the files or enter their paths in the same place.

## Balancing the corpus

The sidebar has three settings to check whether a pattern is shared by many books or comes from one long book:
**Max. sentences per book**, the measure **per 1000, books weighted equally**, and **Min. books per period**.
They apply to every tab. Hover over a point of a chart over time to see in how many books the term occurs.
See `APP_GUIDE.md` for all the other features of the app.