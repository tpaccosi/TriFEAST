# From the food model's output to an explorable table

Two notebooks turn the output of the food annotation model (one BIO file per book) into a single table
with one row per sentence, ready to be explored with the **Food Explorer** app or the exploration notebooks.

```
model_output/                      BIO files produced by the model (one per book)
   │
   │  1. bio_to_frame_tables.ipynb
   ▼
df_food.tsv                        one row per annotated sentence, one column per label
   │
   │  2. normalize_lemmatize.ipynb
   ▼
df_food_lemm.tsv                   same table + normalized and lemmatized columns  →  app / notebooks
```

The `model_output/` folder contains two test files, so you can try the whole pipeline right away:

| file | book | genre | year |
|---|---|---|---|
| `test_1858_MED.bio.tsv` | `test__MED` | medicine | 1858 |
| `test_1920_PR.bio.tsv` | `test__PR` | preservation | 1920 |

## Input: the model's BIO files

One `.tsv` file per book. The first row is the header; then one token per row, with one column per frame;
an empty row separates sentences.

```
token	FOOD_ENTITY	FOOD_ATTRIBUTES	DESCRIPTOR	COOKING_CREATION	PRESERVING	CURE
INDIAN	O	O	B-DESCR_Neutral	O	O	B-CURE_Food_Treatment
TURNIP	B-FOOD_LU	O	O	O	O	I-CURE_Food_Treatment
:	O	O	O	O	O	O
```

- `B-X` opens a span of label `X`, `I-X` continues it, `O` means no label.
- A cell can hold several labels at once, separated by `|` (e.g. `I-CURE_Patient|B-CURE_Affliction`).

**File names.** Book and year are read from the file name, so name the files
`<id>_<year>_<GENRE>.bio.tsv`, e.g. `book16_1791_MED.bio.tsv` → Book `book16__MED`, year `1791`.
The genre suffix (`REC` recipe books, `HOU` household manuals, `MED` medicine, `TRAV` travel, `PR` preservation)
is what the app and the notebooks use to split the corpus by genre.

## Step 1 — `bio_to_frame_tables.ipynb`: BIO files → one table

Reads all the files in `model_output/` and builds **one table**:

```
Book | FOOD_LU | FOOD_Unit | … | CURE_LU | CURE_Affliction | … | SentenceBefore | Sentence | SentenceAfter | year
```

- one row for each sentence with at least one annotation (of any frame);
- one column for each label, with its original name (`FOOD_LU`, `CURE_Affliction`, `PR_Medium`…);
- in each cell, the text of the spans; several spans of the same label in a sentence are joined with `|`
  (e.g. `FOOD_LU` = `TURNIP|root|root|sugar|flour of sulphur`);
- the previous and next sentence are kept as context.

Settings (first code cell):

| variable | default | meaning |
|---|---|---|
| `INPUT_DIR` | `model_output` | folder with the BIO files |
| `PATTERN` | `*.tsv` | which files to read (`**/*.tsv` to include subfolders) |
| `OUTPUT_FILE` | `df_food.tsv` | output file |
| `REQUIRE_LU` | `False` | `True` = keep only sentences with at least one `*_LU` |

Check the small table printed in section 2: it shows how Book and year were read from each file name. If your
names follow another pattern, change only `parse_filename`.

With the two test files: **2,885 sentences**, 19 label columns.

## Step 2 — `normalize_lemmatize.ipynb`: normalize and lemmatize

Reads `df_food.tsv` and adds, next to the original columns:

| column | content | example |
|---|---|---|
| `<sentence>_norm` | sentence in lowercase, typographic quotes and dashes → ASCII, spacing around punctuation fixed | `hams, hung meats, cured tongues.` |
| `<sentence>_lemma` | lemmatized sentence, without punctuation | `ham hang meat cure tongue` |
| `<label>_lemma` | lemmatized labels, still separated by `\|` | `PEACH LEAVES` → `peach leaf` |

Each word of a label is lemmatized with the lemma it has **in its own sentence** (more reliable, because spaCy
knows its grammatical role there). The original columns are kept, so you can always compare.

Requirements:

```bash
pip install pandas spacy
python -m spacy download en_core_web_sm
```

Settings: `INPUT_FILE` (default `df_food.tsv`, the output of step 1) and `OUTPUT_FILE` (default
`df_food_lemm.tsv`). Optional: `REMOVE_STOPWORDS`, `DEDUPLICATE_LABELS`. Section 7 shows the original labels
next to the lemmatized ones: look at it before using the `_lemma` columns.

> **Note.** spaCy's model is trained on modern English and sometimes gets historical texts wrong: in the test
> file, *ROSE* (the flower) at the start of a sentence is lemmatized as *rise*. The `_lemma` columns merge
> plurals and verb forms well, but check them on the terms you care about.

## Step 3 — explore

The final file can be opened with:

- the **Food Explorer** app (`food_explorer/`): in the sidebar, under **📁 Data**, enter the path of
  `df_food_lemm.tsv` (the app looks for `df_food_clean_lemm.tsv` by default, so you can also rename the file).
  Turn on **Use the _lemma columns** to work on the lemmatized labels;
- the exploration notebooks (`food_genre_exploration_real.ipynb`, `long_tail_exploration.ipynb`): set the
  file name in their settings cell.

## Running it on new books

1. Put the model's BIO files in `model_output/` (named as above; you can remove the test files).
2. Run `bio_to_frame_tables.ipynb` → `df_food.tsv`.
3. Run `normalize_lemmatize.ipynb` → `df_food_lemm.tsv`. On a large corpus this step takes a while
   (spaCy processes hundreds of thousands of sentences).
4. Open the result in the app or in the notebooks.
