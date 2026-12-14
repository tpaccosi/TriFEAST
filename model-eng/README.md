# Food annotator

Notebook to annotate texts with the food model: give it a text (or a folder of books), the model labels it
and you get `.bio.tsv` files in the same format as the ones in `model_output/`, shown as pandas tables:

```
token	FOOD_ENTITY	FOOD_ATTRIBUTES	DESCRIPTOR	COOKING_CREATION	PRESERVING	CURE
```

one row per token, an empty row between sentences, `O` = no label, multiple labels on the same token separated
by `|` (e.g. `I-CURE_Patient|B-CURE_Affliction`).

The files written to `model_output/` are the input of `bio_to_frame_tables.ipynb`, the first step of the
pipeline that turns them into an explorable table.

## Folder

```
annotator/
├── annotate.ipynb          the notebook
├── model_adapter.py        connects the notebook to the model
├── requirements.txt
├── model/
│   └── model.pt            the trained model      ← NOT in the repository
├── machamp/                the MaChAmp code       ← NOT in the repository
├── texts/                  .txt books to annotate
└── (../data_preprocessing_eng/model_output/)  .bio.tsv files: three test files, the input of bio_to_frame_tables.ipynb
```

## Setup

The **model** and **MaChAmp** are not in the repository because they are too large.

1. Put the trained model in `model/model.pt`. Ask the project team for the file.
2. Download MaChAmp, the toolkit the model was trained with, next to the notebook:

   ```bash
   git clone https://github.com/machamp-nlp/machamp.git
   pip install -r machamp/requirements.txt
   ```

   If you can, use the same MaChAmp version the model was trained with: the model file contains MaChAmp's own
   classes.
3. Install the rest: `pip install -r requirements.txt`.

**Without the model** the notebook still runs in **demo mode**: it builds a small lexicon from an existing
`.bio.tsv` (by default `model_output/test_1858_MED.bio.tsv`) and labels each word with its most frequent
annotation. It is **not** the model, only a way to try the notebook.

## Using the notebook

| section | what it does |
|---|---|
| 1. Settings | paths of the model, MaChAmp, the demo file and the output folder |
| 2. Loading the model | loads the model with MaChAmp, or switches to demo mode if the model is missing |
| 3. Tokenization, export and table view | the functions used below (nothing to change) |
| 4. Annotate a text | paste a text (or point to a `.txt`), save `<NAME>.bio.tsv` next to the notebook and show it as a table |
| 5. Annotate a folder of books | every `.txt` in `texts/` → `model_output/<same name>.bio.tsv`; `test_1893_REC` is already done and shared |
| 6. Look at a `.bio.tsv` | open any BIO file (e.g. the test files) as a table, without the model |

The table has one row per token: `sentence` (number of the sentence), `token`, and one column per layer with
the BIO labels, exactly as in the file. Three helpers to look at it:

- `annotated(bio)`: only the tokens with at least one label;
- `bio[bio["sentence"] == 5]`: one sentence;
- `label_counts(bio)`: how many spans of each label, per layer.

**File names.** Name the books `<id>_<year>_<GENRE>.txt` (e.g. `book50_1745_REC.txt`).
`bio_to_frame_tables.ipynb` reads book, year and genre from the name of the `.bio.tsv`, and it reads
**every** file in `model_output/`. That is why quick tests from section 4 are saved next to the notebook
and not there.

**Tokenization.** One sentence per non-empty line, also split after `.` `!` `?`; words and punctuation are
separate tokens. If the model was trained with a different tokenization, change `tokenize()` in section 3.

## Models' Hyperparamaters

| Parameter | Multitask setting |
|---|---|
| Head / decoders | 7 × `seq_bio` |
| Max length | 512 |
| Optimizer | AdamW, β = (0.9, 0.99) |
| Learning rate | 5 × 10⁻⁵ |
| LR schedule | Slanted triangular (0.3, 0.38) |
| Weight decay | 0.01 |
| Batch size | 32 |
| Epochs | 20 |
| Model selection | Span micro-F₁ |
| Seed | 42 |

## Other kinds of models

Everything goes through `model_adapter.py`, which only has to provide
`predict(sentences: list[list[str]]) -> list[list[{layer: label}]]`:

- **MaChAmp model** (`MACHAMP_DIR` set): works as it is. Columns and dataset are read from the model.
- **Full PyTorch model** with a `.predict(tokens)` method returning `{layer: [labels]}` or
  `[{layer: label}, ...]` (`MACHAMP_DIR = None`): works as it is.
- **Checkpoint dict** `{"model": ..., "tokenizer": ..., "id2label": ...}`: complete `_predict_with_model` in
  `model_adapter.py`. There is a commented example for a multi-head HuggingFace model.
- **state_dict only** (just the weights): you need the model class. Create it in `TorchPredictor.__init__`
  and call `model.load_state_dict(...)`.
