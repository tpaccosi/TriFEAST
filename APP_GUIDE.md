# Food Explorer

An interactive app for exploring a corpus of historical English texts (recipe books, household and preservation manuals, medical texts, travel writing) annotated for **food**: which foods are mentioned, how they are described, cooked, preserved and used as remedies, and how all of this changes **over time** and **across genres**.

## Running the app locally

1. Download the `food_explorer` folder to your computer (clone the repository, or *Code → Download ZIP* on GitHub).
2. The data file `df_food_clean_lemm.tsv` is zipped in the repository, unzip it before running the following code.
3. Open your terminal and run:

```bash
cd yourpath/food_explorer
pip install -r requirements.txt
streamlit run app.py
```

yourpath stands for wherever it is the food_explorer folder (lets say it is in Downloads the path is Downloads/food_explorer)
The app opens in your browser.

Put the data files in the same folder as the app:

| file | required | used for |
|---|---|---|
| `df_food_clean_lemm.tsv` | yes | the annotated sentences (see folder `data processing` for data format) |
| `metadata.tsv` | no | genre and title of each book (otherwise the genre is read from the book name, e.g. `book16__MED`) |
| `food_categories_mapping.tsv` | no | the **Food Categories** tab (term → category map) |

You can also upload them, or type their path, in the sidebar under **📁 Data**. For large files, use the
folder or the path: browser uploads are limited to 200 MB by default.

To end the session and close the browser use `Ctrl+C`.

## The basics

Every sentence in the corpus can contain food terms in different **roles**:

| role | what it means | example |
|---|---|---|
| **Food (mentioned)** | any mention of a food | *take some **salt**…* |
| **Remedy** (`CURE_Food_Treatment`) | the food is used to treat something | *…**rhubarb** is good for the stomach* |
| **Preserved** (`PR_Food_Patient`) | the food is being preserved | *to pot **beef**…* |
| **Preserving medium** (`PR_Medium`) | what it is preserved in / with | *…cover it with **brine*** |
| **Ingredient / product** (cooking) | what goes into a dish / the dish that comes out | ***flour** … to make a **pudding*** |

Around the foods, the annotation also marks **descriptors** (*fresh*, *bitter*, *dried*…), **verbs** (*boil*,
*pickle*, *roast*…) and **afflictions** (*cough*, *fever*, *scurvy*…).

Terms are normalized before counting: lowercase, simple singular (*oranges → orange*), historical spellings merged
(long `ſ`, variant forms). So `Saltes`, `salts` and `ſalt` are all counted as **salt**.

### Sidebar: what you are looking at

The sidebar filters apply to **every tab**:

- **Years** and **Genres**: restrict the corpus (e.g. only 1650–1750, only recipe books and medical texts).
  Below the filters you always see how many sentences and books are currently selected.
- **Max. sentences per book**: keep at most this many sentences of each book (a fixed random sample, the
  same every time), so that a few very long books do not dominate. `0` = all sentences. It applies to every
  tab. In our corpus one medical book holds 66% of the medical sentences; with a cap of 2,000 it drops to 17%.
- **Period width**: how years are grouped in the charts over time (1, 5, 10, 25, 50 or 100 years).
- **Measure**: *per 1000 sentences* (default), *per 1000, books weighted equally* or *raw counts*. Per 1000 is
  usually what you want: periods and genres with more text don't automatically look "richer".
  *Books weighted equally* computes the rate in each book and then averages it over the books, so a long book
  counts as much as a short one (books with fewer than 20 sentences in the period or genre are left out of the
  average, their rates are too noisy). Use it to check whether a trend is shared or comes from one book.
  Hovering over a point of a chart over time shows in how many of the period's books the term occurs.
- **Moving average**: each point becomes the average of its period and the neighbouring ones, so isolated
  spikes (e.g. one book talking a lot about a food) are flattened and the general trend is easier to see.
  `1` = no smoothing, `3` = a good compromise, `5–7` = very smooth lines but short-term changes get lost.
  The window counts **periods**, not years: with 10-year periods and a value of 3, each point covers ~30 years.
- **Min. sentences per period**: periods with too little text are dropped instead of producing noisy spikes.
- **Min. books per period**: periods with fewer books are dropped: with one or two books, a "trend" is the
  habit of an author.

## What you can explore

### 🔎 One food — everything about a single food

Pick a food from the list (the number in brackets is how many sentences it occurs in) or type any word in the
free box. You get:

- **Key figures**: sentences, books, frequency per 1000 sentences, and what share of its mentions are as a
  remedy or as a preserved food.
- **Over time, by role**: is it mentioned more and more? Is it used as a remedy in one period and only as an
  ingredient later?
- **Over time, by genre**: one line per genre.
- **Genre × role heatmap**: where the food lives (e.g. remedy in medical texts, ingredient in recipe books).
- **What it occurs with**: the descriptors, verbs, diseases, other foods… that appear in the same sentences.
  Two measures:
  - *frequency*: the most common companions;
  - *specificity (log-odds)*: the companions that are **typical** of this food compared with the rest of the
    corpus (filters out words that are frequent everywhere, like *good* or *take*).
- **How it is described over time**: for one label (descriptors, verbs, diseases, other foods…), a heatmap
  term × period: which words accompany the food in each period, as % of its sentences in that period (or raw
  counts). E.g. whether *sugar* is described with medical words in earlier periods and with taste words later.
  Periods where the food is too rare are dropped (*Min. sentences of the food per period*).
- **Sentences**: the actual text, with book, genre and year. You can filter with a regex, sort by year, and
  download all of them as TSV.

### 📈 Compare foods — several foods side by side

Choose a set of foods (default: meat, sugar, salt, pepper, oil, vinegar, ginger) and a role:

- one line per food over time;
- a food × genre heatmap;
- for each food, **frequency vs use as a remedy**: two lines on the same chart, to see whether a food stops
  being medicine while staying common in the kitchen (or the reverse);
- the table of values, downloadable.

### 🕸️ Food network — which foods go together

A map of the foods that occur **in the same sentences**. Each dot is a food (bigger = more frequent), each line a
strong link; foods that are often used together end up close to each other and form **groups**: e.g. the sweet
spices (sugar, cinnamon, nutmeg, mace…), the ingredients of pickles and brines (salt, vinegar, pepper…), the
foods of a remedy.

- **Role**: build the network on any mention, or only on remedies, preserved foods, ingredients…
- **Foods**: how many of the most frequent foods to include (15–150).
- **Link strength**:
  - *association (PMI)* (default): how much more often two foods occur together than expected by chance. Best
    for finding groups;
  - *overlap (Jaccard)*: share of sentences they have in common;
  - *raw co-occurrences*: simple counts. Very frequent foods (salt, water, sugar) end up linked to everything.
- **Links per food** and **Min. sentences together**: keep only the strongest and most reliable links, so the
  picture stays readable.
- **Color by**: *groups* found automatically from the links, the *genre* where each food is most typical, or
  the *food category* (if the category map is loaded).
- **Focus on one food**: only that food, its 20 closest companions and the links among them.
- Below the map: the **strongest links** (downloadable), and for any pair the **sentences where both foods
  occur**, to check what the link actually means.

Like all the other tabs, the network follows the sidebar filters: move the **Years** slider or change the
**Genres** to see how the groups change (e.g. medical texts vs recipe books, 17th vs 18th century).

### 🏆 Rankings — what is most frequent / most typical

Choose **any label** (foods, remedies, preserved foods, media, ingredients, products, diseases, verbs,
descriptors…) and get the top N terms:

- for the whole selection, or **split** by century, genre or period (one panel each, side by side);
- as *frequency* or as *characteristic terms* (log-odds: what is typical of that century / genre / period
  compared with the others);
- a summary table with `term (occurrences · books)`: a term that is frequent but occurs in only one book is
  probably a quirk of that book, not a trend.

### 🩺 Cure — foods as remedies

- **Remedy × disease heatmap**: which foods are used for which afflictions (same sentence). Choose how many rows
  and columns, or pick specific foods. With *% per row*, each food shows how its remedy uses are distributed
  across diseases.
- **One disease**: pick an affliction to see which foods are prescribed for it and how often it appears over time.

### 🍳 Cooking — what is made with what

- **Ingredient × product heatmap**: which ingredients are used for which dishes (same sentence): what is made
  with flour, eggs, butter… Choose how many rows and columns, or pick specific ingredients. With *% per row*,
  each ingredient shows how its uses are distributed across dishes.
- **Start from an ingredient**: the dishes made with it, the cooking verbs used (boil, bake, beat…), how its
  dishes change period by period (heatmap), its trend over time, and the sentences (downloadable).
- **Start from a product**: the same, the other way round: the ingredients of a dish (e.g. *pudding*, *cake*)
  and how the recipe changes over time.

### 🫙 Preservation — what is preserved, in what, and how

Three ways in:

- **Start from a food** (preserved): what it is preserved in or with (salt, brine, vinegar, sugar, fat…), with
  which verbs (pot, pickle, dry, salt…), how this changes period by period (heatmap media × period) and by genre;
  plus the sentences, downloadable.
- **Start from a medium**: which foods are preserved in it, and when.
- **Overview**: preserved food × medium heatmap, and how media and preserved foods change over time.

### 📚 Genres — how the corpus is made up

- Table per genre: books, sentences, time span, and the share of the largest book (to spot genres dominated by
  a single text).
- Books plotted on a timeline (bubble size = length).
- Corpus composition period by period.
- How present each frame (cure, preservation, cooking, descriptors…) is in each genre.
- **Characteristic terms of each genre** for any label: e.g. which foods, verbs or diseases are most typical of
  medical texts compared with recipe books.

### 🧺 Food Categories — the bigger picture

Single foods are many and sparse. Here each food is grouped into a **category** (vegetables, fruit, meat, fish,
herbs & spices, dairy…), for any role:

- mentions per category;
- **presence** over time (sentences with the category) and **composition** over time (% of food mentions per
  category: does the share of spices rise or fall?);
- food mix by genre;
- the most frequent terms inside one category (useful to check what a category actually contains).

### 📉 Long tail — head, mid and tail

Most terms occur only once or a few times. This tab splits the terms of any label into three **zones**, by their
share of the occurrences (sentences) in the current selection, most frequent first:

- **head**: the few terms that make up the first 50% of the occurrences;
- **mid**: the next ones, up to 80% (the head/tail boundary of `long_tail_exploration.ipynb`);
- **tail**: all the rest. Terms with fewer than 5 sentences are always tail.

The three thresholds can be changed at the top of the tab. You get:

- **terms and occurrences per zone**, with the number of hapax, of terms found in one book only, and the median
  number of books per term;
- **rank × frequency** (log–log) and **frequency × books**: rare terms found in many books (*shared rarities*)
  versus terms of a single book (*author's quirks*);
- **zones over time and by genre**: what share of the label's occurrences falls in the head, mid and tail;
- **the terms of each zone** as tables (sentences, books, genres, first and last year, main book and its share,
  dispersion: Juilland's *D*, 1 = evenly spread over the books, 0 = all in one), filterable (shared rarities,
  one-book terms, hapax, regex) and downloadable;
- for food mentions, **rare in general, common in a role**: terms in the tail of the generic mentions that are
  head or mid as remedies, preserved foods, preserving media, ingredients or products;
- **the sentences** of any term, with the sentences before and after.

Like every tab, it follows the sidebar filters, including the cap of sentences per book.

## Example: *salt*

1. **🔎 One food** → choose **salt**.
   The key figures tell you in how many sentences and books it occurs, and what share of those are as a preserved
   food or as a remedy. The *by role* chart shows whether salt appears mostly as a generic mention or as an
   ingredient; the *by genre* chart shows where it is most frequent.
2. Still in **One food**, under **What it occurs with**, switch to *specificity*. The **verbs** panel shows the
   actions typical of salt (e.g. preserving verbs rather than generic cooking verbs), the **descriptors** panel
   how it is described, the **other foods** panel what it is typically combined with.
3. Under **How it is described over time**, choose the verbs: do the actions around salt change from one period
   to the next?
4. Scroll to **Sentences**, type `brine|pickle` in the regex filter and sort by *year ↑* to read the oldest
   passages first. Download them as TSV if you need them for close reading.
5. Salt is often not the thing preserved but **what you preserve with**: go to **🫙 Preservation** → *a medium*
   → **salt**. You see which foods are salted (meat, fish, butter…), how this changes over time, and which
   verbs are used.
6. Compare with the alternatives: **📈 Compare foods** → salt, sugar, vinegar, with role *Preserving medium*.
   One line each: does sugar gain ground on salt in later periods?
7. Narrow the question: in the sidebar keep only the **preservation** and **household** genres, or move the
   **Years** slider to a single century. Every chart updates to the new selection.
8. **🕸️ Food network** → *Focus on one food* → **salt**: the foods it is used with, grouped. Pick a pair
   (e.g. salt + beef) to read the sentences behind the link.
9. Finally, **🏆 Rankings** → label *Preserving medium*, split by *century*, measure *characteristic terms*:
   which media are typical of each century.

The same path works for any food: e.g. *ginger* (spice → remedy), *lemon* (remedy for scurvy), *beef* (as a
preserved food). For cooking, try *flour* or *egg* as an ingredient in **🍳 Cooking**, or *pudding*
as a product, to see how a dish is made in different periods.

## Notes

- `app.py` needs `core.py`, `normalization.py`, `network.py`, `longtail.py` and `style.py` in the same folder.
- The look (colors, fonts, chart style, header) is in `style.py`; the widget colors are in `.streamlit/config.toml`. Logos go in `assets/`, shown side by side at the top right.

- The normalization (`normalization.py`) works with also variant lists (`VARIANTS`, `FUNCTION_WORDS`, …) and you can change them directly in the file.
- All associations ("occurs with", food × disease, food × medium) are computed **at sentence level**: two terms
  are associated if they appear in the same sentence.
- Few books per genre: a single long book can weigh a lot. Always check the *books* column and the share of the
  largest book before reading a pattern as a genre trend.