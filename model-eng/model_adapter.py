"""
For each sentence, for each token, a dictionary {layer: BIO label}.
The layers are the ones of your TSV:
    FOOD_ENTITY, FOOD_ATTRIBUTES, DESCRIPTOR, COOKING_CREATION, PRESERVING, CURE
Multiple labels on the same token are separated by "|"
(e.g. "I-CURE_Patient|B-CURE_Affliction"), as in your file.

If your model is an object with a ready-made .predict(tokens) method,
it works without changing anything. Otherwise edit `_predict_with_model`
(there is a commented example for a HuggingFace model with one head per layer).
"""
from __future__ import annotations

import csv
from collections import Counter, defaultdict
from pathlib import Path

LAYERS = [
    "FOOD_ENTITY",
    "FOOD_ATTRIBUTES",
    "DESCRIPTOR",
    "COOKING_CREATION",
    "PRESERVING",
    "CURE",
]


# --------------------------------------------------------------------------
# Real model (.pt)
# --------------------------------------------------------------------------
class TorchPredictor:
    def __init__(self, model_path: str, device: str | None = None):
        import torch

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        obj = torch.load(model_path, map_location=self.device, weights_only=False)

        if isinstance(obj, dict) and "model" in obj:
            # checkpoint like {"model": ..., "id2label": ..., "tokenizer": ...}
            self.extra = obj
            obj = obj["model"]
        else:
            self.extra = {}

        if isinstance(obj, dict):
            raise RuntimeError(
                "The .pt file contains only a state_dict (the weights), not the model. "
                "To load it you need the model class: create an instance of your "
                "architecture in model_adapter.py, call model.load_state_dict(...) "
                "and assign it to self.model."
            )

        self.model = obj
        if hasattr(self.model, "eval"):
            self.model.eval()

    def predict(self, sentences):
        if hasattr(self.model, "predict"):
            return [self._normalize(self.model.predict(toks), len(toks)) for toks in sentences]
        return self._predict_with_model(sentences)

    def _predict_with_model(self, sentences):
        """
        To be adapted to your architecture. Example for a multi-head model
        with a HuggingFace tokenizer (one classification head per layer):

            tok = self.extra["tokenizer"]              # or AutoTokenizer.from_pretrained(...)
            id2label = self.extra["id2label"]          # {layer: {id: "B-..."}}
            out = []
            for words in sentences:
                enc = tok(words, is_split_into_words=True, return_tensors="pt",
                          truncation=True).to(self.device)
                with self.torch.no_grad():
                    logits = self.model(**enc)         # {layer: [1, seq, n_labels]}
                word_ids = enc.word_ids()
                rows = [dict.fromkeys(LAYERS, "O") for _ in words]
                seen = set()
                for i, w in enumerate(word_ids):
                    if w is None or w in seen:
                        continue
                    seen.add(w)
                    for layer in LAYERS:
                        idx = int(logits[layer][0, i].argmax())
                        rows[w][layer] = id2label[layer][idx]
                out.append(rows)
            return out
        """
        raise NotImplementedError(
            "Don't know how to query this model: add a .predict(tokens) method "
            "to the model or complete _predict_with_model in model_adapter.py."
        )

    @staticmethod
    def _normalize(pred, n):
        """Accepts {layer: [labels]} or [{layer: label}, ...]."""
        if isinstance(pred, dict):
            return [{l: pred.get(l, ["O"] * n)[i] for l in LAYERS} for i in range(n)]
        return [{l: row.get(l, "O") for l in LAYERS} for row in pred]


# --------------------------------------------------------------------------
# Demo mode: lexicon built from a BIO TSV (to try the interface)
# --------------------------------------------------------------------------
class LexiconPredictor:
    """Labels each token with its most frequent annotation in the example TSV.
    It is not a model: it only lets you see the interface working."""

    def __init__(self, tsv_path: str):
        counts: dict[str, dict[str, Counter]] = defaultdict(lambda: defaultdict(Counter))
        for sent in read_bio_tsv(tsv_path):
            for row in sent:
                key = row["token"].lower()
                for layer in LAYERS:
                    lab = row.get(layer, "O")
                    # the lexicon keeps the type, not the B/I position
                    counts[key][layer][strip_bio(lab)] += 1
        self.lex = {
            tok: {l: c.most_common(1)[0][0] for l, c in layers.items()}
            for tok, layers in counts.items()
        }

    def predict(self, sentences):
        out = []
        for toks in sentences:
            rows = []
            prev = {l: "O" for l in LAYERS}
            for t in toks:
                entry = self.lex.get(t.lower(), {})
                row = {}
                for l in LAYERS:
                    typ = entry.get(l, "O")
                    if typ == "O":
                        row[l] = "O"
                    else:
                        row[l] = ("I-" if prev[l] == typ else "B-") + typ
                    prev[l] = typ
                rows.append(row)
            out.append(rows)
        return out


def strip_bio(label: str) -> str:
    """'B-FOOD_LU|I-X' -> 'FOOD_LU|X' ; 'O' -> 'O'"""
    if label == "O":
        return "O"
    return "|".join(p[2:] if p[:2] in ("B-", "I-") else p for p in label.split("|"))


def read_bio_tsv(path: str):
    """Reads the TSV (header + token rows, sentences separated by an empty row)."""
    sentences, cur = [], []
    with open(path, encoding="utf-8") as f:
        header = f.readline().rstrip("\n").split("\t")
        for line in f:
            line = line.rstrip("\n")
            if not line.strip():
                if cur:
                    sentences.append(cur)
                    cur = []
                continue
            cells = line.split("\t")
            cells += ["O"] * (len(header) - len(cells))
            cur.append(dict(zip(header, cells)))
    if cur:
        sentences.append(cur)
    return sentences


# --------------------------------------------------------------------------
# MaChAmp model (machamp_cv pipeline: layered columns FRAME, FRAME__L1, ...)
# --------------------------------------------------------------------------
LAYER_SEP = "__L"


def _bio_spans(tags):
    """Simple BIO column -> [(start, end, type)]."""
    spans, cur = [], None
    for i, t in enumerate(tags):
        if t.startswith("I-") and cur and cur[2] == t[2:] and cur[1] == i - 1:
            cur[1] = i
            continue
        if cur:
            spans.append(tuple(cur))
            cur = None
        if t.startswith(("B-", "I-")):
            cur = [i, i, t[2:]]
    if cur:
        spans.append(tuple(cur))
    return spans


def _spans_to_cells(spans, n):
    """Like biocv.spans_to_cells: outer layer first, joined with '|'."""
    layers, ends = [], []
    for sp in sorted(set(spans), key=lambda s: (s[0], -s[1], s[2])):
        for li, e in enumerate(ends):
            if e < sp[0]:
                layers[li].append(sp)
                ends[li] = sp[1]
                break
        else:
            layers.append([sp])
            ends.append(sp[1])
    cells = [[] for _ in range(n)]
    for layer in layers:
        for s, e, typ in layer:
            cells[s].append(f"B-{typ}")
            for t in range(s + 1, e + 1):
                cells[t].append(f"I-{typ}")
    return ["|".join(c) if c else "O" for c in cells]


def _fix_hf_configs(model):
    """Model saved with another version of transformers: adds to the loaded
    configs the attributes the installed version expects
    (e.g. '_output_attentions'), taken from a fresh config of the same class."""
    try:
        from transformers import PretrainedConfig
    except ImportError:
        return
    seen = set()
    for mod in model.modules():
        cfg = getattr(mod, "config", None)
        if not isinstance(cfg, PretrainedConfig) or id(cfg) in seen:
            continue
        seen.add(id(cfg))
        try:
            fresh = type(cfg)()
        except Exception:
            continue
        added = [k for k in fresh.__dict__ if k not in cfg.__dict__]
        for k in added:
            cfg.__dict__[k] = fresh.__dict__[k]
        # old 'output_attentions' etc. without underscore -> new ones with underscore
        for k in added:
            if k.startswith("_") and k[1:] in cfg.__dict__:
                cfg.__dict__[k] = cfg.__dict__[k[1:]]
        if added:
            print(f"[compat] {type(cfg).__name__}: added {added}", flush=True)
    # attention layers saved with an older transformers lack this flag (set in __init__, which unpickling skips);
    # it only matters on CUDA with torch < 2.2
    patched = 0
    for mod in model.modules():
        if type(mod).__name__.endswith("SdpaSelfAttention") and "require_contiguous_qkv" not in mod.__dict__:
            mod.require_contiguous_qkv = False
            patched += 1
    if patched:
        print(f"[compat] {patched} attention layers: added require_contiguous_qkv=False", flush=True)


class MachampPredictor:
    """Loads the model only once (the MaChAmp code is needed) and uses
    MaChAmp's predict_with_paths. The columns and the dataset name are
    read from model.dataset_configs, so there is no need to specify them."""

    def __init__(self, model_path: str, machamp_dir: str, dataset: str | None = None,
                 device: str = "cpu"):
        import os
        import sys

        import torch

        model_path = str(Path(model_path).expanduser().resolve())  # before chdir
        mdir = Path(machamp_dir).expanduser().resolve()
        if not (mdir / "machamp" / "predictor" / "predict.py").exists():
            raise FileNotFoundError(f"{mdir} does not look like the MaChAmp folder (machamp/predictor/predict.py is missing)")
        sys.path.insert(0, str(mdir))
        os.chdir(mdir)  # some MaChAmp versions use relative paths
        from machamp.predictor.predict import predict_with_paths

        self.predict_with_paths = predict_with_paths
        self.device = device
        self.model = torch.load(model_path, map_location=device, weights_only=False)
        self.model.device = device
        _fix_hf_configs(self.model)

        cfgs = self.model.dataset_configs
        if dataset is None:
            if len(cfgs) > 1:
                raise RuntimeError(f"The model has several datasets, choose one with --dataset (DATASET in the notebook): {list(cfgs)}")
            dataset = next(iter(cfgs))
        self.dataset = dataset
        cfg = cfgs[dataset]
        self.word_idx = cfg.get("word_idx", 0)
        tasks = sorted(cfg["tasks"].items(), key=lambda kv: kv[1]["column_idx"])
        self.task_cols = [(name, t["column_idx"]) for name, t in tasks]
        self.n_cols = max([self.word_idx] + [c for _, c in self.task_cols]) + 1
        frames = []
        for name, _ in self.task_cols:
            fr = name.split(LAYER_SEP)[0]
            if fr not in frames:
                frames.append(fr)
        self.frames = frames
        print(f"MaChAmp: dataset={dataset}, columns={[n for n, _ in self.task_cols]}", flush=True)

    def predict(self, sentences):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            inp, out = Path(tmp) / "in.conll", Path(tmp) / "out.conll"
            with open(inp, "w", encoding="utf-8") as f:
                for toks in sentences:
                    for t in toks:
                        row = ["O"] * self.n_cols
                        row[self.word_idx] = t
                        f.write("\t".join(row) + "\n")
                    f.write("\n")
            self.predict_with_paths(self.model, str(inp), str(out), self.dataset, 32, False, self.device)
            layered, cur = [], []
            for line in out.read_text(encoding="utf-8").split("\n"):
                if not line.strip():
                    if cur:
                        layered.append(cur)
                        cur = []
                    continue
                cells = line.split("\t")
                if len(cells) != self.n_cols and line.startswith("#"):
                    continue
                cells += ["O"] * (self.n_cols - len(cells))
                cur.append(cells)
            if cur:
                layered.append(cur)

        if [len(s) for s in layered] != [len(s) for s in sentences]:
            raise RuntimeError("MaChAmp's output is not aligned with the input tokens.")

        preds = []
        for rows in layered:
            n = len(rows)
            by_frame = {fr: [] for fr in self.frames}
            for name, col in self.task_cols:
                by_frame[name.split(LAYER_SEP)[0]] += _bio_spans([r[col] for r in rows])
            cells = {fr: _spans_to_cells(sp, n) for fr, sp in by_frame.items()}
            preds.append([{l: cells[l][t] if l in cells else "O" for l in LAYERS} for t in range(n)])
        return preds


def load_predictor(model_path: str | None, demo_tsv: str | None,
                   machamp_dir: str | None = None, dataset: str | None = None):
    if model_path and not Path(model_path).exists():
        raise FileNotFoundError(f"Model not found: {Path(model_path).resolve()}")
    if model_path and not machamp_dir and Path("machamp/machamp/predictor").exists():
        machamp_dir = "machamp"  # repository cloned in the app's folder
    if model_path and machamp_dir:
        return (MachampPredictor(model_path, machamp_dir, dataset),
                f"MaChAmp model: {Path(model_path).name}")
    if model_path:
        return TorchPredictor(model_path), f"Model: {Path(model_path).name}"
    if demo_tsv and Path(demo_tsv).exists():
        return LexiconPredictor(demo_tsv), f"DEMO (lexicon from {Path(demo_tsv).name})"
    return None, "No model loaded"
