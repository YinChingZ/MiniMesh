"""Extend the frozen Public16 inputs with deterministic, pinned dataset rows."""
import gzip
import hashlib
import json
from pathlib import Path
import random
import subprocess
import sys

from scripts.run_gate3_cluster import MODELS, ROOT, load_tokenizer

WORK = Path(__file__).resolve().parent
BUDGET = 20 * 1024**2


def jsonlines(data):
    return [json.loads(line) for line in data.splitlines()]


def main():
    old = json.loads((ROOT / "configs/public_bench16.json").read_text())
    tokenizer = load_tokenizer(MODELS / "q8")
    sources = {}
    out = []
    used_bytes = 0
    for dataset in dict.fromkeys(p["dataset"] for p in old["prompts"]):
        anchors = [p for p in old["prompts"] if p["dataset"] == dataset]
        source = anchors[0]
        url = source["source_url"]
        data = subprocess.check_output(
            ["ssh", "-o", "BatchMode=yes", "mini04",
             "/usr/bin/curl --noproxy '*' -fLsS --connect-timeout 8 --max-time 60 "
             f"--max-filesize {BUDGET-used_bytes} '{url}'"],
            timeout=70,
        )
        used_bytes += len(data)
        assert used_bytes < BUDGET
        sources[dataset] = {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(),
                            "url": url, "revision": source["source_commit"]}
        if dataset == "HumanEval":
            rows = dict(enumerate(jsonlines(gzip.decompress(data))))
            def fields(r, n):
                return r["task_id"], r["prompt"], {"test": r["test"], "entry_point": r["entry_point"]}
        elif dataset == "GSM8K":
            rows = dict(enumerate(jsonlines(data)))
            def fields(r, n):
                return f"test/{n}", r["question"], {"gold_numeric_answer": r["answer"].rsplit("####", 1)[1].strip()}
        elif dataset == "MT-Bench":
            rows = dict(enumerate(jsonlines(data)))
            def fields(r, n):
                return str(r["question_id"]), r["turns"][0], {"category": r["category"]}
        else:
            rows = {r["row_idx"]: r["row"] for r in json.loads(data)["rows"]}
            def fields(r, n):
                return r["id"], "Summarize the following article.\n\n" + r["article"] + "\n\nSummary:", {}
        used = {a["row_index"] for a in anchors}
        for index, anchor in enumerate(anchors):
            i = anchor["row_index"]
            item_id, prompt, extra = fields(rows[i], i)
            assert item_id == anchor["item_id"], (dataset, item_id, anchor["item_id"])
            assert prompt == anchor["text"], (dataset, i, repr(prompt[-100:]), repr(anchor["text"][-100:]))
            assert tokenizer.encode(prompt) == anchor["input_ids"]
            out.append(dict(anchor, **extra, category_index=index))
        rng = random.Random(42)
        candidates = sorted(set(rows) - used)
        if dataset == "MT-Bench":
            strata = ("writing", "reasoning", "extraction", "stem", "coding", "stem")
            selection = []
            for category in strata:
                eligible = [n for n in candidates if rows[n]["category"] == category and n not in selection]
                selection.append(rng.choice(eligible))
        elif dataset == "CNN/DailyMail":
            eligible = [n for n in candidates if 500 <= len(tokenizer.encode(fields(rows[n], n)[1])) <= 900]
            selection = rng.sample(eligible, 6)
        else:
            selection = rng.sample(candidates, 6)
        for index, i in enumerate(selection, 4):
            item_id, prompt, extra = fields(rows[i], i)
            tokens = tokenizer.encode(prompt)
            out.append({"dataset": dataset, "source_commit": source["source_commit"], "source_url": url,
                        "row_index": i, "item_id": item_id, "text": prompt, "input_ids": tokens,
                        "input_tokens": len(tokens), "category_index": index, **extra})
    assert len(out) == 40
    cfg = {"seed": 42, "format": old["format"], "output_tokens": 128, "sources": sources,
           "sampling": "Gate 10 originals at indices 0–3 per dataset. Per-dataset Python Random(42), "
                       "sampling from sorted remaining row indices. MT-Bench samples one at a time without "
                       "replacement in writing/reasoning/extraction/STEM/coding/STEM. CNN/DailyMail uses "
                       "the pinned test rows 42–101 and conditions on complete formatted 500–900-token articles.",
           "downloaded_source_bytes": used_bytes, "prompts": out}
    target = Path(sys.argv[1])
    target.write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n")
    print(used_bytes, {dataset: [p["row_index"] for p in out if p["dataset"] == dataset] for dataset in sources})


if __name__ == "__main__":
    main()
