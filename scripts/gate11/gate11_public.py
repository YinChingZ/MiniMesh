"""Run the preregistered Pub40 factorial and repeated-prompt measurements."""
import random

from gate11_run import RAW, ROOT, read, save, trial
from scripts.run_gate3_cluster import MODELS, load_tokenizer

CONFIGS = (
    ("q8", "pp", "off"), ("q8", "tp", "decode_only"), ("q8", "k4", "decode_only"),
    ("q8", "k5", "decode_only"), ("moe", "pp", "off"), ("moe", "profile", "off"),
    ("moe", "k3", "off"), ("moe", "adaptive", "off"),
)
REPEATED = {("q8", "k4"), ("q8", "k5"), ("moe", "k3"), ("moe", "adaptive")}


def run():
    doc = read(ROOT / "configs/public_bench40.json")
    prompts = doc["prompts"]
    assert len(prompts) == 40
    tokenizer = load_tokenizer(MODELS / "q8")
    eos_ids = set(read(MODELS / "q8" / "generation_config.json")["eos_token_id"])
    order = list(range(40))
    random.Random(42).shuffle(order)

    def measure(i, model, mode, phase, r, diagnostic=True):
        prompt = prompts[i]
        record_top2 = diagnostic and model == "q8" and mode in ("pp", "tp")
        clean = "" if diagnostic else "_clean"
        label = f"C_{i:02}_{model}_{mode}_{r}{clean}"
        args = (label, model, mode, phase, prompt["input_ids"], 128)
        kwargs = dict(extra={"record_top2": record_top2},
                      meta={"trial": r, "prompt_index": i, "item_id": prompt["item_id"],
                            "dataset": prompt["dataset"], "category_index": prompt["category_index"],
                            "record_top2": record_top2})
        x = trial(*args, **kwargs)
        if x["status"] != "complete":
            x = trial(*args, **kwargs)
        if x["status"] != "complete":
            return
        tokens = x["ranks"][0]["generated_token_ids"]
        if record_top2:
            records = x["ranks"][-1]["top2_logit_records"]
            if len(records) != 128 or any(record[0] != token or record[0] == record[1] or record[2] < 0
                                         for record, token in zip(records, tokens, strict=True)):
                raise ValueError(f"top-two capture disagrees with generated IDs for {label}")
        stop_index = next((k for k, token in enumerate(tokens) if token in eos_ids), None)
        x["decoded_text"] = tokenizer.decode(tokens)
        x["decoded_to_first_eos"] = tokenizer.decode(tokens[:stop_index]) if stop_index is not None else x["decoded_text"]
        x["first_eos_1based"] = None if stop_index is None else stop_index+1
        save(RAW / "C" / f"{label}.json", x)

    for i in order:
        configs = list(CONFIGS)
        random.Random(42+i).shuffle(configs)
        for model, mode, phase in configs:
            calibrate = (model, mode) in (("q8", "pp"), ("q8", "tp"))
            if calibrate and i % 2:
                measure(i, model, mode, phase, 1, diagnostic=False)
            measure(i, model, mode, phase, 1)
            if calibrate and not i % 2:
                measure(i, model, mode, phase, 1, diagnostic=False)

    for i in order:
        if prompts[i]["category_index"] >= 2:
            continue
        repeated = [c for c in CONFIGS if c[:2] in REPEATED]
        for r in (2, 3):
            random.Random(42+100*i+r).shuffle(repeated)
            for model, mode, phase in repeated:
                measure(i, model, mode, phase, r)


if __name__ == "__main__":
    run()
