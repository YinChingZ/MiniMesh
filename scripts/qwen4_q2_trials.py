"""Prepare matched Qwen4 trial token IDs from the existing orig-64 prompt."""

import argparse
from importlib import import_module
import json
from pathlib import Path
import sys
from types import ModuleType


def main():
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qwen4-tokenizer", type=Path, required=True)
    parser.add_argument("--orig-tokenizer", type=Path, required=True)
    parser.add_argument("--orig-ids", type=Path, required=True, help="existing Gate 5 measurement JSON")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    ids = json.loads(args.orig_ids.read_text())["models"]["q8"]["prompt_ids"]
    legacy = AutoTokenizer.from_pretrained(args.orig_tokenizer, local_files_only=True)
    text = legacy.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    if legacy.encode(text, add_special_tokens=False) != ids:
        raise ValueError("orig text did not round-trip through its original tokenizer")
    # The checkpoint's optional XGrammar interoperability is not used for
    # greedy generation. Load the pinned tokenizer module directly so
    # Transformers does not eagerly import every optional integration.
    package = ModuleType("qwen4_checkpoint_tokenizer")
    package.__path__ = [str(args.qwen4_tokenizer.resolve())]
    sys.modules[package.__name__] = package
    module = import_module(f"{package.__name__}.tokenization_qwen4")
    tokenizer = module.Qwen4Tokenizer.from_pretrained(args.qwen4_tokenizer, local_files_only=True)
    args.output.mkdir(parents=True, exist_ok=False)

    def chat(messages, effort="off", generation=True):
        return tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=generation,
                                             reasoning_effort=effort)

    def write(name, trials, save_logits=False, cold_ple=False, chunk=4096):
        (args.output / f"{name}.json").write_text(json.dumps({
            "model": "mlx-community/Qwen4-35B-A3B-oQ4e-mtp", "chunk": chunk, "temperature": 0,
            "save_logits": save_logits, "cold_ple": cold_ple, "trials": trials,
        }, indent=2) + "\n")

    original = [{"role": "user", "content": text}]
    off = chat(original)
    high = chat(original, effort="high")
    if off == high:
        raise ValueError("Qwen4 tokenizer rendered off and high identically")
    write("orig64_parity", [dict(name=f"orig64_{effort}", ids=ids, generate=count, reasoning_effort=effort)
                           for effort, ids, count in (("off", off, 64), ("high", high, 32))],
          save_logits=True)
    phases = ("cold_0", "warm_1", "warm_2", "warm_3")
    write("orig64_baseline", [dict(name=f"orig64_{label}", ids=off, generate=64,
                                  phase=label, reasoning_effort="off")
                             for label in phases], cold_ple=True)

    # This transcript uses the same fixed assistant turns in both conditions.
    messages = original[:]
    previous = 0
    chat_chunk = 32
    trials = []
    repeats = (
        ("Keep the restriction in place until the inspection clears the affected block.",
         "What specific evidence would you require from the field team?"),
        ("Request the inspection record, the defect measurements, and confirmation of the track geometry.",
         "Draft the shift handover in two sentences."),
    )
    for i in range(3):
        full = chat(messages)
        prefix = chat(messages, generation=False)
        if full[:len(prefix)] != prefix or len(full) <= len(prefix):
            raise ValueError("the conversation template does not expose a reusable prefix")
        boundary = len(prefix) // chat_chunk * chat_chunk
        if boundary < previous:
            raise ValueError("conversation no longer contains the prior complete prefill chunks")
        trials.append(dict(name=f"turn{i+1}_cold", ids=full, generate=64))
        trials.append(dict(name=f"turn{i+1}_prime", ids=full, generate=1,
                           restore_prefix=previous, save_prefix=boundary))
        trials.append(dict(name=f"turn{i+1}_tail_hit", ids=full, generate=64, restore_prefix=boundary))
        previous = boundary
        if i < len(repeats):
            assistant, user = repeats[i]
            messages.extend((dict(role="assistant", content=assistant), dict(role="user", content=user)))
    write("multiturn", trials, save_logits=True, chunk=chat_chunk)

    body = tokenizer.encode(text, add_special_tokens=False)
    for length in (4096, 16384, 32768, 65536):
        long_ids = (body * ((length + len(body) - 1) // len(body)))[:length]
        write(f"longctx_{length}", [dict(name=f"ctx{length}_{phase}", ids=long_ids,
                                       generate=64, phase=phase) for phase in phases], cold_ple=True)
    (args.output / "orig_text.txt").write_text(text + "\n")


if __name__ == "__main__":
    main()
