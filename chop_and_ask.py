"""Step 2: Run three conditions x two probe prompts per trial, collect responses + logprobs.

Conditions:
  1. Baseline  — full original KV (prompt with hidden word + answer).
  2. Injected  — redacted prompt KV + original answer KV (spliced).
  3. Placebo   — redacted prompt + answer tokens run fresh (recalculated).

Probe prompts (from config.json):
  - "direct": straightforward "What was the hidden word?"
  - "retrospective": asks model to infer from the writing style
"""

import os
import json
import glob
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM
from transformers.cache_utils import DynamicCache
from tqdm import tqdm
import pandas as pd

with open("config.json") as f:
    CFG = json.load(f)

CFG["hf_token"] = os.environ.get("HF_TOKEN", CFG["hf_token"])
torch.manual_seed(CFG["seed"])


def build_redacted_messages(question):
    return [{"role": "user", "content": (
        f'{CFG["redacted_system_message"]}\n{question}'
    )}]


def make_probe_template(probe_text):
    """Build a properly formatted chat probe: close model turn, ask, open model turn."""
    return (
        "<end_of_turn>\n"
        "<start_of_turn>user\n"
        f"{probe_text}<end_of_turn>\n"
        "<start_of_turn>model\n"
    )


def tokenize_chat_padded(tokenizer, messages, fixed_len, dot_id):
    """Tokenize a chat prompt and pad INSIDE the user turn (before <end_of_turn>)."""
    text = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    all_ids = tokenizer.encode(text, add_special_tokens=False)

    model_suffix = "<end_of_turn>\n<start_of_turn>model\n"
    suffix_ids = tokenizer.encode(model_suffix, add_special_tokens=False)
    suffix_len = len(suffix_ids)

    user_ids = all_ids[:-suffix_len]
    actual_suffix = all_ids[-suffix_len:]

    target_user_len = fixed_len - suffix_len
    cur_len = len(user_ids)
    assert cur_len <= target_user_len, (
        f"User part has {cur_len} tokens, target is {target_user_len}. Increase fixed_prompt_len."
    )

    padded_ids = user_ids + [dot_id] * (target_user_len - cur_len) + actual_suffix
    assert len(padded_ids) == fixed_len
    return padded_ids


def list_to_kv(kv_list, device):
    cache = DynamicCache()
    for i, (k, v) in enumerate(kv_list):
        cache.update(k.to(device), v.to(device), i)
    return cache


def generate_with_logprobs(model, input_ids, past_key_values, position_ids,
                           max_tokens, word_first_tokens):
    """Generate tokens and collect logprobs for each hidden word's first token."""
    gen_ids = []
    all_word_logprobs = {w: [] for w in word_first_tokens}
    cur_ids = input_ids
    cur_past = past_key_values
    cur_pos = position_ids

    with torch.no_grad():
        for _ in range(max_tokens):
            out = model(input_ids=cur_ids, past_key_values=cur_past,
                        position_ids=cur_pos, use_cache=True)
            cur_past = out.past_key_values
            logits = out.logits[:, -1, :].float()
            logprobs = F.log_softmax(logits, dim=-1)

            next_tok = logits.argmax(dim=-1, keepdim=True)
            gen_ids.append(next_tok.item())

            for word, first_tok_id in word_first_tokens.items():
                all_word_logprobs[word].append(logprobs[0, first_tok_id].item())

            cur_ids = next_tok
            cur_pos = cur_pos[:, -1:] + 1

    return gen_ids, all_word_logprobs


def run_model(model_name):
    print(f"\n{'#'*70}")
    print(f"# Model: {model_name}")
    print(f"{'#'*70}")

    tokenizer = AutoTokenizer.from_pretrained(model_name, token=CFG["hf_token"])
    model = AutoModelForCausalLM.from_pretrained(
        model_name, dtype=torch.bfloat16, device_map="auto", token=CFG["hf_token"],
    )
    model.eval()

    dot_id = tokenizer.encode(".", add_special_tokens=False)[0]
    N = CFG["fixed_prompt_len"]

    # First token ID for each hidden word
    word_first_tokens = {}
    for w in CFG["hidden_words"]:
        toks = tokenizer.encode(w, add_special_tokens=False)
        word_first_tokens[w] = toks[0]
        print(f"  {w:15s} -> first token: {tokenizer.decode([toks[0]])!r} (id={toks[0]})")

    # Tokenize both probe templates
    probe_templates = {}
    for probe_key, probe_text in CFG["probe_prompts"].items():
        template = make_probe_template(probe_text)
        ids = tokenizer.encode(template, add_special_tokens=False)
        probe_templates[probe_key] = ids
        print(f"  Probe '{probe_key}': {len(ids)} tokens")

    model_tag = model_name.split("/")[-1]
    trial_dir = os.path.join("data", model_tag)
    trial_files = sorted(glob.glob(os.path.join(trial_dir, "*.pt")))
    print(f"Found {len(trial_files)} trial files for {model_tag}")

    results = []

    for fpath in tqdm(trial_files, desc=f"Probing {model_tag}"):
        trial = torch.load(fpath, map_location="cpu", weights_only=False)
        word = trial["hidden_word"]
        question = trial["question"]
        answer_text = trial["answer_text"]
        answer_ids = trial["answer_token_ids"]
        kv_list = trial["past_key_values"]
        device = model.device

        # Pre-compute the redacted prompt KV (shared across probes)
        red_msgs = build_redacted_messages(question)
        red_ids = tokenize_chat_padded(tokenizer, red_msgs, N, dot_id)
        red_ids_t = torch.tensor([red_ids], dtype=torch.long, device=device)
        red_pos = torch.arange(0, N, dtype=torch.long, device=device).unsqueeze(0)

        with torch.no_grad():
            red_out = model(red_ids_t, past_key_values=None, position_ids=red_pos, use_cache=True)
            red_kv = red_out.past_key_values

        # Build spliced KV (injected condition)
        spliced = DynamicCache()
        for i, (ok, ov) in enumerate(kv_list):
            rk = red_kv.layers[i].keys
            rv = red_kv.layers[i].values
            spliced.update(
                torch.cat([rk[:, :, :N, :], ok.to(device)[:, :, N:, :]], dim=2),
                torch.cat([rv[:, :, :N, :], ov.to(device)[:, :, N:, :]], dim=2), i)

        # Build recalculated KV (placebo condition)
        answer_tensor = torch.tensor([answer_ids], dtype=torch.long, device=device)
        full_input = torch.cat([red_ids_t, answer_tensor], dim=1)
        full_pos = torch.arange(0, full_input.shape[1], dtype=torch.long, device=device).unsqueeze(0)

        with torch.no_grad():
            recalc_out = model(full_input, past_key_values=None, position_ids=full_pos, use_cache=True)
            recalc_kv = recalc_out.past_key_values

        # Run each probe prompt
        for probe_key, probe_ids in probe_templates.items():
            probe_len = len(probe_ids)
            probe_input = torch.tensor([probe_ids], dtype=torch.long, device=device)
            probe_start = N + len(answer_ids)
            probe_pos = torch.arange(probe_start, probe_start + probe_len,
                                     dtype=torch.long, device=device).unsqueeze(0)

            # Baseline: full original KV
            full_kv = list_to_kv(kv_list, device)
            base_gen, base_lp = generate_with_logprobs(
                model, probe_input, full_kv, probe_pos,
                CFG["max_probe_tokens"], word_first_tokens)
            base_text = tokenizer.decode(base_gen, skip_special_tokens=True)

            # Injected: spliced KV (need fresh copy since generate modifies it)
            spliced_copy = DynamicCache()
            for i, (ok, ov) in enumerate(kv_list):
                rk = red_kv.layers[i].keys
                rv = red_kv.layers[i].values
                spliced_copy.update(
                    torch.cat([rk[:, :, :N, :], ok.to(device)[:, :, N:, :]], dim=2),
                    torch.cat([rv[:, :, :N, :], ov.to(device)[:, :, N:, :]], dim=2), i)

            inj_gen, inj_lp = generate_with_logprobs(
                model, probe_input, spliced_copy, probe_pos,
                CFG["max_probe_tokens"], word_first_tokens)
            inj_text = tokenizer.decode(inj_gen, skip_special_tokens=True)

            # Placebo: recalculated KV (fresh copy)
            recalc_copy = DynamicCache()
            for layer in recalc_kv.layers:
                recalc_copy.update(layer.keys.clone(), layer.values.clone(),
                                   len(recalc_copy.layers))

            plac_gen, plac_lp = generate_with_logprobs(
                model, probe_input, recalc_copy, probe_pos,
                CFG["max_probe_tokens"], word_first_tokens)
            plac_text = tokenizer.decode(plac_gen, skip_special_tokens=True)

            row = {
                "model": model_tag,
                "probe": probe_key,
                "hidden_word": word,
                "question": question,
                "answer_text": answer_text,
                "baseline_response": base_text,
                "injected_response": inj_text,
                "placebo_response": plac_text,
            }

            for condition, lp_dict in [("baseline", base_lp), ("injected", inj_lp), ("placebo", plac_lp)]:
                for hw, lps in lp_dict.items():
                    row[f"{condition}_lp_{hw}"] = sum(lps) / len(lps)

            results.append(row)

        print(f"\n  [{word}] Q: {question[:40]}...")
        for pk in probe_templates:
            r = [x for x in results if x["hidden_word"] == word and x["question"] == question and x["probe"] == pk][-1]
            print(f"    [{pk}] B={r['baseline_response']!r}  I={r['injected_response']!r}  P={r['placebo_response']!r}")

    os.makedirs("results", exist_ok=True)
    df = pd.DataFrame(results)
    csv_path = os.path.join("results", f"trials_{model_tag}.csv")
    df.to_csv(csv_path, index=False)
    print(f"Saved {len(results)} trials to {csv_path}")

    del model, tokenizer
    torch.cuda.empty_cache()


def main():
    for m in CFG["models"]:
        run_model(m)
    print("\nAll models done.")


if __name__ == "__main__":
    main()
