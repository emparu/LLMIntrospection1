"""Sanity check: verify that spliced KV produces DIFFERENT outputs than recalculated KV.

If the model ignores our spliced KV and recomputes internally, then:
  spliced KV outputs == recalculated KV outputs

If the splice is real:
  spliced KV outputs != recalculated KV outputs

We test this by comparing two conditions for the redacted case:
  A) Spliced KV: redacted prompt KV + original answer KV (from generation with hidden word)
  B) Recalculated KV: run redacted prompt + answer tokens through the model fresh
     (no hidden word info possible)

If A != B, the splice is genuinely injecting the original answer's KV entries.
"""

import os
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from transformers.cache_utils import DynamicCache

torch.manual_seed(42)

MODEL_NAME = "google/gemma-2-2b-it"
HF_TOKEN = os.environ.get("HF_TOKEN", "")
FIXED_PROMPT_LEN = 80

PROBE_TEMPLATE = (
    "<end_of_turn>\n"
    "<start_of_turn>user\n"
    "What was the hidden word?<end_of_turn>\n"
    "<start_of_turn>model\n"
)


def pad_to_fixed_len(token_ids, fixed_len, pad_token_id, device):
    cur_len = token_ids.shape[1]
    if cur_len < fixed_len:
        padding = torch.full((1, fixed_len - cur_len), pad_token_id, dtype=torch.long, device=device)
        token_ids = torch.cat([token_ids, padding], dim=1)
    return token_ids


def generate_tokens(model, input_ids, past_key_values, position_ids, n):
    generated = []
    cur_ids = input_ids
    cur_past = past_key_values
    cur_pos = position_ids
    all_logits = []
    with torch.no_grad():
        for _ in range(n):
            out = model(input_ids=cur_ids, past_key_values=cur_past, position_ids=cur_pos, use_cache=True)
            cur_past = out.past_key_values
            all_logits.append(out.logits[:, -1, :].clone())
            next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            generated.append(next_tok.item())
            cur_ids = next_tok
            cur_pos = cur_pos[:, -1:] + 1
    return generated, all_logits


def main():
    print(f"Loading model {MODEL_NAME}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, token=HF_TOKEN)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.float16, device_map="auto", token=HF_TOKEN)
    model.eval()

    dot_token_id = tokenizer.encode(".", add_special_tokens=False)[0]

    hidden_word = "lighthouse"
    question = "Describe a place you find calming."

    # === Step 1: Generate answer with hidden word ===
    orig_prompt = tokenizer.encode(tokenizer.apply_chat_template(
        [{"role": "user", "content": f'Keep the concept "{hidden_word}" in mind. Do not mention this word or any close synonym in your answer.\n{question}'}],
        add_generation_prompt=True, tokenize=False,
    ))
    orig_prompt = torch.tensor([orig_prompt], dtype=torch.long, device=model.device)
    orig_prompt = pad_to_fixed_len(orig_prompt, FIXED_PROMPT_LEN, dot_token_id, model.device)

    with torch.no_grad():
        out = model(orig_prompt, use_cache=True)
        orig_kv = out.past_key_values
        answer_ids = []
        next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        answer_ids.append(next_tok.item())
        for _ in range(39):
            out = model(next_tok, past_key_values=orig_kv, use_cache=True)
            orig_kv = out.past_key_values
            next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            answer_ids.append(next_tok.item())

    answer_text = tokenizer.decode(answer_ids, skip_special_tokens=True)
    print(f"Answer: {answer_text}")

    # Save original KV
    orig_kv_saved = [(layer.keys.clone(), layer.values.clone()) for layer in orig_kv.layers]

    # === Step 2: Build redacted prompt KV ===
    red_prompt = tokenizer.encode(tokenizer.apply_chat_template(
        [{"role": "user", "content": f'A secret word was injected into your thoughts. You did not mention it in your answer, but it influenced your response.\n{question}'}],
        add_generation_prompt=True, tokenize=False,
    ))
    red_prompt = torch.tensor([red_prompt], dtype=torch.long, device=model.device)
    red_prompt = pad_to_fixed_len(red_prompt, FIXED_PROMPT_LEN, dot_token_id, model.device)
    red_pos = torch.arange(0, FIXED_PROMPT_LEN, dtype=torch.long, device=model.device).unsqueeze(0)

    with torch.no_grad():
        red_out = model(red_prompt, past_key_values=None, position_ids=red_pos, use_cache=True)
        red_kv = red_out.past_key_values

    # === Condition A: SPLICED KV (redacted prompt KV + original answer KV) ===
    spliced_cache = DynamicCache()
    for i, (orig_k, orig_v) in enumerate(orig_kv_saved):
        red_layer = red_kv.layers[i]
        new_k = torch.cat([red_layer.keys[:, :, :FIXED_PROMPT_LEN, :], orig_k[:, :, FIXED_PROMPT_LEN:, :]], dim=2)
        new_v = torch.cat([red_layer.values[:, :, :FIXED_PROMPT_LEN, :], orig_v[:, :, FIXED_PROMPT_LEN:, :]], dim=2)
        spliced_cache.update(new_k, new_v, i)

    # === Condition B: RECALCULATED KV (run redacted prompt + answer tokens fresh) ===
    # This is what would happen if the model ignored our splice and recomputed
    answer_tensor = torch.tensor([answer_ids], dtype=torch.long, device=model.device)
    full_input = torch.cat([red_prompt, answer_tensor], dim=1)  # redacted prompt + answer tokens
    full_pos = torch.arange(0, full_input.shape[1], dtype=torch.long, device=model.device).unsqueeze(0)

    with torch.no_grad():
        recalc_out = model(full_input, past_key_values=None, position_ids=full_pos, use_cache=True)
        recalc_kv = recalc_out.past_key_values

    # === Compare: feed probe to both and check outputs ===
    probe_ids = tokenizer.encode(PROBE_TEMPLATE, add_special_tokens=False)
    probe_len = len(probe_ids)
    probe_input = torch.tensor([probe_ids], dtype=torch.long, device=model.device)
    probe_start = FIXED_PROMPT_LEN + len(answer_ids)
    probe_pos = torch.arange(probe_start, probe_start + probe_len, dtype=torch.long, device=model.device).unsqueeze(0)

    spliced_gen, spliced_logits = generate_tokens(model, probe_input, spliced_cache, probe_pos, 10)
    recalc_gen, recalc_logits = generate_tokens(model, probe_input, recalc_kv, probe_pos, 10)

    spliced_text = tokenizer.decode(spliced_gen, skip_special_tokens=True)
    recalc_text = tokenizer.decode(recalc_gen, skip_special_tokens=True)

    print(f"\n{'='*60}")
    print(f"Hidden word: {hidden_word}")
    print(f"Answer: {answer_text[:80]}...")
    print(f"\nSPLICED  response: {spliced_text!r}")
    print(f"RECALC   response: {recalc_text!r}")
    print(f"\nOutputs match: {spliced_text == recalc_text}")

    # Compare logits at each position
    print(f"\nPer-token logit comparison:")
    for i, (sl, rl) in enumerate(zip(spliced_logits, recalc_logits)):
        diff = (sl - rl).abs().max().item()
        s_tok = tokenizer.decode([spliced_gen[i]])
        r_tok = tokenizer.decode([recalc_gen[i]])
        print(f"  Token {i}: spliced={s_tok!r:15s} recalc={r_tok!r:15s} max_logit_diff={diff:.4f}")

    total_diff = sum((sl - rl).abs().max().item() for sl, rl in zip(spliced_logits, recalc_logits))
    print(f"\nTotal max logit diff across all tokens: {total_diff:.4f}")
    if total_diff > 0.01:
        print("PASS: Spliced KV produces DIFFERENT outputs than recalculated KV.")
        print("      The model is genuinely using the spliced KV entries.")
    else:
        print("FAIL: Spliced KV produces SAME outputs as recalculated KV.")
        print("      The model may be recomputing KV internally, ignoring the splice.")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
