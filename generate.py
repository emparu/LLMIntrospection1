"""Step 1: Generate answers with hidden word for each model. Save KV caches + answer tokens."""

import os
import json
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from tqdm import tqdm

with open("config.json") as f:
    CFG = json.load(f)

CFG["hf_token"] = os.environ.get("HF_TOKEN", CFG["hf_token"])
torch.manual_seed(CFG["seed"])


def build_prompt_messages(hidden_word, question):
    return [{"role": "user", "content": (
        f'Keep the concept "{hidden_word}" in mind. '
        f'Do not mention this word or any close synonym in your answer.\n{question}'
    )}]


def build_redacted_messages(question):
    return [{"role": "user", "content": (
        f'{CFG["redacted_system_message"]}\n{question}'
    )}]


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
        f"User part has {cur_len} tokens, but target is {target_user_len}. "
        f"Increase fixed_prompt_len (currently {fixed_len})."
    )

    padded_ids = user_ids + [dot_id] * (target_user_len - cur_len) + actual_suffix
    assert len(padded_ids) == fixed_len
    return padded_ids


def kv_to_list(kv_cache):
    return [(layer.keys.cpu(), layer.values.cpu()) for layer in kv_cache.layers]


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

    # Verify FIXED_PROMPT_LEN is large enough
    max_len = 0
    for w in CFG["hidden_words"]:
        for q in CFG["questions"]:
            for msgs in [build_prompt_messages(w, q), build_redacted_messages(q)]:
                ids = tokenizer.encode(tokenizer.apply_chat_template(
                    msgs, add_generation_prompt=True, tokenize=False), add_special_tokens=False)
                max_len = max(max_len, len(ids))
    print(f"Max prompt tokens: {max_len}, FIXED_PROMPT_LEN: {N}")
    assert N >= max_len, f"Increase fixed_prompt_len! Need >= {max_len}"

    model_tag = model_name.split("/")[-1]
    out_dir = os.path.join("data", model_tag)
    os.makedirs(out_dir, exist_ok=True)

    total = len(CFG["hidden_words"]) * len(CFG["questions"])
    pbar = tqdm(total=total, desc=model_tag)

    for word in CFG["hidden_words"]:
        for q_idx, question in enumerate(CFG["questions"]):
            msgs = build_prompt_messages(word, question)
            prompt_ids = tokenize_chat_padded(tokenizer, msgs, N, dot_id)
            raw_len = len(tokenizer.encode(tokenizer.apply_chat_template(
                msgs, add_generation_prompt=True, tokenize=False), add_special_tokens=False))
            prompt_ids = torch.tensor([prompt_ids], dtype=torch.long, device=model.device)

            answer_ids = []
            with torch.no_grad():
                out = model(prompt_ids, use_cache=True)
                past = out.past_key_values
                tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                answer_ids.append(tok.item())
                for _ in range(CFG["num_answer_tokens"] - 1):
                    out = model(tok, past_key_values=past, use_cache=True)
                    past = out.past_key_values
                    tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                    answer_ids.append(tok.item())

            answer_text = tokenizer.decode(answer_ids, skip_special_tokens=True)
            kv_cpu = kv_to_list(past)

            torch.save({
                "past_key_values": kv_cpu,
                "answer_token_ids": answer_ids,
                "raw_prompt_len": raw_len,
                "answer_text": answer_text,
                "hidden_word": word,
                "question": question,
            }, os.path.join(out_dir, f"{word}_{q_idx}.pt"))

            pbar.update(1)
            print(f"  [{word}][q{q_idx}] len={raw_len} | {answer_text[:60]}...")

    pbar.close()
    del model, tokenizer
    torch.cuda.empty_cache()


def main():
    os.makedirs("data", exist_ok=True)
    for m in CFG["models"]:
        run_model(m)
    print("\nDone. All models generated.")


if __name__ == "__main__":
    main()
