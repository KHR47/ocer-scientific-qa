"""A local language model that answers multiple-choice prompts."""

import numpy as np

from ocer.labels.prompts import SYSTEM, letters


def load_chooser(name: str, batch_size: int):
    """Return choose(prompts, n): the probability of each of the first n letters.

    Reading the letter probabilities takes one step per prompt. It is faster than
    writing text, can never return an invalid answer, and shows how sure the model is.
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    if not torch.cuda.is_available():
        raise SystemExit("The AI labeler needs a GPU. Choose one in Runtime > Change runtime type.")
    print(f"Loading {name} in 4-bit (the first time takes several minutes)")
    tokenizer = AutoTokenizer.from_pretrained(name, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(
        name, device_map={"": 0}, dtype=torch.float16,
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                               bnb_4bit_compute_dtype=torch.float16))
    model.eval()

    def choose(prompts: list[str], n: int) -> np.ndarray:
        ids = [tokenizer.encode(letter, add_special_tokens=False) for letter in letters(n)]
        if any(len(i) != 1 for i in ids):
            raise ValueError("This tokenizer does not store each letter as one token")
        texts = [tokenizer.apply_chat_template(
            [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
            tokenize=False, add_generation_prompt=True) for prompt in prompts]
        result = np.zeros((len(texts), n))
        # Similar lengths together, so little time is spent on padding.
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        for start in range(0, len(order), batch_size):
            batch = order[start:start + batch_size]
            inputs = tokenizer([texts[i] for i in batch], return_tensors="pt", padding=True,
                               add_special_tokens=False).to(model.device)
            with torch.inference_mode():
                logits = model(**inputs, use_cache=False, logits_to_keep=1).logits[:, -1]
            chosen = logits[:, [i[0] for i in ids]].float().softmax(-1)
            result[batch] = chosen.cpu().numpy()
        if not np.isfinite(result).all():
            raise ValueError("The model returned invalid numbers")
        return result

    return choose
