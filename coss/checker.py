"""The built-in checker: a small public model that judges whether a passage says a claim.

This is the only file that needs the extra packages. The first use downloads the model.
To use something else, write your own `checker(passage, claims)` and give it to `rank`.
"""

import warnings
from collections.abc import Sequence
from functools import lru_cache

MODEL = "cross-encoder/nli-deberta-v3-base"


@lru_cache(maxsize=1)
def load_model():
    """Load the model once and keep it. Uses a GPU if there is one."""
    try:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
    except ImportError as error:
        raise ImportError('the built-in checker needs some extra packages: pip install -e ".[model]"'
                          ", or pass your own checker to rank()") from error
    device = ("cuda" if torch.cuda.is_available()
              else "mps" if torch.backends.mps.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL).float().to(device).eval()
    return tokenizer, model


def built_in_checker(passage: str, claims: Sequence[str]) -> list[float]:
    """The model's probability that the passage says each claim."""
    tokenizer, model = load_model()
    import torch

    limit = min(tokenizer.model_max_length, model.config.max_position_embeddings)
    pairs = ([passage] * len(claims), list(claims))
    longest = max(len(ids) for ids in tokenizer(*pairs, verbose=False)["input_ids"])
    if longest > limit:
        warnings.warn("a passage is too long for the model, so its end was not read: "
                      f"{passage[:60]!r}...", stacklevel=2)
    batch = tokenizer(*pairs, padding=True, truncation=True, max_length=limit,
                      return_tensors="pt").to(model.device)
    with torch.no_grad():
        probabilities = torch.softmax(model(**batch).logits, dim=-1)
    column = {name.lower(): k for k, name in model.config.id2label.items()}["entailment"]
    return probabilities[:, column].tolist()
