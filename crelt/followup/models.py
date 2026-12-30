"""The instruction-tuned, deduplicated and smaller checkpoints of Experiment D (iv).

register() adds them to the registries of crelt.models and crelt.config in the
current process, so the runner, loader and generator work unchanged. The "_chat"
keys use the model's own chat template (crelt.followup.dialogue.CHAT_TEMPLATES);
the other keys use the plain "User:" / "Assistant:" format of the main study.
"""

from __future__ import annotations

# key: (Hub id, pinned revision, tuned from)
REGISTRY = {
    "gpt4allj_chat": ("nomic-ai/gpt4all-j",
                      "73c15208cb608be2949b7c6e4ba6d88f0176c267",
                      "EleutherAI/gpt-j-6B"),
    "pythiachat7b_chat": ("togethercomputer/Pythia-Chat-Base-7B",
                          "97aa918c383820e1a69f042801091d7deb996c20",
                          "EleutherAI/pythia-6.9b-deduped"),
    "oasst1_12b_chat": ("OpenAssistant/oasst-sft-1-pythia-12b",
                        "293df535fe7711a5726987fc2f17dfc87de452a1",
                        "EleutherAI/pythia-12b-deduped"),
    "gptjt6b": ("togethercomputer/GPT-JT-6B-v1",
                "f34aa35f906895602c1f86f5685e598afdea8051",
                "EleutherAI/gpt-j-6B"),
    "pythiachat7b": ("togethercomputer/Pythia-Chat-Base-7B",
                     "97aa918c383820e1a69f042801091d7deb996c20",
                     "EleutherAI/pythia-6.9b-deduped"),
    "oasst4_12b": ("OpenAssistant/oasst-sft-4-pythia-12b-epoch-3.5",
                   "626b8c140cfdedb119dfb78c626cd772283dee33",
                   "EleutherAI/pythia-12b-deduped"),
    "pythia69bdd": ("EleutherAI/pythia-6.9b-deduped",
                    "372b1c08d9b5b0fc18ce86bbf294930e26e66ed5", None),
    "pythia12bdd": ("EleutherAI/pythia-12b-deduped",
                    "39c1bd94f9dbe4ebd1d191f364cb33a2e5c47707", None),
    "gptneo1p3b": ("EleutherAI/gpt-neo-1.3B",
                   "dbe59a7f4a88d01d1ba9798d78dbe3fe038792c8", None),
    "gptneo2p7b": ("EleutherAI/gpt-neo-2.7B",
                   "e24fa291132763e59f4a5422741b424fb5d59056", None),
    "pythia1p4b": ("EleutherAI/pythia-1.4b",
                   "fedc38a16eea3bd36a96b906d78d11d2ce18ed79", None),
    "pythia2p8b": ("EleutherAI/pythia-2.8b",
                   "2a259cdd96a4beb1cdf467512e3904197345f6a9", None),
    "pythia2p8bdd": ("EleutherAI/pythia-2.8b-deduped",
                     "7d977fed8c4ce9649816af8cd5fe36a639cbe5b2", None),
}
# These ran on one GPU, the others sharded over two.
SINGLE = ("gptneo1p3b", "gptneo2p7b", "pythia1p4b", "pythia2p8b", "pythia2p8bdd")


def register() -> None:
    """Add the checkpoints to the registries of this process, at the study's
    batch size. Those in SINGLE run on one GPU, the others over the visible GPUs."""
    from crelt import config as C
    from crelt import models as M
    for key, (hf_id, revision, _) in REGISTRY.items():
        M.MODEL_NAMES[key] = hf_id
        M.MODEL_REVISIONS[key] = revision
        M.USES_DEVICE_MAP[key] = key not in SINGLE
        C.BATCH_SIZE[key] = 10
        C.KV_BUDGET_TOKENS[key] = None
    if not getattr(M.load_model, "_followup", False):
        original = M.load_model

        def load_model(model_key, *a, **kw):
            lm = original(model_key, *a, **kw)
            # The GPT4All-J checkpoint ships with use_cache=False. The study ran
            # it with the KV cache on, like every other model.
            lm.model.config.use_cache = True
            if getattr(lm.model, "generation_config", None) is not None:
                lm.model.generation_config.use_cache = True
            return lm
        load_model._followup = True
        M.load_model = load_model
