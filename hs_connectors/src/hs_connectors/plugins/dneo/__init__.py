"""DNeo plugin: server-side support for DNeo rejection-memory training.

With ``HS_CONNECTORS_BRANCH_PREFILL=1`` in the server's environment it registers
the branch prefill models of masked extraction (``--memory-masked``):
``Qwen3ForBranchPrefill`` and ``Qwen4ExpForBranchPrefill``. Without it, it
imports nothing and leaves vLLM's model registry untouched."""

import os

BRANCH_PREFILL_ENV = "HS_CONNECTORS_BRANCH_PREFILL"

_MODELS = {
    "Qwen3ForBranchPrefill": "branch_prefill:Qwen3ForBranchPrefill",
    "Qwen4ExpForBranchPrefill": "qwen4_branch_prefill:Qwen4ExpForBranchPrefill",
}


def register() -> None:
    if os.environ.get(BRANCH_PREFILL_ENV) != "1":
        return
    from vllm import ModelRegistry  # noqa: PLC0415

    supported = ModelRegistry.get_supported_archs()
    for arch, target in _MODELS.items():
        if arch not in supported:
            ModelRegistry.register_model(arch, f"{__name__}.{target}")
    # the in-tree model's config hook, under the new architecture name
    from vllm.model_executor.models import config  # noqa: PLC0415

    hook = config.MODELS_CONFIG_MAP.get("Qwen4ExpForConditionalGeneration")
    if hook is not None:
        config.register_model_config("Qwen4ExpForBranchPrefill", hook)
