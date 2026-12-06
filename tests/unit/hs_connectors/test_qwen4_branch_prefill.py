"""Qwen4ExpForBranchPrefill's fix-ups against references that compute each branch's
path (``committed[:fork] + branch``) as a sequence of its own, on tiny stand-in
layers: the delta-net replay, the QSA indexer selection and attention, and the
PLE n-gram context and dilated convolution."""

import random
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("vllm.models.qwen4_exp")
if not torch.cuda.is_available():
    pytest.skip("the delta-net kernels need CUDA", allow_module_level=True)

from hs_connectors.plugins.dneo import qwen4_branch_prefill as bp
from vllm.third_party.flash_linear_attention.ops.chunk import chunk_gated_delta_rule

DEV = "cuda"
COMMITTED = 200
FORKS = [1, 5, 63, 64, 65, 130, 199, 200]


@pytest.fixture
def plan():
    rng = random.Random(0)
    branches = [[f, rng.randint(1, 8)] for f in FORKS]
    prompt_len = COMMITTED + sum(n for _, n in branches)
    bp._Step.plan = bp._build_plan([(0, prompt_len, branches)], DEV)
    yield bp._Step.plan, prompt_len
    bp._Step.plan = None


def _paths(plan):
    """Per branch: its fork and the batch rows of its path."""
    for b, (fork, n) in enumerate(
        zip(plan.fork.tolist(), plan.lengths.tolist(), strict=True)
    ):
        first = int(plan.first_row[b])
        yield fork, list(range(fork)) + list(range(first, first + n))


def test_delta_net_replay_equals_each_path_from_scratch(plan):
    plan, t = plan
    torch.manual_seed(0)
    hk, hv, k = 2, 4, 64
    d = 2 * hk * k + hv * k
    conv = torch.nn.Conv1d(d, d, 4, groups=d, bias=False).to(DEV, torch.bfloat16)
    layer = SimpleNamespace(
        conv1d=conv,
        A_log=torch.randn(hv, device=DEV),
        dt_bias=torch.randn(hv, device=DEV),
        num_k_heads=hk,
        tp_size=1,
        head_k_dim=k,
        head_v_dim=k,
    )
    x = torch.randn(t, d, device=DEV, dtype=torch.bfloat16)
    a, b = (torch.randn(t, hv, device=DEV, dtype=torch.bfloat16) for _ in range(2))
    out = torch.zeros(t, hv, k, device=DEV, dtype=torch.bfloat16)
    bp._gdn_fix(layer, x, b, a, out)
    for fork, path in _paths(plan):
        prep = bp._gdn_prep(layer, bp._gdn_conv(layer, x[path]), a[path], b[path])
        ref, _ = chunk_gated_delta_rule(*prep, use_qk_l2norm_in_kernel=False)
        rows = path[fork:]
        torch.testing.assert_close(
            out[rows].float(), ref[0, fork:].float(), atol=2e-2, rtol=2e-2
        )


def test_qsa_selection_and_attention_equal_each_path(plan, monkeypatch):
    plan, t = plan
    torch.manual_seed(0)
    heads, kv_heads, hd, idx_heads, idx_d, ratio, topk = 4, 2, 32, 2, 16, 4, 16
    monkeypatch.setattr(bp, "apply_qsa_rope", lambda _rot, _pos, x: x)

    def project(qkv, _positions):  # [q | gate | k | v], no norm or RoPE
        return qkv.split([heads * hd, heads * hd, kv_heads * hd, kv_heads * hd], -1)

    def reorder(qkv, positions):
        q, gate, k, v = project(qkv, positions)
        return q, k, v, gate

    idx = SimpleNamespace(
        index_head_dim=idx_d,
        compress_ratio=ratio,
        token_topk=topk,
        index_n_heads=idx_heads,
        index_kv_heads=1,
        q_layernorm=torch.nn.Identity(),
        k_layernorm=torch.nn.Identity(),
        rotary_emb=None,
        indexer_dtype=torch.bfloat16,
    )
    attn = SimpleNamespace(
        num_heads=heads,
        num_kv_heads=kv_heads,
        head_dim=hd,
        indexer=idx,
        _project_qkv_gate=reorder,
    )
    qkv = torch.randn(t, 2 * (heads + kv_heads) * hd, device=DEV, dtype=torch.bfloat16)
    pqk = torch.randn(t, (idx_heads + 1) * idx_d, device=DEV, dtype=torch.bfloat16)
    out = torch.zeros(t, heads, hd, device=DEV, dtype=torch.bfloat16)
    bp._qsa_fix(attn, pqk, torch.arange(t, device=DEV), out, qkv)
    q_all, gate_all, k_all, v_all = (
        x.float().view(t, -1, hd) for x in project(qkv, None)
    )
    iq_all = pqk[:, : idx_heads * idx_d].float().view(t, idx_heads, idx_d)
    raw_all = pqk[:, idx_heads * idx_d :]
    for fork, path in _paths(plan):
        for p in range(fork, len(path)):
            row = path[p]
            groups = (p + 1) // ratio
            keys = (
                torch.stack(
                    [
                        raw_all[path[g * ratio : (g + 1) * ratio]].float().mean(0)
                        for g in range(groups)
                    ]
                )
                .to(torch.bfloat16)
                .float()
                if groups
                else torch.zeros(0, idx_d, device=DEV)
            )
            scores = torch.relu(iq_all[row] @ keys.T).sum(0)
            chosen = scores.topk(min(topk // ratio, groups)).indices.tolist()
            sel = [g * ratio + i for g in chosen for i in range(ratio)]
            sel = sorted(set(sel) | set(range(groups * ratio, p + 1)))
            rows = [path[s] for s in sel]
            k = k_all[rows].repeat_interleave(heads // kv_heads, 1)
            v = v_all[rows].repeat_interleave(heads // kv_heads, 1)
            w = torch.einsum("hd,khd->hk", q_all[row], k) * hd**-0.5
            ref = torch.einsum("hk,khd->hd", w.softmax(-1), v)
            ref = ref * torch.sigmoid(gate_all[row])
            torch.testing.assert_close(out[row].float(), ref, atol=3e-2, rtol=3e-2)


def test_ple_ngrams_and_dilated_conv_follow_each_path(plan, monkeypatch):
    plan, t = plan
    torch.manual_seed(0)
    width, eos = 8, 7

    def ngram_ids(ids, _qsl, ctx):  # one-token requests: the token and its context
        return (ids.long() * 1_000_003 + ctx[:, 0].long() * 1009 + ctx[:, 1]).view(
            -1, 1
        )

    freq = torch.arange(1, width + 1, device=DEV, dtype=torch.float32) * 1e-3

    def embed(ids):
        return torch.sin(ids.float().unsqueeze(-1) * freq)  # [N, 1, width]

    class KV:
        output_sizes = (width, width)

        def __call__(self, e):
            return torch.cat([e, 2 * e], -1), None

    monkeypatch.setattr(
        bp, "ple_gate", lambda key, value, h, *_: (key + 0.5 * h, value - h)
    )
    norm = SimpleNamespace(weight=None, eps=1e-6)
    layer = SimpleNamespace(
        ple_embedding=SimpleNamespace(
            ngram_size=3,
            eos_token_id=eos,
            compute_ngram_ids=ngram_ids,
            ngram_embedding=embed,
        ),
        short_conv_dilation=3,
        conv_kernel_size=4,
        conv1d=SimpleNamespace(weight=torch.randn(width, 1, 4, device=DEV)),
        kv_proj=KV(),
        norm_key=norm,
        norm_query=norm,
        norm_conv=norm,
        _dequantize_embeddings=lambda e, dtype: e.to(dtype),
    )
    ids = torch.randint(0, 50_000, (t,), device=DEV)
    hidden = torch.randn(t, width, device=DEV, dtype=torch.bfloat16)
    out = torch.zeros_like(hidden)
    bp._ple_fix(layer, out, hidden, ids)
    w = layer.conv1d.weight.squeeze(1)
    for fork, path in _paths(plan):

        def conv_in(p, path=path):
            if p < 0:
                return torch.zeros(width, device=DEV)
            ctx = [ids[path[p - i]] if p - i >= 0 else eos for i in (2, 1)]
            e = embed(
                ngram_ids(ids[path[p]].view(1), None, torch.tensor([ctx], device=DEV))
            )
            e = e.view(-1).to(torch.bfloat16)
            return (2 * e - hidden[path[p]]).float(), e

        for p in range(fork, len(path)):
            row = path[p]
            acc = sum(
                w[:, 3 - i] * (conv_in(p - 3 * i)[0] if p - 3 * i >= 0 else 0)
                for i in range(4)
            )
            c = acc.to(torch.bfloat16).float()
            c = (c * torch.sigmoid(c)).to(torch.bfloat16)
            gated = (conv_in(p)[1] + 0.5 * hidden[row]).to(torch.bfloat16)
            ple = (gated.float() + c.float()).to(torch.bfloat16)
            ref = (hidden[row].float() + ple.float()).to(torch.bfloat16)
            torch.testing.assert_close(out[row], ref, atol=2e-2, rtol=2e-2)
