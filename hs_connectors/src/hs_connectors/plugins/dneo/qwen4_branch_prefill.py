"""Qwen4Exp branch prefill: one request scores a committed sequence followed by
branches forking from it (``kv_transfer_params.branches = [[fork, length], ...]``,
as for ``Qwen3ForBranchPrefill``). Branch ``b`` takes the positions ``fork_b,
fork_b + 1, ...`` and sees ``committed[:fork_b]`` and itself only.

The stock forward runs over the whole request: committed rows are exact (nothing
after them reaches them), and every per-token op (HC, MoE, norms) is exact for
branch rows given exact inputs. Only the three ops that mix tokens are recomputed
at branch rows, along each branch's own path:

- gated delta-net: the recurrent state at the 64-token chunk before the fork
  (FLA's chunk states of the committed rows), then a short replay to the fork;
- QSA attention and its indexer: groups straddling the fork are pooled along the
  branch, top-k over the visible groups, masked attention;
- the PLE layer's n-gram embedding and dilated short convolution.

A masked request must run whole in one step from its first token: send it with a
``cache_salt`` (no prefix-cache hit) to a server whose ``max_num_batched_tokens``
holds it. Serve eagerly (``--enforce-eager``). Registered by the DNeo plugin only
with ``HS_CONNECTORS_BRANCH_PREFILL=1``."""

from dataclasses import dataclass

import numpy as np
import torch
from torch.nn.functional import conv1d, pad, scaled_dot_product_attention, silu
from vllm.logger import init_logger
from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
    QwenGatedDeltaNetAttention,
)
from vllm.models.qwen4_exp.common.ops.ple import ple_gate
from vllm.models.qwen4_exp.nvidia.model import Qwen4ExpForConditionalGeneration
from vllm.models.qwen4_exp.nvidia.model_state import Qwen4ExpModelState
from vllm.models.qwen4_exp.nvidia.ple_layer import Qwen4ExpPLELayer
from vllm.models.qwen4_exp.nvidia.qsa import Qwen4ExpQSAAttention
from vllm.models.qwen4_exp.nvidia.qsa_indexer import apply_qsa_rope
from vllm.third_party.flash_linear_attention.ops.chunk import chunk_gated_delta_rule
from vllm.third_party.flash_linear_attention.ops.chunk_delta_h import (
    chunk_gated_delta_rule_fwd_h,
)
from vllm.third_party.flash_linear_attention.ops.chunk_scaled_dot_kkt import (
    chunk_scaled_dot_kkt_fwd,
)
from vllm.third_party.flash_linear_attention.ops.cumsum import chunk_local_cumsum
from vllm.third_party.flash_linear_attention.ops.fused_gdn_prefill_post_conv import (
    fused_post_conv_prep,
)
from vllm.third_party.flash_linear_attention.ops.solve_tril import solve_tril
from vllm.third_party.flash_linear_attention.ops.utils import FLA_CHUNK_SIZE
from vllm.third_party.flash_linear_attention.ops.wy_fast import recompute_w_u_fwd

logger = init_logger(f"vllm.{__name__}")

_QUERY_CHUNK = 256  # branch rows per masked attention call


@dataclass
class _Plan:
    """The step's masked requests, flattened over their branches."""

    starts: torch.Tensor  # [R] batch row of each request's first token
    committed: list[int]  # [R] committed tokens of each request
    fork: torch.Tensor  # [B] per branch
    first_row: torch.Tensor  # [B] batch row of the branch's first token
    request: torch.Tensor  # [B] its request
    rows: torch.Tensor  # [N] batch rows of the branch tokens, in order
    branch: torch.Tensor  # [N] their branch
    offset: torch.Tensor  # [N] index within the branch
    lengths: torch.Tensor  # [B]
    starts_np: np.ndarray  # [R]
    fork_np: np.ndarray  # [B] (host copies: no syncs when indexing per branch)
    request_np: np.ndarray  # [B]

    @property
    def pos(self) -> torch.Tensor:  # [N] path positions of the branch tokens
        return self.fork[self.branch] + self.offset

    def path_rows(self, branch: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        """Batch rows of path positions ``pos`` (>= 0) along ``branch``."""
        fork = self.fork[branch]
        start = self.starts[self.request[branch]]
        return torch.where(
            pos < fork, start + pos, self.first_row[branch] + (pos - fork)
        )


class _Step:
    """The plan of the step being run (None: no masked request in it)."""

    plan: _Plan | None = None


def _build_plan(batch_requests, device) -> _Plan | None:
    """``batch_requests``: ``(first batch row, prompt length, branches)``."""
    if not batch_requests:
        return None
    starts, committed, fork, first_row, request, lengths = [], [], [], [], [], []
    for r, (start, prompt_len, branches) in enumerate(batch_requests):
        row = start + prompt_len - sum(n for _, n in branches)
        starts.append(start)
        committed.append(row - start)
        for f, n in branches:
            if not 0 < f <= row - start or n <= 0:
                raise ValueError(f"bad branches {branches} for {prompt_len} tokens")
            fork.append(f)
            first_row.append(row)
            request.append(r)
            lengths.append(n)
            row += n
    lengths_np = np.asarray(lengths)
    branch = np.repeat(np.arange(len(fork)), lengths_np)
    offset = np.arange(len(branch)) - np.repeat(
        np.cumsum(lengths_np) - lengths_np, lengths_np
    )
    first_row_np = np.asarray(first_row)

    def t(x):
        return torch.as_tensor(np.asarray(x), dtype=torch.long, device=device)

    return _Plan(
        starts=t(starts),
        committed=committed,
        fork=t(fork),
        first_row=t(first_row_np),
        request=t(request),
        rows=t(first_row_np[branch] + offset),
        branch=t(branch),
        offset=t(offset),
        lengths=t(lengths),
        starts_np=np.asarray(starts),
        fork_np=np.asarray(fork),
        request_np=np.asarray(request),
    )


# -- gated delta-net -----------------------------------------------------------


def _gdn_conv(layer, x):
    """The layer's causal depthwise conv + activation over the rows ``x`` as one
    sequence (zero history)."""
    weight = layer.conv1d.weight  # [D, 1, taps]
    y = conv1d(
        x.t().unsqueeze(0),
        weight.to(x.dtype),
        layer.conv1d.bias,
        padding=weight.shape[-1] - 1,
        groups=weight.shape[0],
    )[0, :, : x.shape[0]]
    return silu(y.float()).to(x.dtype).t()


def _gdn_prep(layer, conv_out, a, b):
    q, k, v, g, beta = fused_post_conv_prep(
        conv_output=conv_out.contiguous(),
        a=a.contiguous(),
        b=b.contiguous(),
        A_log=layer.A_log,
        dt_bias=layer.dt_bias,
        num_k_heads=layer.num_k_heads // layer.tp_size,
        head_k_dim=layer.head_k_dim,
        head_v_dim=layer.head_v_dim,
        apply_l2norm=True,
        output_g_exp=False,
    )
    return (x.unsqueeze(0) for x in (q, k, v, g, beta))


def _chunk_states(q, k, v, g, beta) -> torch.Tensor:
    """FLA's recurrent state of one sequence at the start of each 64-token chunk,
    and after it: ``[chunks + 1, H, V, K]``."""
    del q
    g = chunk_local_cumsum(g, chunk_size=FLA_CHUNK_SIZE)
    a = chunk_scaled_dot_kkt_fwd(k=k, beta=beta, g=g, output_dtype=torch.float32)
    a = solve_tril(A=a, output_dtype=k.dtype)
    w, u = recompute_w_u_fwd(k=k, v=v, beta=beta, A=a, g_cumsum=g, cu_seqlens=None)
    h, _, final = chunk_gated_delta_rule_fwd_h(
        k=k, w=w, u=u, g=g, output_final_state=True, save_new_value=False
    )
    return torch.cat([h[0], final.to(h.dtype)])


def _gdn_fix(layer, mixed_qkv, b, a, core_attn_out):
    """Branch rows of the delta-net's core output. Each branch replays its path
    from the 64-token chunk start before its fork (FLA's state there): the
    committed rows of the replay reuse the committed computation, the branch rows
    get their conv (``taps - 1`` rows of history) and gating."""
    plan = _Step.plan
    taps = layer.conv1d.weight.shape[-1]
    dev = mixed_qkv.device
    states, preps, offsets = [], [], [0]
    for r, c in enumerate(plan.committed):
        rows = slice(int(plan.starts_np[r]), int(plan.starts_np[r]) + c)
        prep = list(
            _gdn_prep(layer, _gdn_conv(layer, mixed_qkv[rows]), a[rows], b[rows])
        )
        states.append(_chunk_states(*prep))
        preps.append(prep)
        offsets.append(offsets[-1] + c)
    # the branch rows: one flat conv over each branch after its conv history
    # (what leaks across branches reaches only the history rows, dropped)
    hist = taps - 1
    span = plan.lengths + hist
    span_branch = torch.repeat_interleave(torch.arange(len(span), device=dev), span)
    span_cu = pad(torch.cumsum(span, 0), (1, 0))
    span_pos = (
        plan.fork[span_branch]
        - hist
        + torch.arange(len(span_branch), device=dev)
        - span_cu[span_branch]
    )
    rows_all = plan.path_rows(span_branch, span_pos.clamp_min(0))
    x = mixed_qkv[rows_all] * (span_pos >= 0).unsqueeze(1).to(mixed_qkv.dtype)
    body = span_pos >= plan.fork[span_branch]
    branch_prep = _gdn_prep(
        layer, _gdn_conv(layer, x)[body], a[plan.rows], b[plan.rows]
    )
    # each sequence: committed rows [c0, fork) then the branch, from one pool
    pool = [
        torch.cat([p[i] for p in preps] + [bp], dim=1)
        for i, bp in enumerate(branch_prep)
    ]
    c0 = plan.fork // FLA_CHUNK_SIZE * FLA_CHUNK_SIZE
    seq_len = plan.fork - c0 + plan.lengths
    seq_branch = torch.repeat_interleave(
        torch.arange(len(seq_len), device=dev), seq_len
    )
    cu = pad(torch.cumsum(seq_len, 0), (1, 0))
    seq_pos = (
        c0[seq_branch] + torch.arange(len(seq_branch), device=dev) - cu[seq_branch]
    )
    req_offset = torch.as_tensor(offsets[:-1], device=dev)[plan.request[seq_branch]]
    first_branch_row = pad(torch.cumsum(plan.lengths, 0), (1, 0))[seq_branch]
    fork = plan.fork[seq_branch]
    index = torch.where(
        seq_pos < fork,
        req_offset + seq_pos,
        offsets[-1] + first_branch_row + seq_pos - fork,
    )
    q, k, v, g, beta = (t[:, index] for t in pool)
    first_state = np.cumsum([0] + [len(st) for st in states[:-1]])
    pick = first_state[plan.request_np] + plan.fork_np // FLA_CHUNK_SIZE
    o, _ = chunk_gated_delta_rule(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        initial_state=torch.cat(states)[torch.as_tensor(pick, device=dev)],
        output_final_state=False,
        cu_seqlens=cu.to(torch.int32),
        use_qk_l2norm_in_kernel=False,
    )
    core_attn_out[plan.rows] = o[0][seq_pos >= fork].to(core_attn_out.dtype)


# -- QSA attention -------------------------------------------------------------


def _expand_positions(positions: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
    """``pos`` laid out as ``positions`` (MRoPE: one row per axis)."""
    return pos.expand(positions.shape[0], -1) if positions.dim() > 1 else pos


def _qsa_fix(attn, projected_qk, positions, output, qkv):
    plan = _Step.plan
    idx = attn.indexer
    dev = qkv.device
    d, ratio = idx.index_head_dim, idx.compress_ratio
    pos_b = plan.pos
    q_b, k_b, v_b, gate_b = attn._project_qkv_gate(  # noqa: SLF001
        qkv[plan.rows], _expand_positions(positions, pos_b)
    )
    q_b = q_b.view(-1, attn.num_heads, attn.head_dim)
    gate_b = gate_b.view(-1, attn.num_heads, attn.head_dim)
    k_b = k_b.view(-1, attn.num_kv_heads, attn.head_dim)
    v_b = v_b.view(-1, attn.num_kv_heads, attn.head_dim)
    proj_q, raw = projected_qk.split(
        (idx.index_n_heads * d, idx.index_kv_heads * d), dim=-1
    )
    iq = idx.q_layernorm(proj_q[plan.rows].reshape(-1, d)).view(
        -1, idx.index_n_heads, d
    )
    iq = apply_qsa_rope(idx.rotary_emb, _expand_positions(positions, pos_b), iq)
    iq = iq.to(idx.indexer_dtype).float()

    def compressed(group_rows, first_pos):
        """Pooled, normed and rotated keys of groups given their member rows."""
        pooled = raw[group_rows].float().mean(1).to(raw.dtype)
        key = idx.k_layernorm(pooled).view(-1, 1, d)
        return (
            apply_qsa_rope(idx.rotary_emb, _expand_positions(positions, first_pos), key)
            .view(-1, d)
            .float()
        )

    offsets = torch.arange(ratio, device=dev)
    for r, c in enumerate(plan.committed):
        sel = plan.request[plan.branch] == r
        if not sel.any():
            continue
        start = plan.starts[r]
        n_groups = c // ratio
        g_first = torch.arange(n_groups, device=dev) * ratio
        ck = compressed(start + g_first.unsqueeze(1) + offsets, g_first)  # [G, d]
        rows_q = sel.nonzero().flatten()
        rows_c = start + torch.arange(c, device=dev)
        _, k_c, v_c, _ = attn._project_qkv_gate(  # noqa: SLF001
            qkv[rows_c], positions[..., rows_c]
        )
        k_c = k_c.view(-1, attn.num_kv_heads, attn.head_dim)
        v_c = v_c.view(-1, attn.num_kv_heads, attn.head_dim)
        # keys: the committed rows, then this request's branch rows
        k_all = torch.cat([k_c, k_b[rows_q]]).transpose(0, 1).unsqueeze(0)
        v_all = torch.cat([v_c, v_b[rows_q]]).transpose(0, 1).unsqueeze(0)
        cols = (
            torch.cat([torch.arange(c, device=dev), pos_b[rows_q]]),
            torch.cat([torch.full((c,), -1, device=dev), plan.branch[rows_q]]),
        )
        for chunk in rows_q.split(_QUERY_CHUNK):
            output[plan.rows[chunk]] = _qsa_attend(
                attn, chunk, (ck, compressed, iq), (q_b, gate_b), (k_all, v_all, cols)
            ).to(output.dtype)


def _qsa_attend(attn, chunk, index, queries, keys):
    """Branch rows ``chunk`` (indices into the plan's branch tokens): the indexer's
    selection along each row's path, then attention over it."""
    plan, idx = _Step.plan, attn.indexer
    ck, compressed, iq = index
    q_b, gate_b = queries
    k_all, v_all, cols = keys
    ratio, budget = idx.compress_ratio, idx.token_topk // idx.compress_ratio
    dev = q_b.device
    branch = plan.branch[chunk]
    fork = plan.fork[branch]
    pos = plan.fork[branch] + plan.offset[chunk]
    visible = (pos + 1) // ratio  # complete groups each row sees
    shared = fork // ratio  # groups entirely before the fork
    n = len(chunk)
    # path groups: from the fork's group to the last complete one of the branch
    n_path = int((visible - shared).clamp_min(0).max()) if n else 0
    path_g = shared.unsqueeze(1) + torch.arange(n_path, device=dev)  # [n, P]
    path_ok = path_g < visible.unsqueeze(1)
    member = path_g.unsqueeze(-1) * ratio + torch.arange(ratio, device=dev)  # [n,P,r]
    member = torch.minimum(member, pos.view(-1, 1, 1))  # invisible groups: unused
    member_rows = plan.path_rows(
        branch.view(-1, 1, 1).expand_as(member), member.clamp_min(0)
    )
    # selection: top ``budget`` groups by relu-summed scores, all when fewer
    selected_shared = torch.ones(n, ck.shape[0], dtype=torch.bool, device=dev)
    selected_path = path_ok.clone()
    if bool((visible > budget).any()):
        pk = compressed(member_rows.view(-1, ratio), path_g.view(-1) * ratio)
        pk = pk.view(n, n_path, -1)
        q = iq[chunk]  # [n, heads, d]
        s_shared = torch.relu(torch.einsum("nhd,gd->ngh", q, ck)).sum(-1)
        s_path = torch.relu(torch.einsum("nhd,npd->nph", q, pk)).sum(-1)
        g_idx = torch.arange(ck.shape[0], device=dev)
        s_shared = s_shared.masked_fill(g_idx >= shared.unsqueeze(1), -torch.inf)
        s_path = s_path.masked_fill(~path_ok, -torch.inf)
        scores = torch.cat([s_shared, s_path], 1) / iq.shape[-1] ** 0.5
        top = scores.topk(min(budget, scores.shape[1]), dim=1).indices
        chosen = torch.zeros_like(scores, dtype=torch.bool).scatter_(1, top, True)
        chosen &= scores > -torch.inf
        selected_shared = chosen[:, : ck.shape[0]]
        selected_path = chosen[:, ck.shape[0] :]
    tail_start = visible * ratio  # tokens of the open group: always attended
    col_pos, col_branch = cols
    col_group = col_pos // ratio
    on_path = torch.where(
        col_branch.unsqueeze(0) < 0,
        col_pos.unsqueeze(0) < fork.unsqueeze(1),
        (col_branch.unsqueeze(0) == branch.unsqueeze(1))
        & (col_pos.unsqueeze(0) <= pos.unsqueeze(1)),
    )
    in_shared = col_group.unsqueeze(0) < shared.unsqueeze(1)
    shared_ok = (
        selected_shared.gather(
            1, col_group.clamp(max=max(ck.shape[0] - 1, 0)).unsqueeze(0).expand(n, -1)
        )
        if ck.shape[0]
        else torch.zeros(n, len(col_pos), dtype=torch.bool, device=dev)
    )
    p_idx = (col_group.unsqueeze(0) - shared.unsqueeze(1)).clamp(0, max(n_path - 1, 0))
    path_sel = selected_path.gather(1, p_idx) if n_path else torch.zeros_like(on_path)
    group_ok = torch.where(in_shared, shared_ok, path_sel)
    allowed = on_path & (group_ok | (col_pos.unsqueeze(0) >= tail_start.unsqueeze(1)))
    out = scaled_dot_product_attention(
        q_b[chunk].transpose(0, 1).unsqueeze(0),
        k_all,
        v_all,
        attn_mask=allowed.view(1, 1, n, -1),
        scale=attn.head_dim**-0.5,
        enable_gqa=True,
    )[0].transpose(0, 1)
    return out.float() * torch.sigmoid(gate_b[chunk].float())


# -- PLE -----------------------------------------------------------------------


def _ple_fix(layer, out, hidden_states, input_ids):
    plan = _Step.plan
    dev = hidden_states.device
    emb = layer.ple_embedding
    dil, taps = layer.short_conv_dilation, layer.conv_kernel_size
    ctx_len = emb.ngram_size - 1
    # rows whose conv input a branch row reads: its path, ``dil * (taps - 1)`` back
    back = torch.arange(taps, device=dev) * dil  # tap t reads position p - t * dil
    tap_pos = plan.pos.unsqueeze(0) - back.unsqueeze(1)  # [taps, N]
    tap_branch = plan.branch.unsqueeze(0).expand_as(tap_pos)
    need_pos = torch.cat([plan.pos, tap_pos[1:].flatten()])
    need_branch = torch.cat([plan.branch, tap_branch[1:].flatten()])
    ok = need_pos >= 0
    need_pos, need_branch = need_pos[ok], need_branch[ok]
    need_rows = plan.path_rows(need_branch, need_pos)
    # each needed row as its own one-token request, its n-gram context the path's
    ctx_pos = need_pos.unsqueeze(1) - torch.arange(ctx_len, 0, -1, device=dev)
    ctx_rows = plan.path_rows(
        need_branch.unsqueeze(1).expand_as(ctx_pos), ctx_pos.clamp_min(0)
    )
    ctx = torch.where(ctx_pos >= 0, input_ids[ctx_rows], emb.eos_token_id).to(
        torch.int32
    )
    qsl = torch.arange(len(need_rows) + 1, dtype=torch.int32, device=dev)
    ids = emb.compute_ngram_ids(input_ids[need_rows], qsl, ctx)
    embeddings = emb.ngram_embedding(ids).flatten(-2)
    embeddings = layer._dequantize_embeddings(embeddings, hidden_states.dtype)  # noqa: SLF001
    kv, _ = layer.kv_proj(embeddings)
    key, value = kv.split(layer.kv_proj.output_sizes, dim=-1)
    gated, conv_in = ple_gate(
        key,
        value,
        hidden_states[need_rows],
        layer.norm_key.weight,
        layer.norm_query.weight,
        layer.norm_conv.weight,
        layer.norm_key.eps,
    )
    # conv input by (branch, position): look up taps among the computed rows
    span = int(need_pos.max()) + 1
    slot = torch.full((len(plan.fork), span), -1, dtype=torch.long, device=dev)
    slot[need_branch, need_pos] = torch.arange(len(need_rows), device=dev)
    weight = layer.conv1d.weight.squeeze(1).float()  # [C, taps]
    acc = torch.zeros(len(plan.rows), weight.shape[0], device=dev)
    for t in range(taps):
        p = tap_pos[t]
        s = slot[plan.branch, p.clamp_min(0)]
        x = conv_in[s.clamp_min(0)].float() * (p >= 0).unsqueeze(1)
        acc += x * weight[:, taps - 1 - t]
    conv = acc.to(out.dtype).float()
    conv = (conv * torch.sigmoid(conv)).to(out.dtype)
    n = len(plan.rows)  # the branch rows come first in need_rows
    ple = (gated[:n].float() + conv.float()).to(out.dtype)
    out[plan.rows] = (hidden_states[plan.rows].float() + ple.float()).to(out.dtype)


# -- wiring --------------------------------------------------------------------


def _patch(module):
    """Recompute a token-mixing op's branch rows after the stock op runs."""
    if isinstance(module, QwenGatedDeltaNetAttention):
        core = module._forward_core  # noqa: SLF001

        def forward_core(mixed_qkv, b, a, core_attn_out, *, _core=core, _m=module):
            result = _core(mixed_qkv, b, a, core_attn_out)
            if _Step.plan is not None:
                _gdn_fix(_m, mixed_qkv, b, a, core_attn_out)
            return result

        module._forward_core = forward_core  # noqa: SLF001
    elif isinstance(module, Qwen4ExpQSAAttention):

        def run_qsa(*args, _run=module._run_qsa, _m=module):  # noqa: SLF001
            _run(*args)
            if _Step.plan is not None:
                # projected_qk, positions, query, key, value, output, gate, qkv
                _qsa_fix(_m, args[0], args[1], args[5], args[7])

        module._run_qsa = run_qsa  # noqa: SLF001
    elif isinstance(module, Qwen4ExpPLELayer):

        def ple_forward(*args, _fwd=module.forward, _m=module):
            out = _fwd(*args)  # hidden_states, input_ids, query_start_loc, ngram_ctx
            if _Step.plan is not None:
                _ple_fix(_m, out, args[0], args[1].reshape(-1))
            return out

        module.forward = ple_forward


class Qwen4BranchPrefillModelState(Qwen4ExpModelState):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.layouts: dict[str, tuple[int, list[list[int]]]] = {}

    def add_request(self, req_index, new_req_data) -> None:
        super().add_request(req_index, new_req_data)
        params = new_req_data.sampling_params
        extra = (params.extra_args or {}) if params is not None else {}
        branches = (extra.get("kv_transfer_params") or {}).get("branches")
        if branches:
            self.layouts[new_req_data.req_id] = (
                len(new_req_data.prompt_token_ids),
                [list(b) for b in branches],
            )

    def remove_request(self, req_id: str) -> None:
        super().remove_request(req_id)
        self.layouts.pop(req_id, None)

    def prepare_inputs(self, input_batch, req_states):
        out = super().prepare_inputs(input_batch, req_states)
        requests = []
        for i, req_id in enumerate(input_batch.req_ids[: input_batch.num_reqs]):
            if (layout := self.layouts.get(req_id)) is None:
                continue
            prompt_len, branches = layout
            computed = int(input_batch.num_computed_tokens_np[i])
            if computed >= prompt_len:
                continue  # past its prompt: nothing to fix
            if computed or int(input_batch.num_scheduled_tokens[i]) < prompt_len:
                raise ValueError(
                    "a masked branch request must run whole in one step: send it "
                    "with a cache_salt (no prefix-cache hit), and serve with "
                    "max_num_batched_tokens >= max_model_len"
                )
            requests.append(
                (int(input_batch.query_start_loc_np[i]), prompt_len, branches)
            )
        _Step.plan = _build_plan(requests, self.device)
        return out

    def prepare_dummy_inputs(self, num_reqs: int, num_tokens: int):
        _Step.plan = None
        return super().prepare_dummy_inputs(num_reqs, num_tokens)


class Qwen4ExpForBranchPrefill(Qwen4ExpForConditionalGeneration):
    @staticmethod
    def get_model_state_cls() -> type[Qwen4BranchPrefillModelState]:
        return Qwen4BranchPrefillModelState

    def __init__(self, *, vllm_config, prefix: str = "model") -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        for module in self.modules():
            _patch(module)
