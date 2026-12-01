"""Decoder 的 Apple 实现：复用 Metal 数学运算，路由只读取整数批次大小。"""

from math import sqrt
from random import Random

from . import apple


def normal(size, mean=0.0, std=1.0, *, seed=None, dtype="float32"):
    random = Random(seed)
    return apple.storage((random.gauss(mean, std) for _ in range(size)), dtype=dtype)


def gemm(a, b, rows, inner, cols, *, transpose_left=False, transpose_right=False, out_dtype=None, out=None, accumulate=False):
    if out_dtype not in (None, "float32"): raise ValueError("Apple GEMM 只支持 float32")
    if accumulate and out is None: raise ValueError("累加 GEMM 需要提供输出存储")
    if out is not None and (out.dtype != "float32" or out.size != rows * cols):
        raise ValueError("Apple GEMM 输出大小或精度不匹配")
    if rows * inner * cols >= 4096 and out is not a and out is not b:
        return apple._mps_matmul(a, b, rows, inner, cols, transpose_left=transpose_left,
                                 transpose_right=transpose_right, out=out, accumulate=accumulate)
    if transpose_left: a = apple.transpose(a, (inner, rows))
    if transpose_right: b = apple.transpose(b, (cols, inner))
    result = apple.matmul(a, b, (rows, inner), (inner, cols))
    if out is None: return result
    apple.copy_into(out, apple.add(out, result) if accumulate else result)
    return out


def take(values, start, size):
    return apple.gather(values, range(start, start + size))


def add_into(target, source):
    apple.add_into(target, source)


def embedding(weight, ids, width):
    return apple._run("lm_embedding", len(ids) * width, weight, apple.storage(ids, dtype="int64"),
                      meta=(width,))


def embedding_backward(gradient, ids, count, width):
    # Only process tokens present in the batch. Keep row order for repeatable gradient sums.
    groups = {}
    for row, token in enumerate(ids):
        groups.setdefault(token, []).append(row)
    segments, positions = [], []
    for token, rows in groups.items():
        segments.extend((token, len(positions), len(rows)))
        positions.extend(rows)
    return apple._run("lm_embedding_grad", len(groups) * width, gradient,
                      apple.storage(segments, dtype="int64"), apple.storage(positions, dtype="int64"),
                      meta=(width,), out=apple.full(count * width))


def rms_norm(values, weight, width, eps):
    rows = values.size // width
    inverse = apple.AppleStorage(size=rows)
    output = apple._run("lm_rms_norm", rows, values, weight, inverse, meta=(width,), scalars=(eps,),
                        group_size=256, out=apple.AppleStorage(size=values.size))
    return output, inverse


def rms_norm_backward(gradient, values, weight, inverse, width):
    rows = values.size // width
    weighted = apple._run("lm_rms_weighted", values.size, gradient, weight, meta=(width,))
    incoming = apple._run("lm_rms_input_grad", rows, weighted, values, inverse, meta=(width,),
                          group_size=256, out=apple.AppleStorage(size=values.size))
    weight_grad = apple._run("lm_rms_weight_grad", width, gradient, values, inverse, meta=(rows,))
    return incoming, weight_grad


def silu(values):
    return apple._run("lm_silu", values.size, values, meta=(0,))


def silu_backward(gradient, values):
    return apple._run("lm_silu", values.size, values, gradient, meta=(1,))


def swiglu(gate, up):
    return apple._run("lm_swiglu", gate.size, gate, up)


def swiglu_backward(gradient, gate, up):
    up_grad = apple.AppleStorage(size=up.size)
    gate_grad = apple._run("lm_swiglu_grad", gate.size, gradient, gate, up, extra_outputs=(up_grad,))
    return gate_grad, up_grad


def rope(values, batch, time, heads, dim, theta, offset=0, inverse=False):
    return apple._run("lm_rope", values.size, values, meta=(time, heads, dim, offset, int(inverse)), scalars=(theta,))


def _heads(values, batch, time, heads, dim):
    return apple.transpose(values, (batch, time, heads, dim), (0, 2, 1, 3))


def _kv_heads(values, batch, time, heads, kv_heads, dim):
    return apple._run("lm_kv_heads", batch * heads * time * dim, values,
                      meta=(time, heads, kv_heads, dim))


# Fold the query heads sharing each KV head into GEMM's row dimension. A query
# tile only sees the key prefix ending at its last row (inclusive).
_QUERY_TILE = 256


def _head_tile(source, batch, time, heads, dim, start, rows):
    return apple._run("lm_head_tile", batch * heads * rows * dim, source,
                      meta=(time, heads, dim, start, rows))


def _store_head_tile(target, tile, time, heads, dim, start, rows, *, add=False):
    apple._run("lm_store_head_tile", tile.size, tile, meta=(time, heads, dim, start, rows, int(add)),
               out=target)


def _tiled_attention(q, k, v, batch, time, heads, kv_heads, dim):
    result = apple.AppleStorage(size=q.size)
    stats = apple.AppleStorage(size=2 * batch * heads * time)
    groups, repeat = batch * kv_heads, heads // kv_heads
    for start in range(0, time, _QUERY_TILE):
        rows = min(_QUERY_TILE, time - start)
        prefix = start + rows
        query = _head_tile(q, batch, time, heads, dim, start, rows)
        key = _head_tile(k, batch, time, kv_heads, dim, 0, prefix)
        value = _head_tile(v, batch, time, kv_heads, dim, 0, prefix)
        scores = apple._mps_matmul(query, key, repeat * rows, dim, prefix,
                                   batch=groups, transpose_right=True)
        apple._run("lm_tile_probabilities", batch * heads * rows, meta=(time, start, rows, prefix),
                   scalars=(1 / sqrt(dim),), group_size=256, out=scores, extra_outputs=(stats,))
        context = apple._mps_matmul(scores, value, repeat * rows, prefix, dim, batch=groups)
        _store_head_tile(result, context, time, heads, dim, start, rows)
    return result, stats


def _tiled_attention_backward(gradient, q, k, v, stats, batch, time, heads, kv_heads, dim):
    dq = apple.AppleStorage(size=q.size)
    dk, dv = apple.full(k.size), apple.full(v.size)
    groups, repeat = batch * kv_heads, heads // kv_heads
    for start in range(0, time, _QUERY_TILE):
        rows = min(_QUERY_TILE, time - start)
        prefix = start + rows
        m = repeat * rows
        query = _head_tile(q, batch, time, heads, dim, start, rows)
        incoming = _head_tile(gradient, batch, time, heads, dim, start, rows)
        key = _head_tile(k, batch, time, kv_heads, dim, 0, prefix)
        value = _head_tile(v, batch, time, kv_heads, dim, 0, prefix)
        prob = apple._mps_matmul(query, key, m, dim, prefix, batch=groups, transpose_right=True)
        ds = apple._mps_matmul(incoming, value, m, dim, prefix, batch=groups, transpose_right=True)
        apple._run("lm_tile_softmax_grad", batch * heads * rows, stats, meta=(time, start, rows, prefix),
                   scalars=(1 / sqrt(dim),), group_size=256, out=ds, extra_outputs=(prob,))
        query_grad = apple._mps_matmul(ds, key, m, prefix, dim, batch=groups)
        _store_head_tile(dq, query_grad, time, heads, dim, start, rows)
        key_grad = apple._mps_matmul(ds, query, prefix, m, dim, batch=groups, transpose_left=True)
        value_grad = apple._mps_matmul(prob, incoming, prefix, m, dim, batch=groups, transpose_left=True)
        _store_head_tile(dk, key_grad, time, kv_heads, dim, 0, prefix, add=True)
        _store_head_tile(dv, value_grad, time, kv_heads, dim, 0, prefix, add=True)
    return dq, dk, dv


def attention(q, k, v, batch, time, heads, kv_heads, dim):
    if time > _QUERY_TILE:
        return _tiled_attention(q, k, v, batch, time, heads, kv_heads, dim)
    shape = (batch, heads, time, dim)
    query = _heads(q, batch, time, heads, dim)
    key = _kv_heads(k, batch, time, heads, kv_heads, dim)
    value = _kv_heads(v, batch, time, heads, kv_heads, dim)
    scores = apple._mps_matmul(query, key, time, dim, time, batch=batch * heads, transpose_right=True)
    rows = batch * heads * time
    weights = apple._run("lm_causal_softmax", rows, meta=(time,), scalars=(1 / sqrt(dim),),
                         group_size=256, out=scores)
    output = apple._mps_matmul(weights, value, time, time, dim, batch=batch * heads)
    return apple.transpose(output, shape, (0, 2, 1, 3)), weights


def attention_backward(gradient, q, k, v, out, weights, batch, time, heads, kv_heads, dim):
    if time > _QUERY_TILE:
        return _tiled_attention_backward(gradient, q, k, v, weights, batch, time, heads, kv_heads, dim)
    shape, score_shape = (batch, heads, time, dim), (batch, heads, time, time)
    query, incoming = _heads(q, batch, time, heads, dim), _heads(gradient, batch, time, heads, dim)
    key = _kv_heads(k, batch, time, heads, kv_heads, dim)
    value = _kv_heads(v, batch, time, heads, kv_heads, dim)
    dp = apple._mps_matmul(incoming, value, time, dim, time, batch=batch * heads, transpose_right=True)
    ds = apple._run("lm_causal_softmax_grad", batch * heads * time, weights, meta=(time,),
                    scalars=(1 / sqrt(dim),), group_size=256, out=dp)
    dq = apple.matmul(ds, key, score_shape, shape)
    dk = apple._mps_matmul(ds, query, time, time, dim, batch=batch * heads, transpose_left=True)
    dv = apple._mps_matmul(weights, incoming, time, time, dim, batch=batch * heads, transpose_left=True)
    kv_size = batch * time * kv_heads * dim
    meta = (time, heads, kv_heads, dim)
    dk = apple._run("lm_kv_heads_grad", kv_size, dk, meta=meta)
    dv = apple._run("lm_kv_heads_grad", kv_size, dv, meta=meta)
    return apple.transpose(dq, shape, (0, 2, 1, 3)), dk, dv


def routing(scores, rows, experts, top_k):
    capacity = rows * top_k
    probs = apple.softmax(scores, (rows, experts), 1)
    indices = apple._run("lm_route_select", capacity, probs, meta=(experts, top_k), dtype="int64")
    weights = apple._run("lm_route_weights", capacity, probs, indices, meta=(experts, top_k))
    counts = apple._run("lm_route_counts", experts, indices, meta=(capacity,), dtype="int64")
    locations = apple._run("lm_route_pack", experts, indices, meta=(capacity,), out=apple.AppleStorage(size=experts*capacity, dtype="int64"))
    utilization = apple._run("lm_route_util", experts, counts, scalars=(1/capacity,), dtype="float32")
    aux = apple.scale(apple.sum(apple.multiply(utilization, apple.mean(probs, (rows, experts), 0))), experts)
    return dict(probs=probs, weights=weights, indices=indices, counts=tuple(counts.tolist()), locations=locations,
                utilization=utilization, aux=aux, rows=rows, experts=experts, top_k=top_k, capacity=capacity)


def routing_backward(gradient, route, auxiliary=False):
    rows, experts, top_k = (route[n] for n in ("rows", "experts", "top_k"))
    if auxiliary:
        return apple._run("lm_route_aux_grad", rows*experts, gradient, route['probs'], route['utilization'], meta=(rows, experts))
    return apple._run("lm_route_grad", rows*experts, gradient, route['weights'], route['indices'], meta=(experts, top_k))


def route_gather(values, route, expert, width):
    return apple._run("lm_route_gather", route['counts'][expert]*width, values, route['locations'], meta=(expert*route['capacity'], width, route['top_k']))


def route_gather_backward(gradient, route, expert, width):
    return apple._run("lm_route_scatter", gradient.size, gradient, route['locations'], meta=(expert*route['capacity'], width, route['top_k']), out=apple.full(route['rows']*width))


def combine(outputs, weights, route, width):
    result = apple.full(route['rows']*width)
    for expert, values in outputs:
        apple._run("lm_combine", values.size, values, weights, route['locations'], meta=(expert*route['capacity'], width, route['top_k']), out=result)
    return result


def combine_backward(gradient, outputs, weights, route, width):
    grads, dw = [], apple.full(weights.size)
    for expert, values in outputs:
        meta=(expert*route['capacity'], width, route['top_k'])
        grads.append(apple._run("lm_combine_grad", values.size, gradient, weights, route['locations'], meta=meta))
        apple._run("lm_combine_weight_grad", values.size//width, gradient, values, route['locations'], meta=meta, out=dw)
    return (*grads, dw)


def head_rows(values, start, count, width, time):
    return apple._run("lm_head_rows", count * width, values, meta=(start, width, time, 0))


def head_rows_backward(target, gradient, start, count, width, time):
    apple._run("lm_head_rows", count * width, gradient, meta=(start, width, time, 1), out=target)


def prepare_labels(labels):
    return apple.storage(labels, dtype="int64")


def head_loss(logits, labels, rows, vocab, *, start=0):
    losses = apple._run("lm_head_loss", rows, logits, labels, meta=(vocab, start), group_size=256)
    return apple.sum(losses)


def head_gradient(logits, labels, rows, vocab, gradient, count, *, start=0):
    return apple._run("lm_head_grad", rows, logits, labels, gradient, meta=(vocab, start, count),
                      group_size=256, out=apple.AppleStorage(size=logits.size))
