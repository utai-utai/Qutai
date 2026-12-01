// Decoder 专用计算；所有浮点值与路由表均保留在 Metal buffer。
kernel void lm_silu(device const float *a [[buffer(0)]], device const float *b [[buffer(1)]], device float *out [[buffer(3)]], constant uint *p [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    float x=a[i], s=1/(1+exp(-x));
    out[i]=p[1] ? b[i]*s*(1+x*(1-s)) : x*s;
}

kernel void lm_swiglu(device const float *gate [[buffer(0)]], device const float *up [[buffer(1)]],
                      device float *out [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    float x = gate[i], sigmoid = 1 / (1 + exp(-x));
    out[i] = (x * sigmoid) * up[i];
}

kernel void lm_swiglu_grad(device const float *gradient [[buffer(0)]], device const float *gate [[buffer(1)]],
                           device const float *up [[buffer(2)]], device float *gateGrad [[buffer(3)]],
                           device float *upGrad [[buffer(6)]], uint i [[thread_position_in_grid]]) {
    float x = gate[i], sigmoid = 1 / (1 + exp(-x)), g = gradient[i];
    gateGrad[i] = (g * up[i]) * sigmoid * (1 + x * (1 - sigmoid));
    upGrad[i] = g * (x * sigmoid);
}

kernel void lm_rope(device const float *a [[buffer(0)]], device float *out [[buffer(3)]], constant uint *p [[buffer(4)]], constant float *f [[buffer(5)]], uint i [[thread_position_in_grid]]) {
    uint dim=p[3], j=i%dim, t=(i/(dim*p[2]))%p[1], base=i-j+(j/2)*2;
    float angle=(t+p[4])*pow(f[0],-float(j/2*2)/dim)*(p[5] ? -1:1);
    out[i]=(j%2) ? a[base]*sin(angle)+a[base+1]*cos(angle) : a[base]*cos(angle)-a[base+1]*sin(angle);
}

kernel void lm_route_select(device const float *a [[buffer(0)]], device long *out [[buffer(3)]], constant uint *p [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    uint experts=p[1], slot=i%p[2], base=(i/p[2])*experts;
    for(uint e=0;e<experts;++e) {
        uint rank=0;
        for(uint j=0;j<experts;++j) rank+=(a[base+j]>a[base+e] || (a[base+j]==a[base+e] && j<e));
        if(rank==slot) { out[i]=e; return; }
    }
}

kernel void lm_route_weights(device const float *a [[buffer(0)]], device const long *b [[buffer(1)]], device float *out [[buffer(3)]], constant uint *p [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    uint row=i/p[2]; float total=0;
    for(uint s=0;s<p[2];++s) total+=a[row*p[1]+b[row*p[2]+s]];
    out[i]=a[row*p[1]+b[i]]/total;
}

kernel void lm_route_counts(device const long *a [[buffer(0)]], device long *out [[buffer(3)]], constant uint *p [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    long count=0; for(uint j=0;j<p[1];++j) count+=(a[j]==long(i)); out[i]=count;
}

kernel void lm_route_pack(device const long *a [[buffer(0)]], device long *out [[buffer(3)]], constant uint *p [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    uint count=0; for(uint j=0;j<p[1];++j) if(a[j]==long(i)) out[i*p[1]+count++]=j;
}

kernel void lm_route_util(device const long *a [[buffer(0)]], device float *out [[buffer(3)]], constant float *f [[buffer(5)]], uint i [[thread_position_in_grid]]) { out[i]=float(a[i])*f[0]; }

kernel void lm_route_grad(device const float *a [[buffer(0)]], device const float *b [[buffer(1)]], device const long *c [[buffer(2)]], device float *out [[buffer(3)]], constant uint *p [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    uint row=i/p[1], e=i%p[1], base=row*p[2]; float center=0;
    for(uint s=0;s<p[2];++s) center+=a[base+s]*b[base+s];
    float value=0; for(uint s=0;s<p[2];++s) if(c[base+s]==long(e)) value=b[base+s]*(a[base+s]-center);
    out[i]=value;
}

kernel void lm_route_aux_grad(device const float *a [[buffer(0)]], device const float *b [[buffer(1)]], device const float *c [[buffer(2)]], device float *out [[buffer(3)]], constant uint *p [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    uint row=i/p[2], e=i%p[2]; float center=0;
    for(uint j=0;j<p[2];++j) center+=b[row*p[2]+j]*c[j];
    out[i]=a[0]*float(p[2])/p[1]*b[i]*(c[e]-center);
}

kernel void lm_route_gather(device const float *a [[buffer(0)]], device const long *b [[buffer(1)]], device float *out [[buffer(3)]], constant uint *p [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    uint assignment=b[p[1]+i/p[2]], row=assignment/p[3]; out[i]=a[row*p[2]+i%p[2]];
}

kernel void lm_route_scatter(device const float *a [[buffer(0)]], device const long *b [[buffer(1)]], device atomic_float *out [[buffer(3)]], constant uint *p [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    uint assignment=b[p[1]+i/p[2]], row=assignment/p[3]; atomic_fetch_add_explicit(out+row*p[2]+i%p[2],a[i],memory_order_relaxed);
}

kernel void lm_combine(device const float *a [[buffer(0)]], device const float *b [[buffer(1)]], device const long *c [[buffer(2)]], device atomic_float *out [[buffer(3)]], constant uint *p [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    uint assignment=c[p[1]+i/p[2]], row=assignment/p[3]; atomic_fetch_add_explicit(out+row*p[2]+i%p[2],a[i]*b[assignment],memory_order_relaxed);
}

kernel void lm_combine_grad(device const float *a [[buffer(0)]], device const float *b [[buffer(1)]], device const long *c [[buffer(2)]], device float *out [[buffer(3)]], constant uint *p [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    uint assignment=c[p[1]+i/p[2]], row=assignment/p[3]; out[i]=a[row*p[2]+i%p[2]]*b[assignment];
}

kernel void lm_combine_weight_grad(device const float *a [[buffer(0)]], device const float *b [[buffer(1)]], device const long *c [[buffer(2)]], device float *out [[buffer(3)]], constant uint *p [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    uint assignment=c[p[1]+i], row=assignment/p[3]; float total=0;
    for(uint j=0;j<p[2];++j) total+=a[row*p[2]+j]*b[i*p[2]+j]; out[assignment]=total;
}

// Each group normalizes one row. Decoder logits and attention scores have a contiguous last axis.
inline float2 row_stats(device const float *row, uint count, float scale,
                        threadgroup float *scratch, uint lane) {
    float peak = -INFINITY;
    for (uint j = lane; j < count; j += 256) peak = max(peak, row[j]);
    peak = row_reduce<true>(peak, scratch, lane);
    float sum = 0;
    for (uint j = lane; j < count; j += 256) sum += exp((row[j] - peak) * scale);
    return float2(peak, row_reduce<false>(sum, scratch, lane));
}

kernel void lm_head_loss(device const float *logits [[buffer(0)]], device const long *labels [[buffer(1)]],
                         device float *out [[buffer(3)]], constant uint *p [[buffer(4)]],
                         uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
    long label = labels[p[2] + row];
    if (label == -100) {
        if (lane == 0) out[row] = 0;
        return;
    }
    threadgroup float scratch[256];
    device const float *values = logits + row * p[1];
    float2 stats = row_stats(values, p[1], 1, scratch, lane);
    if (lane == 0) {
        // Keep the small log-sum separate from the potentially large unshifted logits.
        volatile float shifted = values[label] - stats.x;
        out[row] = log(stats.y) - shifted;
    }
}

kernel void lm_head_grad(device const float *logits [[buffer(0)]], device const long *labels [[buffer(1)]],
                         device const float *gradient [[buffer(2)]], device float *out [[buffer(3)]],
                         constant uint *p [[buffer(4)]], uint row [[threadgroup_position_in_grid]],
                         uint lane [[thread_index_in_threadgroup]]) {
    uint width = p[1], base = row * width;
    long label = labels[p[2] + row];
    if (label == -100) {
        for (uint j = lane; j < width; j += 256) out[base + j] = 0;
        return;
    }
    threadgroup float scratch[256];
    float2 stats = row_stats(logits + base, width, 1, scratch, lane);
    for (uint j = lane; j < width; j += 256) {
        float prob = exp(logits[base + j] - stats.x) / stats.y;
        out[base + j] = (prob - float(long(j) == label)) * (gradient[0] / p[3]);
    }
}

kernel void lm_causal_softmax(device float *scores [[buffer(3)]],
                              constant uint *p [[buffer(4)]], constant float *f [[buffer(5)]],
                              uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
    uint width = p[1], count = row % width + 1, base = row * width;
    threadgroup float scratch[256];
    float2 stats = row_stats(scores + base, count, f[0], scratch, lane);
    for (uint j = lane; j < width; j += 256)
        scores[base + j] = j < count ? exp((scores[base + j] - stats.x) * f[0]) / stats.y : 0;
}

kernel void lm_causal_softmax_grad(device const float *weights [[buffer(0)]], device float *gradient [[buffer(3)]], constant uint *p [[buffer(4)]],
                                   constant float *f [[buffer(5)]], uint row [[threadgroup_position_in_grid]],
                                   uint lane [[thread_index_in_threadgroup]]) {
    uint width = p[1], count = row % width + 1, base = row * width;
    threadgroup float scratch[256];
    float center = 0;
    for (uint j = lane; j < count; j += 256) center += gradient[base + j] * weights[base + j];
    center = row_reduce<false>(center, scratch, lane);
    for (uint j = lane; j < width; j += 256)
        gradient[base + j] = j < count ? f[0] * weights[base + j] * (gradient[base + j] - center) : 0;
}

kernel void lm_rms_norm(device const float *values [[buffer(0)]], device const float *weight [[buffer(1)]],
                        device float *inverse [[buffer(2)]], device float *out [[buffer(3)]],
                        constant uint *p [[buffer(4)]], constant float *f [[buffer(5)]],
                        uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
    uint width = p[1], base = row * width;
    threadgroup float scratch[256];
    float sum = 0;
    for (uint j = lane; j < width; j += 256) sum += values[base + j] * values[base + j];
    float inv = rsqrt(row_reduce<false>(sum, scratch, lane) / width + f[0]);
    if (lane == 0) inverse[row] = inv;
    for (uint j = lane; j < width; j += 256) out[base + j] = values[base + j] * inv * weight[j];
}

kernel void lm_rms_weighted(device const float *gradient [[buffer(0)]], device const float *weight [[buffer(1)]],
                            device float *out [[buffer(3)]], constant uint *p [[buffer(4)]],
                            uint i [[thread_position_in_grid]]) {
    out[i] = gradient[i] * weight[i % p[1]];
}

kernel void lm_rms_input_grad(device const float *weighted [[buffer(0)]], device const float *values [[buffer(1)]],
                              device const float *inverse [[buffer(2)]], device float *out [[buffer(3)]],
                              constant uint *p [[buffer(4)]], uint row [[threadgroup_position_in_grid]],
                              uint lane [[thread_index_in_threadgroup]]) {
    uint width = p[1], base = row * width;
    threadgroup float scratch[256];
    float dot = 0;
    for (uint j = lane; j < width; j += 256) dot += weighted[base + j] * values[base + j];
    float inv = inverse[row], correction = row_reduce<false>(dot, scratch, lane) / width * inv * inv;
    for (uint j = lane; j < width; j += 256)
        out[base + j] = inv * (weighted[base + j] - values[base + j] * correction);
}

kernel void lm_rms_weight_grad(device const float *gradient [[buffer(0)]], device const float *values [[buffer(1)]],
                               device const float *inverse [[buffer(2)]], device float *out [[buffer(3)]],
                               constant uint *p [[buffer(4)]], uint column [[thread_position_in_grid]]) {
    float sum = 0;
    for (uint row = 0; row < p[1]; ++row) {
        uint i = row * p[0] + column;
        sum += gradient[i] * values[i] * inverse[row];
    }
    out[column] = sum;
}

kernel void lm_kv_heads(device const float *kv [[buffer(0)]], device float *out [[buffer(3)]],
                        constant uint *p [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    uint time = p[1], heads = p[2], kvHeads = p[3], dim = p[4];
    uint t = i / dim % time, head = i / dim / time % heads, batch = i / dim / time / heads;
    out[i] = kv[((batch * time + t) * kvHeads + head / (heads / kvHeads)) * dim + i % dim];
}

kernel void lm_kv_heads_grad(device const float *perHead [[buffer(0)]], device float *out [[buffer(3)]],
                             constant uint *p [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    uint time = p[1], heads = p[2], kvHeads = p[3], dim = p[4], repeats = heads / kvHeads;
    uint kv = i / dim % kvHeads, t = i / dim / kvHeads % time, batch = i / dim / kvHeads / time;
    uint first = ((batch * heads + kv * repeats) * time + t) * dim + i % dim;
    float sum = 0;
    for (uint h = 0; h < repeats; ++h) sum += perHead[first + h * time * dim];
    out[i] = sum;
}

kernel void lm_embedding(device const float *weight [[buffer(0)]], device const long *ids [[buffer(1)]],
                         device float *out [[buffer(3)]], constant uint *p [[buffer(4)]],
                         uint i [[thread_position_in_grid]]) {
    out[i] = weight[ids[i / p[1]] * p[1] + i % p[1]];
}

kernel void lm_embedding_grad(device const float *grad [[buffer(0)]], device const long *segments [[buffer(1)]],
                              device const long *positions [[buffer(2)]], device float *out [[buffer(3)]],
                              constant uint *p [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    uint width = p[1], column = i % width;
    device const long *segment = segments + (i / width) * 3;
    float sum = 0;
    for (long j = 0; j < segment[2]; ++j)
        sum += grad[positions[segment[1] + j] * width + column];
    out[segment[0] * width + column] = sum;
}

kernel void lm_head_rows(device const float *source [[buffer(0)]], device float *out [[buffer(3)]],
                         constant uint *p [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    uint row = p[1] + i / p[2], time = p[3];
    uint index = (row + row / (time - 1)) * p[2] + i % p[2];
    if (p[4]) out[index] += source[i];
    else out[i] = source[index];
}

inline uint lm_tile_offset(uint i, constant uint *p) {
    uint time = p[1], heads = p[2], dim = p[3], start = p[4], rows = p[5];
    uint h = i / (dim * rows);
    return (((h / heads * time + start + (i / dim) % rows) * heads + h % heads) * dim + i % dim);
}

kernel void lm_head_tile(device const float *x [[buffer(0)]], device float *tile [[buffer(3)]],
                         constant uint *p [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    tile[i] = x[lm_tile_offset(i, p)];
}

kernel void lm_store_head_tile(device const float *tile [[buffer(0)]], device float *x [[buffer(3)]],
                               constant uint *p [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    uint offset = lm_tile_offset(i, p);
    if (p[6]) x[offset] += tile[i];
    else x[offset] = tile[i];
}

kernel void lm_tile_probabilities(device float *scores [[buffer(3)]], constant uint *p [[buffer(4)]],
                                  constant float *f [[buffer(5)]], device float2 *saved [[buffer(6)]],
                                  uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
    uint t = p[2] + row % p[3], stride = p[4], base = row * stride;
    threadgroup float scratch[256];
    float2 stats = row_stats(scores + base, t + 1, f[0], scratch, lane);
    float inv = 1 / stats.y;
    if (lane == 0) saved[row / p[3] * p[1] + t] = float2(stats.x, inv);
    for (uint j = lane; j < stride; j += 256)
        scores[base + j] = j <= t ? exp((scores[base + j] - stats.x) * f[0]) * inv : 0;
}

kernel void lm_tile_softmax_grad(device const float2 *saved [[buffer(0)]], device float *ds [[buffer(3)]],
                                 constant uint *p [[buffer(4)]], constant float *f [[buffer(5)]],
                                 device float *prob [[buffer(6)]], uint row [[threadgroup_position_in_grid]],
                                 uint lane [[thread_index_in_threadgroup]]) {
    uint t = p[2] + row % p[3], stride = p[4], base = row * stride;
    float2 stats = saved[row / p[3] * p[1] + t];
    threadgroup float scratch[256];
    float dot = 0;
    for (uint j = lane; j < stride; j += 256) {
        float w = j <= t ? exp((prob[base + j] - stats.x) * f[0]) * stats.y : 0;
        prob[base + j] = w;
        dot += w * ds[base + j];
    }
    float center = row_reduce<false>(dot, scratch, lane);
    for (uint j = lane; j < stride; j += 256)
        ds[base + j] = j <= t ? f[0] * prob[base + j] * (ds[base + j] - center) : 0;
}
