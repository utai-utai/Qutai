#include <metal_stdlib>
using namespace metal;

// 统一缓冲区位置：a/b/c 输入，out 输出，p 整数元数据，f 浮点系数。
kernel void pointwise(device const float *a [[buffer(0)]], device const float *b [[buffer(1)]],
                      device float *out [[buffer(3)]], constant uint *p [[buffer(4)]],
                      constant float *f [[buffer(5)]], uint i [[thread_position_in_grid]]) {
    switch (p[1]) {
        case 0: out[i] = a[i] + b[i]; break;
        case 1: out[i] = a[i] - b[i]; break;
        case 2: out[i] = a[i] * b[i]; break;
        case 3: out[i] = a[i] / b[i]; break;
        case 4: out[i] = a[i] * f[0]; break;
        case 5: out[i] = -a[i]; break;
        case 6: out[i] = a[i] * a[i]; break;
        case 7: out[i] = max(a[i], 0.0f); break;
        case 8: out[i] = b[i] > 0 ? a[i] : 0; break;
        case 9: out[i] = f[0]; break;
        case 10: out[i] = a[i] == 0 ? 1 : 0; break;
        case 11: out[i] = b[i] != 0 ? f[0] : a[i]; break;
        case 12: out[i] = clamp(a[i], f[0], f[1]); break;
        case 13: out[i] = a[i] >= f[0] && a[i] <= f[1] ? b[i] : 0; break;
    }
}

kernel void reindex(device const float *a [[buffer(0)]], device float *out [[buffer(3)]],
                    constant uint *p [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    uint rank = p[1], index = i, source = 0;
    for (int axis = int(rank) - 1; axis >= 0; --axis) {
        source += (index % p[2 + axis]) * p[2 + rank + axis];
        index /= p[2 + axis];
    }
    out[i] = a[source];
}

kernel void reduce_sum(device const float *a [[buffer(0)]], device float *out [[buffer(3)]],
                       constant uint *p [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    uint count = p[1], inner = p[2];
    uint base = (i / inner) * count * inner + i % inner;
    float total = 0;
    for (uint k = 0; k < count; ++k) total += a[base + k * inner];
    out[i] = total;
}

kernel void matrix_multiply(device const float *a [[buffer(0)]], device const float *b [[buffer(1)]],
                            device float *out [[buffer(3)]], constant uint *p [[buffer(4)]],
                            uint i [[thread_position_in_grid]]) {
    uint rows = p[1], columns = p[2], inner = p[3], rank = p[4];
    uint batch = i / (rows * columns), row = (i / columns) % rows, column = i % columns;
    uint left = 0, right = 0;
    for (int axis = int(rank) - 1; axis >= 0; --axis) {
        uint position = batch % p[5 + axis];
        batch /= p[5 + axis];
        left += position * p[5 + rank + axis];
        right += position * p[5 + 2 * rank + axis];
    }
    float total = 0;
    for (uint k = 0; k < inner; ++k) total += a[left + row * inner + k] * b[right + k * columns + column];
    out[i] = total;
}

kernel void adamw_update(device const float *values [[buffer(0)]], device const float *gradient [[buffer(1)]],
                         device const float *average [[buffer(2)]], device float *out [[buffer(3)]],
                         constant float *f [[buffer(5)]], device const float *square [[buffer(6)]],
                         device float *nextAverage [[buffer(7)]], device float *nextSquare [[buffer(8)]],
                         uint i [[thread_position_in_grid]]) {
    float g = gradient[i];
    float m = f[1] * average[i] + (1 - f[1]) * g;
    float v = f[2] * square[i] + (1 - f[2]) * (g * g);
    nextAverage[i] = m;
    nextSquare[i] = v;
    out[i] = values[i] * f[6] - f[0] * (m / f[3]) / (sqrt(v / f[4]) + f[5]);
}

inline float erf_value(float x) {
    float a = abs(x), t = 1.0f / (1.0f + 0.3275911f * a);
    float y = 1 - (((((1.061405429f*t - 1.453152027f)*t + 1.421413741f)*t - 0.284496736f)*t + 0.254829592f)*t)*exp(-a*a);
    return x < 0 ? -y : y;
}

kernel void math_unary(device const float *a [[buffer(0)]], device const float *b [[buffer(1)]],
                       device float *out [[buffer(3)]], constant uint *p [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    float x = a[i];
    switch (p[1]) {
        case 0: out[i] = exp(x); break;
        case 1: out[i] = log(x); break;
        case 2: out[i] = x * (1 + erf_value(x * 0.7071067811865475f)) * 0.5f; break;
        case 3: out[i] = b[i] * ((1 + erf_value(x * 0.7071067811865475f))*0.5f + x*exp(-x*x*0.5f)*0.3989422804014327f); break;
        case 4: out[i] = rsqrt(x); break;
        case 5: out[i] = tanh(x); break;
        case 6: out[i] = atan(x); break;
        case 7: { float y=tanh(x); out[i] = b[i]*(1-y*y); break; }
        case 8: out[i] = b[i]/(1+x*x); break;
    }
}

kernel void fill_index(device long *out [[buffer(3)]], constant uint *p [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    out[i] = as_type<long>((ulong(p[2]) << 32) | p[1]);
}

kernel void gather_float(device const float *a [[buffer(0)]], device const long *b [[buffer(1)]], device float *out [[buffer(3)]], uint i [[thread_position_in_grid]]) { out[i] = a[b[i]]; }
kernel void gather_wide(device const uint2 *a [[buffer(0)]], device const long *b [[buffer(1)]], device uint2 *out [[buffer(3)]], uint i [[thread_position_in_grid]]) { out[i] = a[b[i]]; }

kernel void scatter_float(device const float *a [[buffer(0)]], device const long *b [[buffer(1)]],
                          device float *out [[buffer(3)]], constant uint *p [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    float total = 0;
    for (uint k=0; k<p[1]; ++k) if (b[k] == long(i)) total += a[k];
    out[i] = total;
}

kernel void concat_float(device const float *a [[buffer(0)]], device float *out [[buffer(3)]], constant uint *p [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    out[(i/p[1])*p[2] + p[3] + i%p[1]] = a[i];
}
kernel void concat_wide(device const uint2 *a [[buffer(0)]], device uint2 *out [[buffer(3)]], constant uint *p [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    out[(i/p[1])*p[2] + p[3] + i%p[1]] = a[i];
}

// Validate real values by their IEEE bits even under Metal fast math.
kernel void check_values(device const float *values [[buffer(0)]], device atomic_uint *invalid [[buffer(3)]],
                         constant uint *p [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    uint bits = as_type<uint>(values[i]);
    bool valid = (bits & 0x7fffffffu) < 0x7f800000u;
    if (p[1] == 1) valid = valid && values[i] > 0;
    if (p[1] == 2) valid = valid && values[i] >= 0;
    if (p[1] == 3) valid = valid || bits == 0xff800000u;
    if (p[1] == 4) valid = (bits & 0x7fffffffu) == 0 || bits == 0x3f800000u;
    if (!valid) atomic_store_explicit(invalid, 1u, memory_order_relaxed);
}

kernel void row_argmax(device const float *a [[buffer(0)]], device long *out [[buffer(3)]], constant uint *p [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    uint count=p[1], inner=p[2], base=(i/inner)*count*inner+i%inner, best=0;
    for (uint k=1; k<count; ++k) if(a[base+k*inner]>a[base+best*inner]) best=k;
    out[i]=best;
}

kernel void cross_entropy_rows(device const float *a [[buffer(0)]], device const long *b [[buffer(1)]], device float *out [[buffer(3)]], constant uint *p [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    uint count=p[1], base=i*count;
    float largest=-INFINITY, total=0;
    for(uint k=0;k<count;++k) largest=max(largest,a[base+k]);
    for(uint k=0;k<count;++k) total+=exp(a[base+k]-largest);
    out[i]=log(total)+largest-a[base+b[i]];
}

kernel void cross_entropy_grad(device const float *a [[buffer(0)]], device const long *b [[buffer(1)]], device const float *c [[buffer(2)]], device float *out [[buffer(3)]], constant uint *p [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    out[i]=(a[i]-(long(i%p[1])==b[i/p[1]] ? 1.0f:0.0f))*c[0]/p[2];
}

// All callers dispatch full 256-thread groups. The final barrier lets callers reuse scratch.
template <bool maximum, typename T>
inline T row_reduce(T value, threadgroup T *scratch, uint lane) {
    scratch[lane] = value;
    for (uint stride = 128; stride; stride /= 2) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane < stride)
            scratch[lane] = maximum ? max(scratch[lane], scratch[lane + stride])
                                    : scratch[lane] + scratch[lane + stride];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    T result = scratch[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return result;
}

kernel void row_softmax(device const float *a [[buffer(0)]], device float *out [[buffer(3)]],
                        constant uint *p [[buffer(4)]], uint row [[threadgroup_position_in_grid]],
                        uint lane [[thread_index_in_threadgroup]]) {
    uint width = p[1], stride = p[2], base = (row / stride) * width * stride + row % stride;
    threadgroup float scratch[256];
    float peak = -INFINITY;
    for (uint k = lane; k < width; k += 256)
        peak = max(peak, a[base + k * stride]);
    peak = row_reduce<true>(peak, scratch, lane);
    float total = 0;
    for (uint k = lane; k < width; k += 256)
        total += exp(a[base + k * stride] - peak);
    total = row_reduce<false>(total, scratch, lane);
    float logTotal = p[3] ? log(total) : 0;
    for (uint k = lane; k < width; k += 256) {
        uint i = base + k * stride;
        float shifted = a[i] - peak;
        out[i] = p[3] ? shifted - logTotal : exp(shifted) / total;
    }
}

kernel void vector_norm(device const float *data [[buffer(0)]], device float *out [[buffer(3)]],
                        constant uint *p [[buffer(4)]], uint group [[threadgroup_position_in_grid]],
                        uint lane [[thread_index_in_threadgroup]]) {
    threadgroup uint magnitudes[256];
    threadgroup float sums[256];
    uint magnitude = 0;
    ulong start = ulong(group) * 256 + lane, stride = ulong(p[0]) * 256;
    float squares = 0;
    for (ulong i = start; i < p[1]; i += stride) {
        float value = data[i];
        magnitude = max(magnitude, as_type<uint>(value) & 0x7fffffffu);
        squares += value * value;
    }
    // Comparing the IEEE magnitude bits also propagates NaN and infinity under Metal fast math.
    magnitude = row_reduce<true>(magnitude, magnitudes, lane);
    float peak = as_type<float>(magnitude);
    if (magnitude == 0 || magnitude >= 0x7f800000u) {
        if (lane == 0) out[p[2] + group] = peak;
        return;
    }
    // This interval keeps the squared peak normal and the sum finite even at 2^32 elements.
    // Outside it, rescale as before to handle very small and very large gradients.
    if (peak >= 0x1p-32f && peak <= 0x1p45f) {
        float sum = row_reduce<false>(squares, sums, lane);
        if (lane == 0) out[p[2] + group] = sqrt(sum);
        return;
    }
    float total = 0;
    for (ulong i = start; i < p[1]; i += stride) {
        float x = precise::divide(data[i], peak);
        total += x * x;
    }
    total = row_reduce<false>(total, sums, lane);
    if (lane == 0) out[p[2] + group] = peak * sqrt(total);
}

// p: output count, N,C,H,W,O,KH,KW,SH,SW,PH,PW,OH,OW,bias
kernel void convolution(device const float *a [[buffer(0)]], device const float *b [[buffer(1)]], device const float *c [[buffer(2)]], device float *out [[buffer(3)]], constant uint *p [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    uint ow=i%p[13], oh=(i/p[13])%p[12], oc=(i/(p[12]*p[13]))%p[5], n=i/(p[5]*p[12]*p[13]);
    float total=p[14] ? c[oc]:0;
    for(uint ic=0;ic<p[2];++ic) for(uint ky=0;ky<p[6];++ky) for(uint kx=0;kx<p[7];++kx) {
        int y=int(oh*p[8]+ky)-int(p[10]), x=int(ow*p[9]+kx)-int(p[11]);
        if(y>=0 && y<int(p[3]) && x>=0 && x<int(p[4]))
            total+=a[((n*p[2]+ic)*p[3]+y)*p[4]+x]*b[((oc*p[2]+ic)*p[6]+ky)*p[7]+kx];
    }
    out[i]=total;
}

kernel void convolution_input_grad(device const float *a [[buffer(0)]], device const float *b [[buffer(1)]], device float *out [[buffer(3)]], constant uint *p [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    uint x=i%p[4], y=(i/p[4])%p[3], ic=(i/(p[3]*p[4]))%p[2], n=i/(p[2]*p[3]*p[4]);
    float total=0;
    for(uint oc=0;oc<p[5];++oc) for(uint ky=0;ky<p[6];++ky) for(uint kx=0;kx<p[7];++kx) {
        int yy=int(y+p[10])-int(ky), xx=int(x+p[11])-int(kx);
        if(yy>=0 && xx>=0 && yy%p[8]==0 && xx%p[9]==0) {
            uint oh=yy/p[8], ow=xx/p[9];
            if(oh<p[12] && ow<p[13]) total+=a[((n*p[5]+oc)*p[12]+oh)*p[13]+ow]*b[((oc*p[2]+ic)*p[6]+ky)*p[7]+kx];
        }
    }
    out[i]=total;
}

kernel void convolution_weight_grad(device const float *a [[buffer(0)]], device const float *b [[buffer(1)]], device float *out [[buffer(3)]], constant uint *p [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    uint kx=i%p[7], ky=(i/p[7])%p[6], ic=(i/(p[6]*p[7]))%p[2], oc=i/(p[2]*p[6]*p[7]);
    float total=0;
    for(uint n=0;n<p[1];++n) for(uint oh=0;oh<p[12];++oh) for(uint ow=0;ow<p[13];++ow) {
        int y=int(oh*p[8]+ky)-int(p[10]), x=int(ow*p[9]+kx)-int(p[11]);
        if(y>=0 && y<int(p[3]) && x>=0 && x<int(p[4])) total+=a[((n*p[5]+oc)*p[12]+oh)*p[13]+ow]*b[((n*p[2]+ic)*p[3]+y)*p[4]+x];
    }
    out[i]=total;
}

kernel void pool_indices(device const float *a [[buffer(0)]], device long *out [[buffer(3)]], constant uint *p [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    uint ow=i%p[13], oh=(i/p[13])%p[12], plane=i/(p[12]*p[13]);
    float largest=-INFINITY; long best=-1;
    for(uint ky=0;ky<p[6];++ky) for(uint kx=0;kx<p[7];++kx) {
        int y=int(oh*p[8]+ky)-int(p[10]), x=int(ow*p[9]+kx)-int(p[11]);
        if(y>=0 && y<int(p[3]) && x>=0 && x<int(p[4])) {
            uint index=(plane*p[3]+y)*p[4]+x;
            if(best<0 || a[index]>largest) { largest=a[index]; best=index; }
        }
    }
    out[i]=best;
}

kernel void scatter_add(device const float *a [[buffer(0)]], device const long *b [[buffer(1)]], device atomic_float *out [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    atomic_fetch_add_explicit(&out[b[i]], a[i], memory_order_relaxed);
}

inline float2 cmul(float2 a,float2 b) { return float2(a.x*b.x-a.y*b.y,a.x*b.y+a.y*b.x); }
inline float2 cconj(float2 a) { return float2(a.x,-a.y); }

kernel void complex_pointwise(device const float2 *a [[buffer(0)]], device const float2 *b [[buffer(1)]], device float2 *out [[buffer(3)]], constant uint *p [[buffer(4)]], constant float *f [[buffer(5)]], uint i [[thread_position_in_grid]]) {
    switch(p[1]) {
        case 0: out[i]=a[i]+b[i]; break;
        case 1: out[i]=a[i]-b[i]; break;
        case 2: out[i]=cmul(a[i],b[i]); break;
        case 3: out[i]=cmul(a[i],cconj(b[i]))/dot(b[i],b[i]); break;
        case 4: out[i]=a[i]*f[0]; break;
        case 5: out[i]=-a[i]; break;
        case 9: out[i]=float2(f[0],f[1]); break;
    }
}

kernel void zero_state(device float2 *out [[buffer(3)]], uint i [[thread_position_in_grid]]) { out[i]=float2(i==0 ? 1:0,0); }

kernel void quantum_gate(device const float2 *a [[buffer(0)]], device const float2 *b [[buffer(1)]], device float2 *out [[buffer(3)]], constant uint *p [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    uint wires=p[1], dimension=1u<<wires, row=0, base=i;
    for(uint j=0;j<wires;++j) { row=2*row+((i>>p[2+j])&1u); base&=~(1u<<p[2+j]); }
    float2 total=0;
    for(uint column=0;column<dimension;++column) {
        uint source=base;
        for(uint j=0;j<wires;++j) source|=((column>>(wires-1-j))&1u)<<p[2+j];
        total+=cmul(b[row*dimension+column],a[source]);
    }
    out[i]=total;
}

inline uint outcome(uint index,constant uint *p) {
    uint result=0;
    for(uint j=0;j<p[2];++j) result=2*result+((index>>p[3+j])&1u);
    return result;
}

kernel void quantum_probabilities(device const float2 *a [[buffer(0)]], device float *out [[buffer(3)]], constant uint *p [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    uint qubits=p[1], wires=p[2], base=0;
    for(uint j=0;j<wires;++j) base|=((i>>(wires-1-j))&1u)<<p[3+j];
    float total=0;
    for(uint other=0;other<(1u<<(qubits-wires));++other) {
        uint index=base;
        for(uint j=0;j<qubits-wires;++j) index|=((other>>j)&1u)<<p[3+wires+j];
        total+=dot(a[index],a[index]);
    }
    out[i]=total;
}

kernel void quantum_collapse(device const float2 *a [[buffer(0)]], device float2 *out [[buffer(3)]], constant uint *p [[buffer(4)]], constant float *f [[buffer(5)]], uint i [[thread_position_in_grid]]) {
    out[i]=outcome(i,p)==p[3+p[2]] ? a[i]*f[0]:float2(0);
}

kernel void quantum_probability_grad(device const float2 *a [[buffer(0)]], device const float *b [[buffer(1)]], device float2 *out [[buffer(3)]], constant uint *p [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    out[i]=a[i]*b[outcome(i,p)];
}

// 每组归约一块；下一次调度继续归约各组写出的部分和。
enum : uint { inner_width = 256, inner_items = 4 };

template <typename T>
inline void inner_group_sum(T value, threadgroup T *partial, device T *out, uint group, uint lane, float scale) {
    partial[lane] = value;
    for (uint stride = inner_width / 2; stride > 0; stride /= 2) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane < stride) partial[lane] += partial[lane + stride];
    }
    if (lane == 0) out[group] = partial[0] * scale;
}

kernel void inner_real(device const float *a [[buffer(0)]], device const float *b [[buffer(1)]],
                       device float *out [[buffer(3)]], constant uint *p [[buffer(4)]], constant float *f [[buffer(5)]],
                       uint group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
    threadgroup float partial[inner_width];
    float total = 0;
    uint index = group * (inner_width * inner_items) + lane;
    for (uint i = 0; i < inner_items && index < p[1]; ++i, index += inner_width)
        total += p[2] ? a[index] * b[index] : a[index];
    inner_group_sum(total, partial, out, group, lane, f[0]);
}

kernel void inner_complex(device const float2 *a [[buffer(0)]], device const float2 *b [[buffer(1)]],
                          device float2 *out [[buffer(3)]], constant uint *p [[buffer(4)]], constant float *f [[buffer(5)]],
                          uint group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
    threadgroup float2 partial[inner_width];
    float2 total = 0;
    uint index = group * (inner_width * inner_items) + lane;
    for (uint i = 0; i < inner_items && index < p[1]; ++i, index += inner_width)
        total += p[2] ? cmul(cconj(a[index]), b[index]) : a[index];
    inner_group_sum(total, partial, out, group, lane, f[0]);
}

kernel void inner_complex_real(device const float2 *a [[buffer(0)]], device const float2 *b [[buffer(1)]],
                               device float *out [[buffer(3)]], constant uint *p [[buffer(4)]], constant float *f [[buffer(5)]],
                               uint group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
    threadgroup float partial[inner_width];
    float total = 0;
    uint index = group * (inner_width * inner_items) + lane;
    for (uint i = 0; i < inner_items && index < p[1]; ++i, index += inner_width)
        total += dot(a[index], b[index]);
    inner_group_sum(total, partial, out, group, lane, f[0]);
}

kernel void weighted_complex(device const float2 *a [[buffer(0)]], device const float *b [[buffer(1)]], device float2 *out [[buffer(3)]], constant uint *p [[buffer(4)]], uint i [[thread_position_in_grid]]) { out[i]=a[i]*b[p[1]]; }
kernel void weighted_real(device const float *a [[buffer(0)]], device const float *b [[buffer(1)]], device float *out [[buffer(3)]], constant uint *p [[buffer(4)]], uint i [[thread_position_in_grid]]) { out[i]=a[i]*b[p[1]]; }

// 设备旋转角度：位移、RX/RY/RZ、伴随、导数。
kernel void quantum_rotation(device const float2 *a [[buffer(0)]], device const float *b [[buffer(1)]], device float2 *out [[buffer(3)]], constant uint *p [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    uint bit = (i >> p[1]) & 1u, other = i ^ (1u << p[1]);
    float angle = (b[0] + (p[4] ? 3.14159265358979323846f : 0)) * (p[3] ? -0.5f : 0.5f);
    float c = cos(angle), s = sin(angle), factor = p[4] ? 0.5f : 1.0f;
    if (p[2] == 0) out[i] = factor * (c*a[i] + cmul(float2(0,-s), a[other]));
    else if (p[2] == 1) out[i] = factor * (c*a[i] + (bit ? s : -s)*a[other]);
    else out[i] = factor * cmul(float2(c, bit ? s : -s), a[i]);
}
