#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#include <cstring>
#include <deque>
#include <atomic>
#include <mutex>
#include <string>

// Python 只接触 C 接口；Metal 对象及其所有权留在桥接层。
static id<MTLDevice> device;
static id<MTLCommandQueue> queue;
static id<MTLLibrary> library;
static NSMutableDictionary *pipelines;
static thread_local std::string error;
static std::string deviceName;
static std::atomic<uint64_t> dispatches = 0;
struct Submission {
    id<MTLCommandBuffer> command;
    NSUInteger outputBytes;
};
static std::deque<Submission> pending;
static NSUInteger pendingOutputBytes = 0;
static std::mutex pendingMutex;

static int fail(NSString *message) {
    error = [message UTF8String];
    return 0;
}

// Encode a short sequence of dependent operations into the same command buffer.
// Metal retains the bound resources until each submitted command finishes.
static id<MTLCommandBuffer> activeCommand;
static NSUInteger activeOps = 0;
static NSUInteger activeBytes = 0;

static id<MTLCommandBuffer> commandLocked() {
    if (!activeCommand) activeCommand = [queue commandBuffer];
    return activeCommand;
}

static void submitLocked() {
    if (!activeCommand) return;
    [activeCommand commit];
    pending.push_back({activeCommand, activeBytes});
    pendingOutputBytes += activeBytes;
    activeCommand = nil;
    activeOps = 0;
    activeBytes = 0;
}

static int retireFirstLocked() {
    id<MTLCommandBuffer> command = pending.front().command;
    if (command.status < MTLCommandBufferStatusCompleted)
        [command waitUntilCompleted];
    pendingOutputBytes -= pending.front().outputBytes;
    pending.pop_front();
    if (command.status != MTLCommandBufferStatusCompleted)
        return fail(command.error.localizedDescription ?: @"Metal command failed");
    return 1;
}

static int drainLocked() {
    submitLocked();
    while (!pending.empty()) {
        if (!retireFirstLocked()) return 0;
    }
    return 1;
}

static int finishLocked(NSUInteger outputBytes) {
    ++activeOps;
    activeBytes += outputBytes;
    if (activeOps < 12 && activeBytes < (32u << 20)) return 1;
    submitLocked();
    while (!pending.empty()) {
        id<MTLCommandBuffer> first = pending.front().command;
        if (first.status < MTLCommandBufferStatusCompleted &&
            pending.size() < 32 && pendingOutputBytes < (256u << 20)) break;
        if (!retireFirstLocked()) return 0;
    }
    return 1;
}

static MPSMatrix *matrix(void *buffer, NSUInteger rows, NSUInteger columns, NSUInteger batch) {
    MPSMatrixDescriptor *descriptor = [MPSMatrixDescriptor matrixDescriptorWithRows:rows
        columns:columns matrices:batch rowBytes:columns * sizeof(float)
        matrixBytes:rows * columns * sizeof(float) dataType:MPSDataTypeFloat32];
    return [[MPSMatrix alloc] initWithBuffer:(__bridge id<MTLBuffer>)buffer descriptor:descriptor];
}

extern "C" {
const char *q_error() { return error.c_str(); }
const char *q_device_name() { return deviceName.c_str(); }
uint64_t q_dispatches() { return dispatches; }

int q_init(const char *source) {
    @autoreleasepool {
        std::lock_guard<std::mutex> lock(pendingMutex);
        if (library) return 1;
        device = MTLCreateSystemDefaultDevice();
        if (!device) return fail(@"No Metal device available");
        queue = [device newCommandQueue];
        if (!queue) return fail(@"Cannot create Metal command queue");
        NSError *problem = nil;
        MTLCompileOptions *options = [MTLCompileOptions new];
        options.languageVersion = MTLLanguageVersion3_0;
        library = [device newLibraryWithSource:[NSString stringWithUTF8String:source]
                                      options:options error:&problem];
        if (!library) return fail(problem.localizedDescription);
        pipelines = [NSMutableDictionary new];
        deviceName = [device.name UTF8String];
        return 1;
    }
}

void *q_alloc(uint64_t bytes) {
    @autoreleasepool {
        id<MTLBuffer> buffer = [device newBufferWithLength:MAX(bytes, 16)
                                                 options:MTLResourceStorageModeShared];
        if (!buffer) { fail(@"Cannot allocate Metal buffer"); return nullptr; }
        return (__bridge_retained void *)buffer;
    }
}

void q_free(void *buffer) {
    if (buffer) { id released = CFBridgingRelease(buffer); (void)released; }
}

void q_write(void *buffer, const void *source, uint64_t bytes) {
    // contents 返回内部指针，ARC 会延长 buffer 的生命周期至当前自动释放池排空。
    @autoreleasepool {
        if (bytes) std::memcpy([(__bridge id<MTLBuffer>)buffer contents], source, bytes);
    }
}

int q_read(void *buffer, void *target, uint64_t bytes) {
    @autoreleasepool {
        std::lock_guard<std::mutex> lock(pendingMutex);
        if (!drainLocked()) return 0;
        if (bytes) std::memcpy(target, [(__bridge id<MTLBuffer>)buffer contents], bytes);
        return 1;
    }
}

int q_read_range(void *buffer, uint64_t offset, void *target, uint64_t bytes) {
    @autoreleasepool {
        std::lock_guard<std::mutex> lock(pendingMutex);
        if (!drainLocked()) return 0;
        if (bytes) std::memcpy(target, (char *)[(__bridge id<MTLBuffer>)buffer contents] + offset, bytes);
        return 1;
    }
}

int q_write_range(void *buffer, uint64_t offset, const void *source, uint64_t bytes) {
    @autoreleasepool {
        std::lock_guard<std::mutex> lock(pendingMutex);
        if (!drainLocked()) return 0;
        if (bytes) std::memcpy((char *)[(__bridge id<MTLBuffer>)buffer contents] + offset, source, bytes);
        return 1;
    }
}

int q_copy(void *target, void *source, uint64_t bytes) {
    if (!bytes) return 1;
    @autoreleasepool {
        std::lock_guard<std::mutex> lock(pendingMutex);
        id<MTLCommandBuffer> command = commandLocked();
        id<MTLBlitCommandEncoder> encoder = [command blitCommandEncoder];
        [encoder copyFromBuffer:(__bridge id<MTLBuffer>)source sourceOffset:0
                       toBuffer:(__bridge id<MTLBuffer>)target destinationOffset:0 size:bytes];
        [encoder endEncoding];
        return finishLocked(bytes);
    }
}

int q_sync() {
    @autoreleasepool {
        std::lock_guard<std::mutex> lock(pendingMutex);
        return drainLocked();
    }
}

int q_matmul(void *a, void *b, void *out, uint32_t rows, uint32_t inner, uint32_t columns,
             uint32_t batch, uint32_t transposeLeft, uint32_t transposeRight, uint32_t accumulate) {
    @autoreleasepool {
        std::lock_guard<std::mutex> lock(pendingMutex);
        MPSMatrix *am = matrix(a, transposeLeft ? inner : rows, transposeLeft ? rows : inner, batch);
        MPSMatrix *bm = matrix(b, transposeRight ? columns : inner, transposeRight ? inner : columns, batch);
        MPSMatrix *om = matrix(out, rows, columns, batch);
        MPSMatrixMultiplication *kernel = [[MPSMatrixMultiplication alloc] initWithDevice:device
            transposeLeft:transposeLeft transposeRight:transposeRight resultRows:rows resultColumns:columns
            interiorColumns:inner alpha:1 beta:accumulate ? 1 : 0];
        id<MTLCommandBuffer> command = commandLocked();
        [kernel encodeToCommandBuffer:command leftMatrix:am rightMatrix:bm resultMatrix:om];
        ++dispatches;
        return finishLocked(om.data.length);
    }
}

int q_run(const char *name, void **buffers, const uint32_t *meta, uint32_t metaCount,
          const float *scalars, uint32_t scalarCount, uint64_t count, uint32_t groupSize,
          uint32_t extraInputs, uint32_t extraOutputs) {
    if (!count) return 1;
    @autoreleasepool {
        std::lock_guard<std::mutex> lock(pendingMutex);
        NSString *key = [NSString stringWithUTF8String:name];
        id<MTLComputePipelineState> pipeline = pipelines[key];
        if (!pipeline) {
            NSError *problem = nil;
            id<MTLFunction> function = [library newFunctionWithName:key];
            if (!function) return fail(@"Unknown Metal kernel");
            pipeline = [device newComputePipelineStateWithFunction:function error:&problem];
            if (!pipeline) return fail(problem.localizedDescription);
            pipelines[key] = pipeline;
        }
        id<MTLCommandBuffer> command = commandLocked();
        id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
        [encoder setComputePipelineState:pipeline];
        for (int index = 0; index < 4; ++index)
            [encoder setBuffer:(__bridge id<MTLBuffer>)(buffers[index] ?: buffers[3]) offset:0 atIndex:index];
        NSUInteger outputBytes = [(__bridge id<MTLBuffer>)buffers[3] length];
        for (uint32_t i = 0; i < extraInputs + extraOutputs; ++i) {
            id<MTLBuffer> buffer = (__bridge id<MTLBuffer>)buffers[4 + i];
            [encoder setBuffer:buffer offset:0 atIndex:6 + i];
            if (i >= extraInputs) outputBytes += buffer.length;
        }
        [encoder setBytes:meta length:metaCount * sizeof(uint32_t) atIndex:4];
        [encoder setBytes:scalars length:scalarCount * sizeof(float) atIndex:5];
        if (groupSize) {
            [encoder dispatchThreadgroups:MTLSizeMake(count, 1, 1)
                   threadsPerThreadgroup:MTLSizeMake(groupSize, 1, 1)];
        } else {
            NSUInteger width = MIN((NSUInteger)count, pipeline.maxTotalThreadsPerThreadgroup);
            [encoder dispatchThreads:MTLSizeMake(count, 1, 1)
               threadsPerThreadgroup:MTLSizeMake(width, 1, 1)];
        }
        [encoder endEncoding];
        if (!finishLocked(outputBytes)) return 0;
        ++dispatches;
        return 1;
    }
}
}
