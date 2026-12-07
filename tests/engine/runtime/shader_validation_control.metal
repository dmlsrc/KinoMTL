#include <metal_stdlib>

using namespace metal;

// One thread reads one element and writes a separate, valid output. The invalid control
// chooses exactly the first element beyond a 16-byte buffer, never an arbitrary address.
kernel void kinomtl_validation_read(device const uint* input [[buffer(0)]],
                                    device uint* output [[buffer(1)]],
                                    constant uint& index [[buffer(2)]]) {
    output[0] = input[index];
}
