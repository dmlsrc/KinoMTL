// Dispatch profiling's lead dispatch (Gpu::set_dispatch_timing). A profiled command buffer starts
// with this one-thread dispatch and takes its first timestamp after it: a timestamp taken before
// any dispatch in the command buffer has finished can come out late, anywhere within the first
// dispatch, which then reads short.
#include <metal_stdlib>

[[kernel]] void kinomtl_profile_lead() {}
