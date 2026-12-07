// A loop whose iterations run across the cores, for the tests' CPU references: each iteration
// must write only its own outputs.
#pragma once

#include <dispatch/dispatch.h>

#include <cstddef>

namespace kinomtl::test {

// body(index) for every index below `count`, returning once all have run.
template <typename Body>
void parallel_for(std::size_t count, const Body& body) {
    // dispatch_apply returns once every iteration is done, so the block can reach the body
    // through a pointer; a block would copy it otherwise.
    const Body* const pointer = &body;
    dispatch_apply(count, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                   ^(std::size_t index) {
                     (*pointer)(index);
                   });
}

}  // namespace kinomtl::test
