// SPDX-License-Identifier: MIT
// GpuDecoder of a build without CUDA.
#include "common.hpp"

namespace bcmix {

struct GpuDecoder::Impl {};

GpuDecoder::GpuDecoder(const Model&) { fail("bcmix was built without CUDA: no GPU decoder"); }
GpuDecoder::~GpuDecoder() = default;
std::vector<Texture> GpuDecoder::decode(const std::vector<std::vector<std::uint8_t>>&) {
    fail("bcmix was built without CUDA: no GPU decoder");
}
float GpuDecoder::last_kernel_milliseconds() const { return 0; }
bool GpuDecoder::available() { return false; }

}  // namespace bcmix
