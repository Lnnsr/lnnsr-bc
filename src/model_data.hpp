// SPDX-License-Identifier: MIT
// What a trained model holds (Model::Data), and the codec dispatch on its format.
#pragma once

#include <vector>

#include "codec.hpp"
#include "mixer.hpp"
#include "tables.hpp"

namespace bcmix {

constexpr int kStaticContexts = 4;   // both endpoint models mix four contexts
static_assert(Bc7Codec::kEndpointContexts == kStaticContexts && BcnCodec::kEndpointContexts == kStaticContexts,
              "endpoint models");

struct Model::Data {
    Format format = Format::BC7;
    u64 id = 0;
    std::vector<u8> rank;            // candidate ranking of the endpoint model (mixer::rank_candidates)
    std::vector<i16> static_table;   // kStaticContexts * mixer::kStaticSlots stretched probabilities
    TableFreqs pass1_priors, pass2_priors;
    LookupBuilder lookup;            // decoding lookups of the priors (the start of every lookup pool)

    Data(Format f, std::vector<u8> r, std::vector<i16> s, TableFreqs p1, TableFreqs p2);
};

namespace detail {
struct ModelAccess {
    static const Model::Data& data(const Model& m) { return *m.data_; }
};
}  // namespace detail

inline const Model::Data& model_data(const Model& m) { return detail::ModelAccess::data(m); }

// Calls fn(codec) with the codec of `format`.
template <class Fn>
decltype(auto) with_codec(Format format, Fn&& fn) {
    if (format == Format::BC7) return fn(Bc7Codec{});
    return fn(BcnCodec{static_cast<int>(format)});
}

}  // namespace bcmix
