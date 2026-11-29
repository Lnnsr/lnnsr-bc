// SPDX-License-Identifier: MIT
// The GPU decoder. A batch of textures is decoded with four kernel launches, in the order of passes.hpp:
//   pass 1:  one warp per band segment (kPass1Band block rows x kSegment columns), lane j = block row j. The lanes
//            work along a wavefront, so a block's left, top and top-left neighbours are decoded before it; their
//            headers come from registers by warp shuffles. Endpoint bits are decoded in lockstep: every lane reads
//            the band's model state, the warp synchronizes, every lane adds its updates (integer atomics, so their
//            order does not matter), the warp synchronizes again.
//   records: one thread per block.
//   pass 2:  one warp per 32 texel rows (two independent bands of kPass2Band rows), lane = texel row, again along
//            a wavefront.
//   write:   one thread per block serializes it.
// Files with a zstd payload are decoded on the CPU.
#include <cuda_runtime.h>

#include <cstring>

#include "container.hpp"
#include "model_data.hpp"

namespace bcmix {

namespace bc7 {
static __device__ Tables g_tables;   // host_tables(), uploaded by the GpuDecoder constructor
__device__ const Tables& device_tables() { return g_tables; }
}  // namespace bc7

namespace {

static_assert(kPass1Band == kWarp && kWarp % kPass2Band == 0, "band layout");
constexpr unsigned kFullMask = 0xffffffffu;
constexpr std::size_t kStateBytes = sizeof(mixer::Count) * kStaticContexts * mixer::kAdaptiveSlots;

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) fail(std::string("CUDA error in ") + what + ": " + cudaGetErrorString(e));
}

// A device allocation that only grows.
class DeviceBuffer {
public:
    DeviceBuffer() = default;
    ~DeviceBuffer() { cudaFree(p_); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    // Returns true if the buffer was reallocated (its contents are then lost).
    bool reserve(std::size_t bytes) {
        if (bytes <= size_) return false;
        cudaFree(p_);
        p_ = nullptr;
        size_ = 0;
        check(cudaMalloc(&p_, bytes), "cudaMalloc");
        size_ = bytes;
        return true;
    }
    template <class T>
    T* get() const {
        return static_cast<T*>(p_);
    }
    template <class T>
    void upload(const std::vector<T>& v, std::size_t offset_bytes = 0) {
        reserve(offset_bytes + v.size() * sizeof(T));
        check(cudaMemcpy(static_cast<char*>(p_) + offset_bytes, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice),
              "cudaMemcpy");
    }

private:
    void* p_ = nullptr;
    std::size_t size_ = 0;
};

struct DeviceTexture {
    int bw, bh;
    u64 first_block;   // in the batch's block array
    u32 first_stream;  // its pass-1 streams, then its pass-2 streams
    u32 first_state;   // its first band-segment model state
    LookupView lookup;
};

struct Pass1Job {
    u32 texture;
    int first_row, segment;
};

struct Pass2Job {
    u32 texture;
    int first_row;   // texel row
};

struct BatchView {
    const DeviceTexture* textures;
    const u8* data;           // all streams of the batch
    const u64* stream_end;    // end of each stream in data (a stream starts where the previous one ends)
    void* blocks;
    u32* records;
    mixer::Count* counts;
    const i16* static_table;
    const u8* rank;
    const i16* stretch;
    const i16* squash;
    u8* output;
};

__device__ inline void open_stream(const BatchView& b, u32 stream, const u8*& begin, const u8*& end) {
    begin = b.data + (stream ? b.stream_end[stream - 1] : 0);
    end = b.data + b.stream_end[stream];
}

template <class Codec>
__global__ void __launch_bounds__(kWarp) pass1_kernel(Codec codec, BatchView b, const Pass1Job* jobs) {
    using Block = typename Codec::Block;
    constexpr int kWords = Codec::kHeaderWords;
    const Pass1Job job = jobs[blockIdx.x];
    const DeviceTexture& t = b.textures[job.texture];
    const int lane = static_cast<int>(threadIdx.x), bw = t.bw, segments = segments_per_row(bw);
    const int rows = min(kPass1Band, t.bh - job.first_row), row = job.first_row + lane;
    const int x0 = job.segment * kSegment, len = min(kSegment, bw - x0);
    const bool on = lane < rows;

    SymbolDecoder cd;
    cd.view = &t.lookup;
    if (on) {
        const u8 *begin, *end;
        open_stream(b, t.first_stream + static_cast<u32>(row * segments + job.segment), begin, end);
        cd.rd.init(begin, end);
    }
    extern __shared__ int weights[];
    for (int q = lane; q < Codec::kWeightWords; q += kWarp) weights[q] = mixer::kWeightInit;
    __syncwarp();
    const u64 state = t.first_state + static_cast<u64>(job.first_row / kPass1Band) * segments + job.segment;
    const mixer::State S{b.counts + state * kStaticContexts * mixer::kAdaptiveSlots, weights, b.static_table, b.rank,
                         nullptr, nullptr};
    const mixer::Lut lut{b.stretch, b.squash};
    typename Codec::Lane model{};
    typename Codec::RowState rs;
    Block* row_blocks = static_cast<Block*>(b.blocks) + t.first_block + static_cast<u64>(on ? row : 0) * bw + x0;

    u32 current[kWords], previous[kWords];   // headers of this lane's last block and of the one before
    for (int w = 0; w < kWords; w++) current[w] = previous[w] = 0;
    for (int s = 0; s < len + rows - 1; s++) {
        u32 top_words[kWords], top_left_words[kWords];
        for (int w = 0; w < kWords; w++) {
            top_words[w] = __shfl_up_sync(kFullMask, current[w], 1);
            top_left_words[w] = __shfl_up_sync(kFullMask, previous[w], 1);
        }
        const int i = s - lane;
        const bool active = on && i >= 0 && i < len;
        Block left, top, top_left, mine{};
        memcpy(&left, current, sizeof current);
        memcpy(&top, top_words, sizeof top_words);
        memcpy(&top_left, top_left_words, sizeof top_left_words);
        const Block* left_p = i > 0 ? &left : nullptr;
        const Block* top_p = lane > 0 ? &top : nullptr;
        bool endpoints = false;
        if (active) {
            const Block* match;
            bool copied;
            endpoints = codec.code_header(cd, nullptr, mine, row_blocks, i, x0, left_p, top_p, rs, match, copied);
            if (endpoints) codec.begin(model, mine, left_p, top_p, left_p && top_p ? &top_left : nullptr, match, nullptr);
        }
        while (__any_sync(kFullMask, endpoints && model.more())) {
            const bool more = endpoints && model.more();
            if (more) model.read(cd, S, lut);
            __syncwarp();
            if (more) model.update(S);
            __threadfence_block();
            __syncwarp();
        }
        if (active) {
            row_blocks[i] = mine;
            for (int w = 0; w < kWords; w++) previous[w] = current[w];
            memcpy(current, &mine, sizeof current);
        }
    }
}

template <class Codec>
__global__ void records_kernel(Codec codec, BatchView b, u64 blocks) {
    const u64 i = static_cast<u64>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < blocks)
        codec.write_records(static_cast<const typename Codec::Block*>(b.blocks)[i], b.records + i * Codec::kRecordWords);
}

template <class Codec>
__global__ void pass2_kernel(Codec codec, BatchView b, const Pass2Job* jobs, int job_count) {
    using Block = typename Codec::Block;
    const int warp = static_cast<int>((static_cast<u64>(blockIdx.x) * blockDim.x + threadIdx.x) / kWarp);
    const int lane = static_cast<int>(threadIdx.x % kWarp), band_row = lane % kPass2Band;
    if (warp >= job_count) return;   // uniform across the warp
    const Pass2Job job = jobs[warp];
    const DeviceTexture& t = b.textures[job.texture];
    const int bw = t.bw, width = 4 * bw, y = job.first_row + lane;
    const bool on = y < 4 * t.bh;

    IndexDecoder cd;
    cd.pool = t.lookup.pool;
    cd.offsets = t.lookup.pass2;
    cd.contexts = t.lookup.pass2_contexts;
    if (on) {
        const u8 *begin, *end;
        open_stream(b, t.first_stream + static_cast<u32>(t.bh * segments_per_row(bw) + y), begin, end);
        cd.rd.init(begin, end);
    }
    Block* blocks = static_cast<Block*>(b.blocks) + t.first_block;
    const u32* records = b.records + t.first_block * Codec::kRecordWords;
    u32 current = 0, previous = 0;   // this lane's last pixel and the one before
    for (int s = 0; s < width + kPass2Band - 1; s++) {
        const u32 top = __shfl_up_sync(kFullMask, current, 1), top_left = __shfl_up_sync(kFullMask, previous, 1);
        const int x = s - band_row;
        u32 pixel = current;
        if (on && x >= 0 && x < width)
            pixel = codec.code_texel(cd, records, blocks, bw, x, y, current, top, top_left, x > 0, band_row > 0);
        previous = current;
        current = pixel;
    }
}

template <class Codec>
__global__ void write_kernel(Codec codec, BatchView b, u64 blocks, int block_bytes) {
    const u64 i = static_cast<u64>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < blocks) codec.serialize(static_cast<const typename Codec::Block*>(b.blocks)[i], b.output + i * block_bytes);
}

unsigned grid_for(u64 threads, unsigned block) { return static_cast<unsigned>((threads + block - 1) / block); }

// A file waiting in the current batch.
struct Pending {
    std::size_t index;
    FileHeader header;
    PayloadView payload;
};

}  // namespace

struct GpuDecoder::Impl {
    Model model;
    std::size_t budget = 0;   // device bytes per batch
    LookupBuilder lookup;
    bool priors_resident = false;
    DeviceBuffer static_table, rank, luts, pool, offsets, textures, data, stream_end, pass1_jobs, pass2_jobs, blocks,
        records, counts, output;
    cudaEvent_t start = nullptr, stop = nullptr;
    float kernel_ms = 0;

    explicit Impl(const Model& m) : model(m), lookup(model_data(m).lookup) {}
    ~Impl() {
        if (start) cudaEventDestroy(start);
        if (stop) cudaEventDestroy(stop);
    }

    template <class Codec>
    std::size_t bytes_of(const Codec& codec, const FileHeader& h, const PayloadView& p) const {
        const std::size_t n = static_cast<std::size_t>(h.blocks_wide()) * h.blocks_high();
        const std::size_t states =
            static_cast<std::size_t>((h.blocks_high() + kPass1Band - 1) / kPass1Band) * segments_per_row(h.blocks_wide());
        return states * kStateBytes + p.stream_bytes() +
               n * (sizeof(typename Codec::Block) + Codec::kRecordWords * sizeof(u32) + codec.block_bytes());
    }

    template <class Codec>
    void run(const Codec& codec, const std::vector<Pending>& batch, std::vector<Texture>& out);
};

template <class Codec>
void GpuDecoder::Impl::run(const Codec& codec, const std::vector<Pending>& batch, std::vector<Texture>& out) {
    using Block = typename Codec::Block;
    const Model::Data& m = model_data(model);

    // Host side: frequency tables, stream layout and jobs.
    lookup.clear();
    std::vector<LookupBuilder::Entry> entries;
    std::vector<DeviceTexture> host_textures;
    std::vector<u8> host_data;
    std::vector<u64> host_ends;
    std::vector<Pass1Job> jobs1;
    std::vector<Pass2Job> jobs2;
    u64 block_count = 0;
    u32 state_count = 0;
    for (const Pending& p : batch) {
        BitReader table_bits(p.payload.tables, p.payload.table_bytes);
        const TableFreqs tables1 = read_tables(m.pass1_priors, table_bits);
        const TableFreqs tables2 = read_tables(m.pass2_priors, table_bits);
        entries.push_back(lookup.add(tables1, tables2));

        const int bw = p.header.blocks_wide(), bh = p.header.blocks_high(), segments = segments_per_row(bw);
        const u32 texture = static_cast<u32>(host_textures.size());
        host_textures.push_back({bw, bh, block_count, static_cast<u32>(host_ends.size()), state_count, {}});
        const u64 base = host_data.size();
        host_data.insert(host_data.end(), p.payload.stream_data, p.payload.stream_data + p.payload.stream_bytes());
        for (std::size_t e : p.payload.ends) host_ends.push_back(base + e);
        for (int r = 0; r < bh; r += kPass1Band)
            for (int s = 0; s < segments; s++) jobs1.push_back({texture, r, s});
        for (int y = 0; y < 4 * bh; y += kWarp) jobs2.push_back({texture, y});
        block_count += static_cast<u64>(bw) * bh;
        state_count += static_cast<u32>(((bh + kPass1Band - 1) / kPass1Band) * segments);
    }

    // Device side: the lookup pool keeps the priors at its start across batches.
    const std::vector<u32>& host_pool = lookup.pool();
    if (pool.reserve(host_pool.size() * sizeof(u32)) || !priors_resident) {
        check(cudaMemcpy(pool.get<u32>(), host_pool.data(), host_pool.size() * sizeof(u32), cudaMemcpyHostToDevice),
              "cudaMemcpy");
        priors_resident = true;
    } else {
        const std::size_t prior = lookup.prior_words();
        check(cudaMemcpy(pool.get<u32>() + prior, host_pool.data() + prior, (host_pool.size() - prior) * sizeof(u32),
                         cudaMemcpyHostToDevice),
              "cudaMemcpy");
    }
    offsets.upload(lookup.offsets());
    for (std::size_t i = 0; i < host_textures.size(); i++)
        host_textures[i].lookup = lookup.view(entries[i], pool.get<u32>(), offsets.get<u32>());
    textures.upload(host_textures);
    host_data.resize(host_data.size() + 16, 0);   // keeps the stream buffer non-empty
    data.upload(host_data);
    stream_end.upload(host_ends);
    pass1_jobs.upload(jobs1);
    pass2_jobs.upload(jobs2);
    blocks.reserve(block_count * sizeof(Block));
    records.reserve(block_count * Codec::kRecordWords * sizeof(u32));
    counts.reserve(state_count * kStateBytes);
    output.reserve(block_count * codec.block_bytes());

    const BatchView view{textures.get<DeviceTexture>(), data.get<u8>(), stream_end.get<u64>(), blocks.get<void>(),
                         records.get<u32>(), counts.get<mixer::Count>(), static_table.get<i16>(), rank.get<u8>(),
                         luts.get<i16>(), luts.get<i16>() + 4096, output.get<u8>()};
    check(cudaEventRecord(start), "cudaEventRecord");
    check(cudaMemsetAsync(counts.get<void>(), 0, state_count * kStateBytes), "cudaMemsetAsync");
    pass1_kernel<Codec><<<static_cast<unsigned>(jobs1.size()), kWarp, Codec::kWeightWords * sizeof(int)>>>(
        codec, view, pass1_jobs.get<Pass1Job>());
    records_kernel<Codec><<<grid_for(block_count, 256), 256>>>(codec, view, block_count);
    pass2_kernel<Codec><<<grid_for(jobs2.size() * kWarp, 128), 128>>>(codec, view, pass2_jobs.get<Pass2Job>(),
                                                                       static_cast<int>(jobs2.size()));
    write_kernel<Codec><<<grid_for(block_count, 256), 256>>>(codec, view, block_count,
                                                             static_cast<int>(codec.block_bytes()));
    check(cudaGetLastError(), "kernel launch");
    check(cudaEventRecord(stop), "cudaEventRecord");
    check(cudaEventSynchronize(stop), "decoding kernels");
    float ms = 0;
    check(cudaEventElapsedTime(&ms, start, stop), "cudaEventElapsedTime");
    kernel_ms += ms;

    std::vector<u8> host_output(block_count * codec.block_bytes());
    check(cudaMemcpy(host_output.data(), output.get<u8>(), host_output.size(), cudaMemcpyDeviceToHost), "cudaMemcpy");
    for (std::size_t i = 0; i < batch.size(); i++) {
        const FileHeader& h = batch[i].header;
        Texture& t = out[batch[i].index];
        t.format = h.format;
        t.srgb = h.srgb;
        t.width = h.width;
        t.height = h.height;
        const u8* first = host_output.data() + host_textures[i].first_block * codec.block_bytes();
        t.blocks.assign(first, first + static_cast<std::size_t>(h.blocks_wide()) * h.blocks_high() * codec.block_bytes());
    }
}

GpuDecoder::GpuDecoder(const Model& model) : impl_(std::make_unique<Impl>(model)) {
    require(available(), "no CUDA device");
    Impl& d = *impl_;
    const Model::Data& m = model_data(model);
    d.static_table.upload(m.static_table);
    d.rank.upload(m.rank);
    std::vector<i16> luts(mixer::kStretchTable, mixer::kStretchTable + 4096);
    luts.insert(luts.end(), mixer::kSquashTable, mixer::kSquashTable + 4096);
    d.luts.upload(luts);
    check(cudaMemcpyToSymbol(bc7::g_tables, &bc7::host_tables(), sizeof(bc7::Tables)), "cudaMemcpyToSymbol");
    check(cudaEventCreate(&d.start), "cudaEventCreate");
    check(cudaEventCreate(&d.stop), "cudaEventCreate");
    std::size_t free_bytes = 0, total_bytes = 0;
    check(cudaMemGetInfo(&free_bytes, &total_bytes), "cudaMemGetInfo");
    d.budget = free_bytes / 2;
}

GpuDecoder::~GpuDecoder() = default;

std::vector<Texture> GpuDecoder::decode(const std::vector<std::vector<std::uint8_t>>& files) {
    Impl& d = *impl_;
    const Model::Data& m = model_data(d.model);
    std::vector<Texture> out(files.size());
    d.kernel_ms = 0;
    with_codec(m.format, [&](const auto& codec) {
        std::vector<Pending> batch;
        std::size_t batch_bytes = 0;
        for (std::size_t i = 0; i < files.size(); i++) {
            ByteReader in(files[i].data(), files[i].size());
            const FileHeader h = read_header(in);
            if (h.zstd) {
                out[i] = detail::decode_file(files[i], nullptr, 0);
                continue;
            }
            require(h.model_id == m.id && h.format == m.format, "the file was coded with a different model");
            Pending p{i, h, parse_payload(in, static_cast<std::size_t>(h.pass1_streams()) + h.pass2_streams())};
            const std::size_t bytes = d.bytes_of(codec, h, p.payload);
            if (!batch.empty() && batch_bytes + bytes > d.budget) {
                d.run(codec, batch, out);
                batch.clear();
                batch_bytes = 0;
            }
            batch.push_back(std::move(p));
            batch_bytes += bytes;
        }
        if (!batch.empty()) d.run(codec, batch, out);
    });
    return out;
}

float GpuDecoder::last_kernel_milliseconds() const { return impl_->kernel_ms; }

bool GpuDecoder::available() {
    int n = 0;
    return cudaGetDeviceCount(&n) == cudaSuccess && n > 0;
}

}  // namespace bcmix
