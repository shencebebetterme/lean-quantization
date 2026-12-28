#pragma once

#include <oneapi/dnnl/dnnl.hpp>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace lf_dnnl {

// One real CPU matmul, with no repair. B is copied once and shared read-only.
// The caller owns the range analysis and the protection against AVX2 saturation.
class Kernel {
    using md = dnnl::memory::desc;
    using dt = dnnl::memory::data_type;
    using tag = dnnl::memory::format_tag;

    dnnl::engine cpu_{dnnl::engine::kind::cpu, 0};
    dnnl_dim_t k_, n_;
    std::vector<std::int8_t> weights_;

    static dnnl_dim_t dimension(std::size_t x) {
        if (!x || x > static_cast<std::size_t>(std::numeric_limits<dnnl_dim_t>::max()))
            throw std::invalid_argument("invalid matmul dimension");
        return static_cast<dnnl_dim_t>(x);
    }

    dnnl::matmul::primitive_desc descriptor(std::size_t rows) const {
        const auto m = dimension(rows);
        dnnl::primitive_attr attr;
        attr.set_zero_points_mask(DNNL_ARG_SRC, 0);
        attr.set_scratchpad_mode(dnnl::scratchpad_mode::user);
        return dnnl::matmul::primitive_desc(cpu_, md({m, k_}, dt::u8, tag::ab),
                md({k_, n_}, dt::s8, tag::ab), md({m, n_}, dt::s32, tag::ab), attr);
    }

public:
    Kernel(std::size_t k, std::size_t n, const std::int8_t *weights)
        : k_(dimension(k)), n_(dimension(n)) {
        if (!weights || k > weights_.max_size() / n)
            throw std::invalid_argument("invalid weight matrix");
        weights_.assign(weights, weights + k * n);
    }

    std::string implementation(std::size_t rows) const {
        return descriptor(rows).impl_info_str();
    }

    void run(std::size_t rows, const std::uint8_t *a, std::uint8_t zp, std::int32_t *out) {
        if (!a || !out) throw std::invalid_argument("missing matmul buffer");
        // Primitive cache entries may be shared. Stream and scratchpad belong
        // to this invocation, including for concurrent calls on this object.
        const auto pd = descriptor(rows);
        dnnl::matmul mm(pd);
        dnnl::stream queue(cpu_);
        std::int32_t z = zp;
        using dnnl::memory;
        // oneDNN takes a void* even for a read-only source.
        memory src(pd.src_desc(), cpu_, const_cast<std::uint8_t *>(a));
        memory b(pd.weights_desc(), cpu_, weights_.data());
        memory dst(pd.dst_desc(), cpu_, out);
        memory zero(md({1}, dt::s32, tag::a), cpu_, &z);
        memory scratch(pd.scratchpad_desc(), cpu_);
        mm.execute(queue, {{DNNL_ARG_SRC, src}, {DNNL_ARG_WEIGHTS, b},
                {DNNL_ARG_DST, dst}, {DNNL_ARG_ATTR_ZERO_POINTS | DNNL_ARG_SRC, zero},
                {DNNL_ARG_SCRATCHPAD, scratch}});
        queue.wait();
    }
};

} // namespace lf_dnnl
