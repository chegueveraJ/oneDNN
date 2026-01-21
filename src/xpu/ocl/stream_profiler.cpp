/*******************************************************************************
* Copyright 2023 Intel Corporation
*
* Licensed under the Apache License, Version 2.0 (the "License");
* you may not use this file except in compliance with the License.
* You may obtain a copy of the License at
*
*     http://www.apache.org/licenses/LICENSE-2.0
*
* Unless required by applicable law or agreed to in writing, software
* distributed under the License is distributed on an "AS IS" BASIS,
* WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
* See the License for the specific language governing permissions and
* limitations under the License.
*******************************************************************************/

#include <CL/cl.h>

#include <map>
#include <unordered_set>

#include "common/c_types_map.hpp"
#include "common/utils.hpp"

#include "xpu/ocl/context.hpp"
#include "xpu/ocl/stream_profiler.hpp"

#include "gpu/gpu_stream.hpp"

namespace dnnl {
namespace impl {
namespace xpu {
namespace ocl {

status_t stream_profiler_t::get_info(profiling_data_kind_t data_kind,
        int *num_entries, uint64_t *data) const {
    if (!num_entries) return status::invalid_arguments;
    bool is_per_kernel = (data_kind == profiling_data_kind::time_per_kernel);

    struct snap_t {
        uint64_t stamp;
        cl_event ev;
        double freq;
    };
    std::vector<snap_t> snap;
    auto &mtx = const_cast<std::recursive_mutex &>(m_);

    {
        std::lock_guard<std::recursive_mutex> lock(mtx);

        if (!data) {
            if (is_per_kernel) {
                *num_entries = (int)events_.size();
                return status::success;
            }
            std::unordered_set<uint64_t> seen;
            for (auto &ev : events_)
                seen.insert(ev.stamp);
            *num_entries = (int)seen.size();
            return status::success;
        }

        snap.reserve(*num_entries);
        const auto *gpu_stream
                = utils::downcast<const gpu::stream_t *>(stream_);

        for (auto &e : events_) {
            auto &ocl_event
                    = *utils::downcast<xpu::ocl::event_t *>(e.event.get());
            assert(ocl_event.size() == 1);
            cl_event raw = ocl_event[0].get();
            clRetainEvent(raw);

            double freq = 0.0;
            if (data_kind == profiling_data_kind::cycles)
                freq = gpu_stream ? gpu_stream->get_freq(*e.event) : 0.0;

            snap.push_back({e.stamp, raw, freq});
        }
    }

    auto release_all = [&]() {
        for (auto &s : snap)
            clReleaseEvent(s.ev);
    };

    std::map<uint64_t, xpu::stream_profiler_t::entry_t> stamp2entry;
    int idx = 0;
    for (const auto &se : snap) {
        cl_ulong beg, end;
        OCL_CHECK(xpu::ocl::clGetEventProfilingInfo(
                se.ev, CL_PROFILING_COMMAND_START, sizeof(beg), &beg, nullptr));
        OCL_CHECK(xpu::ocl::clGetEventProfilingInfo(
                se.ev, CL_PROFILING_COMMAND_END, sizeof(end), &end, nullptr));
        if (is_per_kernel) {
            data[idx++] = static_cast<uint64_t>(end - beg);
            continue;
        }
        auto &entry = stamp2entry[se.stamp];
        entry.min_nsec = std::min(entry.min_nsec, beg);
        entry.max_nsec = std::max(entry.max_nsec, end);
        if (data_kind == profiling_data_kind::cycles) entry.freq += se.freq;
        entry.kernel_count++;
    }

    release_all();

    if (is_per_kernel) return status::success;
    return xpu::stream_profiler_t::get_info_impl(stamp2entry, data_kind, data);
}

} // namespace ocl
} // namespace xpu
} // namespace impl
} // namespace dnnl
