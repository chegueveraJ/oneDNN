/*******************************************************************************
* Copyright 2024 Intel Corporation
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

#ifndef GPU_MICROKERNELS_GEMMSTONE_INTEROP_HPP
#define GPU_MICROKERNELS_GEMMSTONE_INTEROP_HPP

#include <cstdint>
#include <string>
#include <vector>

#include "gemmstone/microkernel/shim.hpp"
#include "gemmstone/microkernel_provider.hpp"

namespace dnnl {
namespace impl {
namespace gpu {
namespace intel {
namespace micro {

using HWInformation = gemmstone::microkernel::HWInformation;
using StructuredType = gemmstone::microkernel::StructuredType;
using TensorConfig = gemmstone::microkernel::TensorConfig;
using RegisterRange = gemmstone::microkernel::RegisterRange;
using Protocol = gemmstone::microkernel::Protocol;
using GEMMOptions = gemmstone::microkernel::GEMMOptions;
using Package = gemmstone::microkernel::Package;

Protocol makeProtocol(const GEMMOptions &options);

using gemmstone::microkernel::alignmentForLD;
using gemmstone::microkernel::selectGEMM;

using HostLanguage = gemmstone::microkernel::HostLanguage;
using ShimOptions = gemmstone::microkernel::ShimOptions;
using gemmstone::microkernel::generateShim;

} /* namespace micro */
} // namespace intel
} // namespace gpu
} // namespace impl
} // namespace dnnl

#endif
