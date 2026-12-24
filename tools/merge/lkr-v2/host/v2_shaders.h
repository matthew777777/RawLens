// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: Apache-2.0
// The compiled shaders by name (list: shaders.cmake).
#pragma once
#include <cstddef>
#include <cstdint>

namespace lkrv2 {
struct ShaderCode { const char* name; int scale; bool half; const uint32_t* code; size_t bytes; };
// half: the variant on half-float sample planes where there is one, else the plain one. Unknown name = abort (a typo in the host code).
const ShaderCode& FindShader(const char* name, int scale, bool half);
}  // namespace lkrv2
