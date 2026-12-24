// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: Apache-2.0
#include "v2_shaders.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>

namespace lkrv2 {
namespace {
#include "v2_shader_table.inc"
}
const ShaderCode& FindShader(const char* name, int scale, bool half) {
  for (const bool want : {half, false})
    for (const ShaderCode& c : kTable)
      if (c.half == want && (c.scale == 0 || c.scale == scale) && !std::strcmp(c.name, name)) return c;
  std::fprintf(stderr, "lkr-v2: no shader %s at scale %d\n", name, scale);
  std::abort();
}
}  // namespace lkrv2
