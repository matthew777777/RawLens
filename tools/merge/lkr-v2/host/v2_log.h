// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdio>
#ifdef __ANDROID__
#include <android/log.h>
// App: stderr goes nowhere, so v2's lines also go to logcat (tag LkrV2).
#define V2LOG(...) do { std::fprintf(stderr, __VA_ARGS__); __android_log_print(ANDROID_LOG_INFO, "LkrV2", __VA_ARGS__); } while (0)
#else
#define V2LOG(...) std::fprintf(stderr, __VA_ARGS__)
#endif
