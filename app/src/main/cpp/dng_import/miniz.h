// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
// TinyDNG's decode-only miniz surface, backed by Android's system zlib.
#pragma once
#include <zlib.h>
typedef uLong mz_ulong;
#define mz_uncompress uncompress
#define MZ_OK Z_OK
