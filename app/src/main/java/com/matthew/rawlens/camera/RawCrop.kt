// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

data class RawCrop(val left: Int, val top: Int, val width: Int, val height: Int) {
    init {
        require(left >= 0 && top >= 0) { "RAW crop origin must be non-negative" }
        require(width > 0 && height > 0) { "RAW crop must have positive dimensions" }
    }
}
