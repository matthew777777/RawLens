// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.hardware.camera2.params.OutputConfiguration
import android.view.Surface

/**
 * Samsung's Android can mark a camera output as preview or picture (OutputConfiguration.semCreateOutputConfiguration, seen on a
 * Galaxy S21+ with Android 14). The camera is told the mark with the session. In a dump of Samsung's own camera taking 64 MP photos the
 * marks show up as stream use cases 0x10000, 0x20000 and 0x40000, so these are set too where the mark alone does not do it.
 */
object SamsungOutput {
    const val PREVIEW = 1
    const val PICTURE = 2
    const val THUMBNAIL = 4
    private const val NO_GROUP = -1

    private val create: java.lang.reflect.Method? by lazy {
        PackageSpoof.unlock()
        runCatching {
            OutputConfiguration::class.java.getDeclaredMethod("semCreateOutputConfiguration", Int::class.java, Surface::class.java, Int::class.java, Int::class.java)
                .apply { isAccessible = true }
        }.getOrNull()
    }

    val available: Boolean get() = create != null

    fun of(surface: Surface, mark: Int): OutputConfiguration {
        val make = checkNotNull(create) { "this phone cannot mark outputs" }
        return try {
            (make.invoke(null, NO_GROUP, surface, 0, mark) as OutputConfiguration).also {
                if (android.os.Build.VERSION.SDK_INT >= 33 && it.streamUseCase == 0L) it.streamUseCase = mark.toLong() shl 16
            }
        }
        catch (e: Exception) { throw IllegalStateException("marking the output failed: ${e.cause ?: e}") }
    }
}
