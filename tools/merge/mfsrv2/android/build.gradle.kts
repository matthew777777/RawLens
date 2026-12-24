// SPDX-License-Identifier: Apache-2.0
plugins {
    id("com.android.application") version "9.4.1" apply false
    id("org.jetbrains.kotlin.jvm") version "2.4.21" apply false   // only pins the Kotlin tooling AGP 9 loads; the test is Java
}
