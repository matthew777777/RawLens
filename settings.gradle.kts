// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
pluginManagement {
    repositories { google(); mavenCentral(); gradlePluginPortal() }
}
dependencyResolutionManagement {
    repositoriesMode.set(RepositoriesMode.FAIL_ON_PROJECT_REPOS)
    repositories { google(); mavenCentral() }
}
rootProject.name = "RawLens"
include(":app")
include(":tools:sr-pipeline")
project(":tools:sr-pipeline").projectDir = file("tools/merge/sr-pipeline")
include(":tools:camera-probe")
project(":tools:camera-probe").projectDir = file("tools/device/camera-probe")
// Future SR hook: re-add :tools:mosaic-desktop, :tools:sr-vulkan,
// :tools:linear-sr-desktop here when SR returns.
