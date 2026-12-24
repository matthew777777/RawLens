// SPDX-License-Identifier: Apache-2.0
// Device runner for Firebase Test Lab (or any phone): an empty app plus one instrumentation test that runs the native
// node checks (host/build-android) from /data/local/tmp/mfsrv2 and leaves the outputs in /sdcard/mfsrv2-out.
pluginManagement { repositories { google(); mavenCentral(); gradlePluginPortal() } }
dependencyResolutionManagement { repositories { google(); mavenCentral() } }
rootProject.name = "mfsrv2-device"
include(":ftl")
