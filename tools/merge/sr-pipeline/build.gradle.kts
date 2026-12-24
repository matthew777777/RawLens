// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: Apache-2.0
plugins {
    id("org.jetbrains.kotlin.jvm")
    application
}

application {
    mainClass.set("com.rawlens.srpipeline.cli.MainKt")
}

java {
    sourceCompatibility = JavaVersion.VERSION_21
    targetCompatibility = JavaVersion.VERSION_21
}

tasks.withType<org.jetbrains.kotlin.gradle.tasks.KotlinCompile>().configureEach {
    compilerOptions.jvmTarget.set(org.jetbrains.kotlin.gradle.dsl.JvmTarget.JVM_21)
    // Kotlin 2.4.21 repeatedly corrupts this module's incremental lookup store
    // (source-to-classes already registered / missing classpath snapshots).
    // Gradle still skips unchanged tasks and caches their outputs; only the
    // broken compiler-level incremental cache is disabled for this module.
    incremental = false
}

dependencies {
    implementation("com.github.wendykierp:JTransforms:3.1")
    testImplementation("junit:junit:4.13.2")
}

// Native proof properties (SrpBridgeTest): pass
// -PsrpLib=<libsrpipeline.dylib> -PsrpSpv=<merge_accumulate.spv> to execute
// the real JNI entries on the desktop Vulkan loader. Unset (CI default):
// the GPU tests skip and the suite stays green without Vulkan.
tasks.withType<Test> {
    maxHeapSize = (findProperty("srpHeap") as String?) ?: "512m"
    systemProperty("srpipeline.lib", (findProperty("srpLib") as String?) ?: "")
    systemProperty("srpipeline.spv", (findProperty("srpSpv") as String?) ?: "")
    systemProperty("srpipeline.spv_gat", (findProperty("srpSpvGat") as String?) ?: "")
    systemProperty("srpipeline.spv_align", (findProperty("srpSpvAlign") as String?) ?: "")
    systemProperty("srpipeline.spv_corr", (findProperty("srpSpvCorr") as String?) ?: "")
    systemProperty("srpipeline.spv_fft", (findProperty("srpSpvFft") as String?) ?: "")
    systemProperty("srpipeline.spv_ica", (findProperty("srpSpvIca") as String?) ?: "")
    systemProperty("srpipeline.spv_demosaic", (findProperty("srpSpvDemosaic") as String?) ?: "")
    systemProperty("srpipeline.spv_grad", (findProperty("srpSpvGrad") as String?) ?: "")
    systemProperty("srpipeline.spv_kernels", (findProperty("srpSpvKernels") as String?) ?: "")
    systemProperty("srpipeline.spv_divide", (findProperty("srpSpvDivide") as String?) ?: "")
    systemProperty("srpipeline.spv_robust", (findProperty("srpSpvRobust") as String?) ?: "")
    systemProperty("srpipeline.spv_merge_splat", (findProperty("srpSpvMergeSplat") as String?) ?: "")
    systemProperty("srpipeline.diag", (findProperty("srpDiag") as String?) ?: "")
    // -PsrpBda=1: device-address shaders + native buffer device address (the Adreno >128 MiB path).
    (findProperty("srpBda") as String?)?.let { systemProperty("srpipeline.bda", it); environment("SRP_BDA", it) }
    // -PsrpImg=1: output arrays as flat images (MobileMerge imgOut, the no-BDA Adreno path); compare with -PsrpBda=1.
    (findProperty("srpImg") as String?)?.let { systemProperty("srpipeline.img", it); environment("SRP_IMG", it) }
    // -PsrpChunkGroups=N: MobileMerge.runGrid dispatch size (small values exercise the multi-chunk path).
    (findProperty("srpChunkGroups") as String?)?.let { systemProperty("srpipeline.chunkGroups", it) }
    systemProperty("srpipeline.fixtures", (findProperty("srpFixtures") as String?) ?: "parity/fixtures")
    systemProperty("srpipeline.gpuref", (findProperty("srpGpuRef") as String?) ?: "parity/gpu_reference")
    systemProperty("srpipeline.burst", (findProperty("srpBurstDir") as String?) ?: "${System.getProperty("user.home")}/Downloads/Photos/Photos/IMG_20260927_134544_522")
    systemProperty("srpipeline.lut", (findProperty("srpLut") as String?) ?: "${System.getProperty("user.home")}/Handheld-Multi-Frame-Super-Resolution/data/IMG_20260927_134544_522_noise.npz")
}
