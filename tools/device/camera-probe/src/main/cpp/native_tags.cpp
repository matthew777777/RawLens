// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
//
// The NDK hands out every vendor tag in a metadata block by number, also those the vendor
// left out of the key lists that Java code sees. One line per tag: "0xID type count v v v".
#include <camera/NdkCameraManager.h>
#include <camera/NdkCameraMetadata.h>
#include <dlfcn.h>
#include <jni.h>

#include <cinttypes>
#include <cstdio>
#include <string>

namespace {
constexpr uint32_t kVendorStart = 0x80000000u;

void append(std::string& out, const ACameraMetadata_const_entry& e) {
    static const char* const kTypes[] = {"byte", "int", "float", "long", "double", "rational"};
    char b[64];
    snprintf(b, sizeof b, "0x%08x %s %u", e.tag, e.type < 6 ? kTypes[e.type] : "?", e.count);
    out += b;
    for (uint32_t i = 0; i < e.count; ++i) {
        switch (e.type) {
            case ACAMERA_TYPE_BYTE: snprintf(b, sizeof b, " %u", e.data.u8[i]); break;
            case ACAMERA_TYPE_INT32: snprintf(b, sizeof b, " %" PRId32, e.data.i32[i]); break;
            case ACAMERA_TYPE_FLOAT: snprintf(b, sizeof b, " %g", e.data.f[i]); break;
            case ACAMERA_TYPE_INT64: snprintf(b, sizeof b, " %" PRId64, e.data.i64[i]); break;
            case ACAMERA_TYPE_DOUBLE: snprintf(b, sizeof b, " %g", e.data.d[i]); break;
            case ACAMERA_TYPE_RATIONAL:
                snprintf(b, sizeof b, " %" PRId32 "/%" PRId32, e.data.r[i].numerator, e.data.r[i].denominator);
                break;
            default: return;
        }
        out += b;
    }
    out += '\n';
}

void onDisconnected(void*, ACameraDevice*) {}
void onError(void*, ACameraDevice*, int) {}
}  // namespace

extern "C" JNIEXPORT jstring JNICALL
Java_com_matthew_rawlens_NativeTags_vendorTags(JNIEnv* env, jobject, jobject metadata) {
    using FromJava = ACameraMetadata* (*)(JNIEnv*, jobject);
    // API 30; looked up at run time because the app also installs on Android 10.
    static const auto fromJava = reinterpret_cast<FromJava>(dlsym(RTLD_DEFAULT, "ACameraMetadata_fromCameraMetadata"));
    ACameraMetadata* m = fromJava ? fromJava(env, metadata) : nullptr;
    if (!m) return nullptr;
    std::string out;
    int32_t n = 0;
    const uint32_t* tags = nullptr;
    if (ACameraMetadata_getAllTags(m, &n, &tags) == ACAMERA_OK) {
        for (int32_t i = 0; i < n; ++i) {
            ACameraMetadata_const_entry e{};
            if (tags[i] >= kVendorStart && ACameraMetadata_getConstEntry(m, tags[i], &e) == ACAMERA_OK) append(out, e);
        }
    }
    ACameraMetadata_free(m);
    return env->NewStringUTF(out.c_str());
}

/** Vendor defaults of one request template; opens the camera itself. */
extern "C" JNIEXPORT jstring JNICALL
Java_com_matthew_rawlens_NativeTags_templateTags(JNIEnv* env, jobject, jstring id, jint which) {
    ACameraManager* manager = ACameraManager_create();
    ACameraDevice_StateCallbacks callbacks{nullptr, onDisconnected, onError};
    ACameraDevice* device = nullptr;
    const char* name = env->GetStringUTFChars(id, nullptr);
    std::string out;
    bool ok = ACameraManager_openCamera(manager, name, &callbacks, &device) == ACAMERA_OK && device;
    env->ReleaseStringUTFChars(id, name);
    if (ok) {
        ACaptureRequest* request = nullptr;
        ok = ACameraDevice_createCaptureRequest(device, static_cast<ACameraDevice_request_template>(which), &request) == ACAMERA_OK && request;
        if (ok) {
            int32_t n = 0;
            const uint32_t* tags = nullptr;
            if (ACaptureRequest_getAllTags(request, &n, &tags) == ACAMERA_OK) {
                for (int32_t i = 0; i < n; ++i) {
                    ACameraMetadata_const_entry e{};
                    if (tags[i] >= kVendorStart && ACaptureRequest_getConstEntry(request, tags[i], &e) == ACAMERA_OK) append(out, e);
                }
            }
            ACaptureRequest_free(request);
        }
        ACameraDevice_close(device);
    }
    ACameraManager_delete(manager);
    return ok ? env->NewStringUTF(out.c_str()) : nullptr;
}
