// SPDX-License-Identifier: GPL-3.0-or-later
// Hidden-API exemption for the camera package spoof (PackageSpoof.kt):
// VMRuntime.setHiddenApiExemptions(["L"]) opens every hidden member to this process.
// JNI checks the Java class that called it, and Android 14 refuses ours (Galaxy S21+, 2026-12-24).
// A native thread of its own has no Java caller, so that is tried when the direct call is refused.
// Idea from SCAMERA (GPL-3.0) native-engine.cpp.
#include <jni.h>
#include <android/log.h>
#include <thread>

static bool exempt(JNIEnv* env) {
    jclass runtimeClass = env->FindClass("dalvik/system/VMRuntime");
    if (runtimeClass == nullptr) { env->ExceptionClear(); return false; }
    jmethodID getRuntime = env->GetStaticMethodID(runtimeClass, "getRuntime", "()Ldalvik/system/VMRuntime;");
    jmethodID setExemptions = getRuntime == nullptr ? nullptr :
        env->GetMethodID(runtimeClass, "setHiddenApiExemptions", "([Ljava/lang/String;)V");
    if (setExemptions == nullptr) { env->ExceptionClear(); return false; }
    jobject runtime = env->CallStaticObjectMethod(runtimeClass, getRuntime);
    if (runtime == nullptr || env->ExceptionCheck()) { env->ExceptionClear(); return false; }
    jclass stringClass = env->FindClass("java/lang/String");
    jobjectArray prefixes = env->NewObjectArray(1, stringClass, env->NewStringUTF("L"));
    env->CallVoidMethod(runtime, setExemptions, prefixes);
    if (env->ExceptionCheck()) {
        env->ExceptionClear();
        __android_log_print(ANDROID_LOG_WARN, "RawLensPkgSpoof", "setHiddenApiExemptions threw");
        return false;
    }
    return true;
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_matthew_rawlens_PackageSpoof_nativeExemptHiddenApi(JNIEnv* env, jclass) {
    if (exempt(env)) return JNI_TRUE;
    JavaVM* vm = nullptr;
    if (env->GetJavaVM(&vm) != JNI_OK) return JNI_FALSE;
    bool done = false;
    std::thread([&] {
        JNIEnv* own = nullptr;
        if (vm->AttachCurrentThread(&own, nullptr) != JNI_OK) return;
        done = exempt(own);
        vm->DetachCurrentThread();
    }).join();
    return done ? JNI_TRUE : JNI_FALSE;
}
