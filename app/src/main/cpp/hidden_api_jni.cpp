// SPDX-License-Identifier: GPL-3.0-or-later
// Hidden-API exemption for the camera package spoof (PackageSpoof.kt). Calls through JNI
// are not subject to the caller-based hidden-API check that blocks Java reflection, so
// VMRuntime.setHiddenApiExemptions(["L"]) opens every hidden member to this process.
// Idea from SCAMERA (GPL-3.0) native-engine.cpp.
#include <jni.h>
#include <android/log.h>

extern "C" JNIEXPORT jboolean JNICALL
Java_com_matthew_rawlens_PackageSpoof_nativeExemptHiddenApi(JNIEnv* env, jclass) {
    jclass runtimeClass = env->FindClass("dalvik/system/VMRuntime");
    if (runtimeClass == nullptr) { env->ExceptionClear(); return JNI_FALSE; }
    jmethodID getRuntime = env->GetStaticMethodID(runtimeClass, "getRuntime", "()Ldalvik/system/VMRuntime;");
    jmethodID setExemptions = getRuntime == nullptr ? nullptr :
        env->GetMethodID(runtimeClass, "setHiddenApiExemptions", "([Ljava/lang/String;)V");
    if (setExemptions == nullptr) { env->ExceptionClear(); return JNI_FALSE; }
    jobject runtime = env->CallStaticObjectMethod(runtimeClass, getRuntime);
    if (runtime == nullptr || env->ExceptionCheck()) { env->ExceptionClear(); return JNI_FALSE; }
    jclass stringClass = env->FindClass("java/lang/String");
    jobjectArray prefixes = env->NewObjectArray(1, stringClass, env->NewStringUTF("L"));
    env->CallVoidMethod(runtime, setExemptions, prefixes);
    if (env->ExceptionCheck()) {
        env->ExceptionClear();
        __android_log_print(ANDROID_LOG_WARN, "RawLensPkgSpoof", "setHiddenApiExemptions threw");
        return JNI_FALSE;
    }
    return JNI_TRUE;
}
