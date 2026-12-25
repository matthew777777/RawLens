package com.matthew.rawlens

import android.content.Context
import android.content.ContextWrapper
import android.hardware.camera2.CameraManager
import android.os.IBinder
import android.os.Parcel
import android.util.Log
import java.lang.reflect.Field

/**
 * Opens the camera under another client package name, so OEM HALs that gate modes on the
 * calling package (Xiaomi: 64 MP unbinned only for com.android.camera / com.xiaomi.scanner)
 * may unlock them without root or renaming the app.
 *
 * Ported from SCAMERA's capture/spoof (GPL-3.0), three layers applied before each open:
 *  1. OPPO/OnePlus OplusCameraManager.saveOpPackageName (hidden telephotos).
 *  2. CameraManager.mContext swapped for a wrapper reporting the package (open() sends
 *     mContext.getOpPackageName() as the client package).
 *  3. The process-wide CameraManagerGlobal's cached ICameraService Binder wrapped, rewriting
 *     our own package string to the target in every transaction Parcel — the fallback when the
 *     HAL reads the package below the op-package layer.
 * Hidden members are reached after a JNI hidden-API exemption (hidden_api_jni.cpp). The service
 * may still reject a name the app's uid does not own (AppOps); then the open fails and the
 * caller's normal error path runs. Any step failing is logged (tag RawLensPkgSpoof) and skipped.
 * Turn it Off to go back.
 */
object PackageSpoof {
    private const val TAG = "RawLensPkgSpoof"
    private const val PREFS = "package_spoof"
    private const val KEY = "package"

    /** Presets; "" = off. */
    val presets = listOf("" to "Off", "com.android.camera" to "com.android.camera (Xiaomi camera)",
        "com.xiaomi.scanner" to "com.xiaomi.scanner (Xiaomi scanner)",
        "com.meitu.meiyancamera" to "com.meitu.meiyancamera (OPPO telephotos)",
        "com.fintech.life" to "com.fintech.life (OPPO Find X7 Ultra lenses)",
        "com.ss.android.ugc.aweme" to "com.ss.android.ugc.aweme (OnePlus/realme ultra-wide)")

    fun packageName(context: Context): String =
        context.getSharedPreferences(PREFS, Context.MODE_PRIVATE).getString(KEY, "") ?: ""

    fun setPackageName(context: Context, name: String) =
        context.getSharedPreferences(PREFS, Context.MODE_PRIVATE).edit().putString(KEY, name.trim()).apply()

    fun label(context: Context): String = packageName(context).ifEmpty { "Off" }

    /**
     * JNI hidden-API exemption (hidden_api_jni.cpp): a call from a native thread has no Java caller
     * for the hidden-API check to refuse, so VMRuntime.setHiddenApiExemptions(["L"]) opens every hidden member to
     * reflection. Needed so the CameraManager(Context) constructor and the OPPO vendor manager
     * are reachable on Android 9+. Best-effort; failure just leaves those hidden.
     */
    private val exempted: Boolean by lazy {
        try {
            System.loadLibrary("rawLensHiddenApi")
            nativeExemptHiddenApi()
        } catch (failure: Throwable) {
            Log.w(TAG, "Hidden-API exemption unavailable", failure)
            false
        }
    }

    /** Hidden Android members readable by reflection from here on? */
    fun unlock(): Boolean = exempted

    @JvmStatic private external fun nativeExemptHiddenApi(): Boolean

    /**
     * OPPO/OnePlus list hidden cameras (e.g. the Find X7 Ultra telephotos) only to their own
     * package: OplusCameraManager.saveOpPackageName + setPackageName. No-op off those devices.
     */
    private fun applyOplus(name: String) {
        try {
            val cls = Class.forName("android.hardware.camera2.OplusCameraManager")
            val manager = cls.getDeclaredMethod("getInstance").apply { isAccessible = true }
                .invoke(null) ?: return
            cls.getDeclaredMethod("saveOpPackageName", String::class.java)
                .apply { isAccessible = true }.invoke(manager, name)
            runCatching {
                cls.getDeclaredMethod("setPackageName").apply { isAccessible = true }.invoke(manager)
            }
            oplusName = name
            Log.i(TAG, "OplusCameraManager package: $name")
        } catch (_: ClassNotFoundException) {
            // Not an OPPO/OnePlus device.
        } catch (failure: Throwable) {
            Log.w(TAG, "OplusCameraManager spoof failed", failure)
        }
    }

    /**
     * Fallback when the context swap is not enough (the HAL still sees the real package): wrap the
     * process-wide CameraManagerGlobal's cached ICameraService Binder so every transaction has the
     * app's own package string rewritten to [name] at the Parcel level. Ported from SCAMERA's
     * BinderCameraPackageSpoof (GPL-3.0). Idempotent; best-effort.
     */
    private fun installBinderHook(ownName: String, name: String) {
        try {
            val globalCls = Class.forName("android.hardware.camera2.CameraManager\$CameraManagerGlobal")
            val global = globalCls.getDeclaredMethod("get").apply { isAccessible = true }.invoke(null)
            // Force the real generated ICameraService Stub.Proxy to be created and cached.
            runCatching {
                globalCls.getDeclaredMethod("getCameraService").apply { isAccessible = true }.invoke(global)
            }
            val serviceField = cameraServiceField(globalCls, global) ?: run {
                Log.w(TAG, "ICameraService not initialised yet"); return
            }
            serviceField.isAccessible = true
            val service = serviceField.get(global) ?: return
            val remoteField = remoteField(service) ?: run {
                Log.w(TAG, "ICameraService mRemote not found"); return
            }
            remoteField.isAccessible = true
            val remote = remoteField.get(service) as? IBinder ?: return
            if (remote is CameraBinder) {
                remote.target = name; hook = remote; return
            }
            hook = CameraBinder(remote, ownName, name).also { remoteField.set(service, it) }
            Log.i(TAG, "ICameraService Binder hook installed: $name")
        } catch (failure: Throwable) {
            Log.w(TAG, "ICameraService Binder hook failed", failure)
        }
    }

    private fun cameraServiceField(type: Class<*>, global: Any): Field? {
        var current: Class<*>? = type
        while (current != null) {
            for (field in current.declaredFields) {
                field.isAccessible = true
                val value = runCatching { field.get(global) }.getOrNull() ?: continue
                if (field.type.name.contains("ICameraService") ||
                    value.javaClass.name.contains("ICameraService") ||
                    value.javaClass.interfaces.any { it.name.contains("ICameraService") }) return field
            }
            current = current.superclass
        }
        return null
    }

    private fun remoteField(service: Any): Field? {
        var current: Class<*>? = service.javaClass
        while (current != null) {
            current.declaredFields.firstOrNull {
                it.name == "mRemote" && IBinder::class.java.isAssignableFrom(it.type)
            }?.let { return it }
            current = current.superclass
        }
        return null
    }

    /**
     * OPPO/OnePlus filter cameraIdList by the vendor package, which the framework resets to our own
     * package whenever a CameraManager is created. Call before enumerating lenses, or a camera the
     * spoof unlocks (OnePlus Nord 2 ultra-wide) stays missing until the next reopen re-lists.
     */
    fun primeForDiscovery(context: Context) {
        // A lens from a lens profile can need a name of its own.
        val name = packageName(context).ifEmpty { LensRecipe.stored.values.firstNotNullOfOrNull { it.callerPackage }.orEmpty() }
        if (name.isEmpty() || name == context.packageName) return
        exempted
        applyOplus(name)
    }

    @Volatile private var hook: CameraBinder? = null
    @Volatile private var oplusName: String? = null
    @Volatile private var managerName: String? = null

    /** Did any layer take [name]? When Android blocks them all, cameras still open, but under the app's own name. */
    fun active(name: String): Boolean = managerName == name || hook?.target == name || oplusName == name

    /** Back to the app's own name: both layers below outlive the manager they were set for. */
    fun restore(context: Context) {
        hook?.target = context.packageName
        managerName = null
        if (oplusName.let { it != null && it != context.packageName }) applyOplus(context.packageName)
    }

    /** The manager to open cameras with: spoofed when [name] is set and buildable, else [fallback]. */
    fun cameraManager(context: Context, fallback: CameraManager, name: String = packageName(context)): CameraManager {
        if (name.isEmpty() || name == context.packageName) { restore(context); return fallback }
        exempted
        applyOplus(name)
        installBinderHook(context.packageName, name)
        return try {
            val wrapped = object : ContextWrapper(context.applicationContext) {
                override fun getOpPackageName(): String = name
                override fun getPackageName(): String = name
            }
            val ctor = CameraManager::class.java.getDeclaredConstructor(Context::class.java)
            ctor.isAccessible = true
            (ctor.newInstance(wrapped) as CameraManager).also {
                managerName = name
                Log.i(TAG, "Opening cameras as $name")
            }
        } catch (failure: Throwable) {
            managerName = null
            Log.w(TAG, "Spoofed CameraManager unavailable; opening as ${context.packageName}", failure)
            fallback
        }
    }

    /**
     * Pure: where the size of the object around the string at [start] until [end] stands, or -1. Newer Android versions send the
     * name inside such an object (AttributionSourceState: size, then at most a few numbers, then the name). With a name of
     * another length and the old size the call was refused: "Parcel data not fully consumed" (Sharp SH-51D, Android 16).
     */
    internal fun sizeField(start: Int, end: Int, total: Int, word: (Int) -> Int): Int =
        (start - 4 downTo maxOf(0, start - 20) step 4).firstOrNull { at -> word(at).let { it % 4 == 0 && it >= end - at && it <= total - at } } ?: -1

    /**
     * Wraps the real ICameraService IBinder (equivalent to ChickenHook's FakeBinder) and rewrites
     * the app's own package string to [target] in each outgoing transaction Parcel. Everything else
     * — callbacks, death recipients, transaction codes — is delegated untouched.
     */
    private class CameraBinder(
        private val original: IBinder,
        private val own: String,
        @Volatile var target: String,
    ) : IBinder {
        override fun getInterfaceDescriptor(): String? = original.interfaceDescriptor
        override fun pingBinder(): Boolean = original.pingBinder()
        override fun isBinderAlive(): Boolean = original.isBinderAlive
        override fun queryLocalInterface(descriptor: String) = original.queryLocalInterface(descriptor)
        override fun dump(fd: java.io.FileDescriptor, args: Array<String>?) = original.dump(fd, args)
        override fun dumpAsync(fd: java.io.FileDescriptor, args: Array<String>?) = original.dumpAsync(fd, args)
        override fun linkToDeath(recipient: IBinder.DeathRecipient, flags: Int) = original.linkToDeath(recipient, flags)
        override fun unlinkToDeath(recipient: IBinder.DeathRecipient, flags: Int) = original.unlinkToDeath(recipient, flags)

        override fun transact(code: Int, data: Parcel, reply: Parcel?, flags: Int): Boolean {
            val from = own
            val to = target
            if (from == to || from.isEmpty()) return original.transact(code, data, reply, flags)
            var rewritten: Parcel? = null
            try {
                rewritten = rewriteStrings(data, from, to)
                if (rewritten != null) return original.transact(code, rewritten, reply, flags)
            } catch (error: Throwable) {
                // A failed rewrite degrades to the untouched transaction, never a frozen camera.
                Log.w(TAG, "Parcel rewrite skipped for transaction $code", error)
            } finally {
                rewritten?.recycle()
            }
            return original.transact(code, data, reply, flags)
        }

        /**
         * Finds exact writeString() values of [from] on 4-byte boundaries and splices a replacement
         * Parcel. appendFrom() (not marshall) preserves embedded strong Binder objects and fixes
         * their offsets when the new string differs in length.
         */
        private fun rewriteStrings(source: Parcel, from: String, to: String): Parcel? {
            if (from.isEmpty()) return null
            val origin = source.dataPosition()
            val size = source.dataSize()
            val matches = ArrayList<IntArray>()
            try {
                var position = 0
                while (position <= size - 4) {
                    source.setDataPosition(position)
                    if (source.readInt() != from.length) { position += 4; continue }
                    source.setDataPosition(position)
                    val candidate = runCatching { source.readString() }.getOrNull()
                    if (candidate == null) { position += 4; continue }
                    val end = source.dataPosition()
                    if (candidate == from && end > position && end <= size) {
                        matches.add(intArrayOf(position, end))
                        position = end
                    } else {
                        position += 4
                    }
                }
            } finally {
                source.setDataPosition(origin)
            }
            if (matches.isEmpty()) return null
            val headers = matches.map { (start, end) -> sizeField(start, end, size) { at -> source.setDataPosition(at); source.readInt() } }
            source.setDataPosition(origin)
            val grown = IntArray(matches.size)
            val result = Parcel.obtain()
            var cursor = 0
            try {
                for ((n, match) in matches.withIndex()) {
                    val (start, end) = match
                    if (start > cursor) result.appendFrom(source, cursor, start - cursor)
                    val from = result.dataPosition()
                    result.writeString(to)
                    grown[n] = result.dataPosition() - from - (end - start)
                    cursor = end
                }
                if (cursor < size) result.appendFrom(source, cursor, size - cursor)
                headers.forEachIndexed { n, header ->
                    if (header < 0 || grown[n] == 0) return@forEachIndexed
                    val at = header + matches.indices.sumOf { if (matches[it][1] <= header) grown[it] else 0 }
                    result.setDataPosition(at)
                    val old = result.readInt()
                    result.setDataPosition(at)
                    result.writeInt(old + grown[n])
                }
                result.setDataPosition(0)
                return result
            } catch (error: Throwable) {
                result.recycle()
                throw error
            }
        }
    }
}
