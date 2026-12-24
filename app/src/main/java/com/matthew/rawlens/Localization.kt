// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.app.Activity
import android.app.Application
import android.content.Context
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.Rect
import android.os.Bundle
import android.os.LocaleList
import android.text.Layout
import android.text.SpannableString
import android.text.Spanned
import android.text.StaticLayout
import android.text.TextPaint
import android.text.method.TransformationMethod
import android.view.View
import android.view.ViewGroup
import android.view.ViewTreeObserver
import android.view.accessibility.AccessibilityNodeInfo
import android.view.inspector.WindowInspector
import android.widget.EditText
import android.widget.TextView
import java.util.Locale
import java.util.WeakHashMap

/** Draws [english] translated, squeezed into [room] pixels when the word is longer than that. */
internal fun Canvas.drawTranslated(english: String, x: Float, y: Float, paint: Paint, room: Float) {
    val shown = Localization.text(english)
    val scale = paint.textScaleX
    val natural = paint.measureText(shown)
    if (shown != english && natural > room && room > 0f) paint.textScaleX = scale * (room / natural).coerceAtLeast(0.5f)
    drawText(shown, x, y, paint)
    paint.textScaleX = scale
}

/**
 * Shows the app in the phone's language when `assets/i18n/<language>.json` exists, in English
 * otherwise. Adding a language is adding that file; see tools/i18n/README.md.
 *
 * Views keep their English text and only *show* the translation, through a TransformationMethod
 * (the mechanism behind textAllCaps). Code that reads or matches a label - settings rows are
 * found by their English title - therefore works the same in every language. Text drawn on a
 * canvas, toasts and notifications call [text] themselves.
 */
internal object Localization {
    private const val DIR = "i18n"
    private const val TAG = "Localization"

    @Volatile private var catalog: TranslationCatalog? = null
    private var loaded: String? = null
    private var installed = false
    private val roots = WeakHashMap<View, Boolean>()
    private val toFit = WeakHashMap<TextView, Boolean>()

    private val active get() = catalog != null

    /** [english] in the phone's language; [english] itself when there is no translation. */
    fun text(english: String): String = catalog?.translate(english) ?: english

    /** [text] that keeps colour and size spans. */
    fun styled(english: CharSequence): CharSequence {
        val catalog = catalog ?: return english
        val source = english.toString()
        val pieces = catalog.pieces(source)
        val shown = pieces.joinToString("") { it.text }
        if (shown == source) return english
        if (english !is Spanned) return shown
        val out = SpannableString(shown)
        fun map(offset: Int, end: Boolean): Int {
            var at = 0
            for (piece in pieces) {
                if (offset == piece.start && !end) return at
                if (offset <= piece.end) return when {
                    offset == piece.end -> at + piece.text.length
                    piece.text.length == piece.end - piece.start -> at + offset - piece.start
                    // Inside a translated part: the span takes all of it.
                    end -> at + piece.text.length
                    else -> at
                }
                at += piece.text.length
            }
            return shown.length
        }
        for (span in english.getSpans(0, english.length, Any::class.java)) {
            if (span is android.text.NoCopySpan) continue
            val from = map(english.getSpanStart(span), false)
            val to = map(english.getSpanEnd(span), true)
            if (to > from) out.setSpan(span, from, to, english.getSpanFlags(span) and Spanned.SPAN_POINT_MARK_MASK)
        }
        return out
    }

    /** Call from Application.onCreate. */
    fun install(app: Application) {
        reload(app)
        if (installed) return
        installed = true
        app.registerActivityLifecycleCallbacks(object : Application.ActivityLifecycleCallbacks {
            override fun onActivityStarted(activity: Activity) = attach(activity.window.decorView, chrome = true)
            override fun onActivityCreated(activity: Activity, state: Bundle?) = Unit
            override fun onActivityResumed(activity: Activity) = Unit
            override fun onActivityPaused(activity: Activity) = Unit
            override fun onActivityStopped(activity: Activity) = Unit
            override fun onActivitySaveInstanceState(activity: Activity, state: Bundle) = Unit
            override fun onActivityDestroyed(activity: Activity) = Unit
        })
    }

    /** Picks the language again; Android recreates the activities after a language change. */
    fun reload(context: Context) {
        try {
            val assets = context.applicationContext?.assets ?: context.assets
            val files = assets.list(DIR).orEmpty().filter { it.endsWith(".json") }.map { it.removeSuffix(".json") }.toSet()
            val list = LocaleList.getDefault()
            val tags = (0 until list.size()).map { list[it].toLanguageTag() }
            val pseudo = BuildConfig.DEBUG && property("debug.rawlens.i18n") == "pseudo"
            val name = if (pseudo) "pseudo" else TranslationCatalog.pick(tags, files - "en")
            if (name == loaded) return
            catalog = if (name == null) null else {
                val json = assets.open("$DIR/${if (pseudo) "en" else name}.json").bufferedReader().use { it.readText() }
                val entries = VendorKeyJson.parseObject(json).mapNotNull { (key, value) -> (value as? String)?.let { key to it } }.toMap()
                TranslationCatalog(if (pseudo) TranslationCatalog.pseudo(entries.keys) else entries,
                    if (pseudo) Locale.ROOT else Locale.forLanguageTag(name))
            }
            loaded = name
        } catch (failure: Exception) {
            // A damaged translation file must never keep the camera from opening.
            Log.w(TAG, "Translation not loaded, using English", failure)
            catalog = null
            loaded = null
        }
    }

    private fun property(name: String): String? = runCatching {
        Class.forName("android.os.SystemProperties").getMethod("get", String::class.java).invoke(null, name) as? String
    }.getOrNull()

    /**
     * Translates everything under the window root [root], now and whenever its views change.
     * [chrome]: an activity, whose fixed-size controls also shrink long words ([fit]).
     */
    fun attach(root: View, chrome: Boolean = false) {
        if (!active || root in roots) return
        roots[root] = chrome
        translateTree(root)
        var changed = false
        val observer = root.viewTreeObserver
        // New views always cause a layout; changed texts are translated as they are set.
        observer.addOnGlobalLayoutListener { changed = true }
        observer.addOnPreDrawListener(ViewTreeObserver.OnPreDrawListener {
            var redo = false
            if (changed) {
                changed = false
                redo = translateTree(root)
            }
            // Text that just changed size needs a layout first: skip this frame, draw the next.
            !(fitPending(root) || redo)
        })
        // Popups, menus and plain dialogs have windows of their own and take the focus.
        observer.addOnWindowFocusChangeListener {
            attachOpenWindows()
            root.post { attachOpenWindows() }
        }
    }

    private fun attachOpenWindows() {
        runCatching { WindowInspector.getGlobalWindowViews().forEach { attach(it) } }
    }

    /** True when a view shows something else now. */
    private fun translateTree(view: View): Boolean {
        var changed = false
        if (view.accessibilityDelegate == null) view.accessibilityDelegate = spoken
        if (view is EditText) {
            // What the user types is theirs; only the hint is ours.
            view.hint?.toString()?.let { hint -> text(hint).let { if (it != hint) view.hint = it } }
        } else if (view is TextView && !view.isTextSelectable && view.transformationMethod !is Shown) {
            val before = view.text ?: ""
            view.transformationMethod = Shown(view.transformationMethod)
            changed = styled(before).toString() != before.toString()
        }
        if (view is ViewGroup) for (i in 0 until view.childCount) changed = translateTree(view.getChildAt(i)) or changed
        return changed
    }

    private class Shown(private val inner: TransformationMethod?) : TransformationMethod {
        override fun getTransformation(source: CharSequence?, view: View?): CharSequence? {
            if (source == null) return null
            val shown = styled(source)
            if (view is TextView && (shown !== source || view in original)) toFit[view] = true
            return if (inner != null) inner.getTransformation(shown, view) else shown
        }

        override fun onFocusChanged(view: View?, source: CharSequence?, focused: Boolean, direction: Int, previous: Rect?) {
            inner?.onFocusChanged(view, source, focused, direction, previous)
        }
    }

    /** TalkBack reads the translation; the views' own descriptions stay English. */
    private val spoken = object : View.AccessibilityDelegate() {
        override fun onInitializeAccessibilityNodeInfo(host: View, info: AccessibilityNodeInfo) {
            super.onInitializeAccessibilityNodeInfo(host, info)
            info.contentDescription?.let { info.contentDescription = text(it.toString()) }
            if (host is TextView && host !is EditText) info.text?.let { info.text = styled(it) }
        }
    }

    /** Text size before [fit] and the size it set. */
    private val original = WeakHashMap<TextView, Pair<Float, Float>>()

    private fun fitPending(root: View): Boolean {
        if (toFit.isEmpty()) return false
        var changed = false
        for (view in toFit.keys.toList()) {
            if (view.rootView !== root || !view.isLaidOut) continue
            toFit.remove(view)
            if (roots[root] == true) changed = fit(view) or changed
        }
        return changed
    }

    /**
     * Buttons and chips over the viewfinder have a fixed size: a longer word gets smaller letters
     * there. Everything that can grow with its text (settings rows, dialogs) is left alone.
     */
    private fun fit(view: TextView): Boolean {
        val fixedWidth = view.layoutParams?.width != ViewGroup.LayoutParams.WRAP_CONTENT
        val fixedHeight = view.layoutParams?.height != ViewGroup.LayoutParams.WRAP_CONTENT
        if (!fixedHeight || !fixedWidth) return false
        val width = view.width - view.compoundPaddingLeft - view.compoundPaddingRight
        val height = view.height - view.compoundPaddingTop - view.compoundPaddingBottom
        if (width <= 0 || height <= 0) return false
        val now = view.textSize
        val full = original[view]?.takeIf { it.second == now }?.first ?: now
        val source = view.text ?: return false
        val shown = view.transformationMethod?.getTransformation(source, view) ?: source
        toFit.remove(view)
        val paint = TextPaint(view.paint)
        val lines = view.maxLines.takeIf { it > 0 } ?: Int.MAX_VALUE
        var size = full
        if (shown.toString() != source.toString()) while (size > full * MIN_FIT) {
            paint.textSize = size
            val layout = StaticLayout.Builder.obtain(shown, 0, shown.length, paint, width)
                .setIncludePad(view.includeFontPadding).setLineSpacing(view.lineSpacingExtra, view.lineSpacingMultiplier).build()
            val whole = shown.split(' ', '\n').all { Layout.getDesiredWidth(it, paint) <= width }
            if (whole && layout.lineCount <= lines && layout.height <= height) break
            size *= 0.95f
        }
        if (kotlin.math.abs(size - now) < 0.1f) return false
        view.setTextSize(android.util.TypedValue.COMPLEX_UNIT_PX, size)
        if (size == full) original.remove(view) else original[view] = full to view.textSize
        return true
    }

    /** Smallest letters [fit] uses, as a share of the designed size. */
    private const val MIN_FIT = 0.62f
}
