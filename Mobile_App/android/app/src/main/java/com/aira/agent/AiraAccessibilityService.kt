package com.aira.agent

import android.accessibilityservice.AccessibilityService
import android.accessibilityservice.GestureDescription
import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.Path
import android.graphics.Rect
import android.os.Build
import android.os.Bundle
import android.view.accessibility.AccessibilityEvent
import android.view.accessibility.AccessibilityNodeInfo
import android.view.accessibility.AccessibilityWindowInfo

/**
 * Core Android Accessibility Service that reads live UI Trees across user AND system apps
 * (Gmail, Camera, Settings, Clock, Chrome, WhatsApp, etc.) and executes taps, rich-text
 * input (with clipboard-paste fallback), scrolling, and navigation strictly on permitted apps.
 */
class AiraAccessibilityService : AccessibilityService() {

    companion object {
        @Volatile
        var instance: AiraAccessibilityService? = null
            private set

        private val SYSTEM_SAFE_PACKAGES = setOf(
            "com.android.systemui",
            "com.google.android.apps.nexuslauncher",
            "com.android.launcher",
            "com.android.launcher3",
            "com.sec.android.app.launcher",
            "com.miui.home",
            "com.aira.agent",
            "com.google.android.permissioncontroller",
            "com.android.permissioncontroller",
            "com.samsung.android.permissioncontroller",
            "com.android.intentresolver",
            "android",
            "com.google.android.gms",
            "com.google.android.packageinstaller",
            "com.google.android.providers.media.module",
        )

        private val IME_PACKAGES = setOf(
            "com.google.android.inputmethod.latin",
            "com.samsung.android.honeyboard",
            "com.swiftkey.swiftkeyapp",
        )
    }

    @Volatile
    private var latestNodeMap: Map<Int, AccessibilityNodeInfo> = emptyMap()

    override fun onServiceConnected() {
        super.onServiceConnected()
        instance = this
    }

    override fun onAccessibilityEvent(event: AccessibilityEvent?) {
        // UI Trees are pulled on-demand by AgentLoopRunner for efficiency
    }

    override fun onInterrupt() {
        // Required override
    }

    override fun onDestroy() {
        if (instance === this) {
            instance = null
        }
        super.onDestroy()
    }

    fun isPackageAllowed(packageName: String): Boolean {
        if (packageName.isBlank() || packageName in SYSTEM_SAFE_PACKAGES) return true
        val allowed = AiraConfigStore.getPermittedPackages(this)
        if (allowed.isEmpty()) return false
        return packageName in allowed
    }

    fun captureUiTree(): CapturedUiTree {
        var root = rootInActiveWindow
        val rootPkg = root?.packageName?.toString().orEmpty()
        // If focused window is soft keyboard or system overlay, grab the active app window underneath
        if (root == null || rootPkg in IME_PACKAGES || rootPkg == "com.aira.agent") {
            val appWindowRoot = windows
                ?.asSequence()
                ?.filter { it.type == AccessibilityWindowInfo.TYPE_APPLICATION && it.root != null }
                ?.mapNotNull { it.root }
                ?.firstOrNull { wRoot ->
                    val p = wRoot.packageName?.toString().orEmpty()
                    p.isNotEmpty() && p != "com.aira.agent" && p !in IME_PACKAGES
                }
            if (appWindowRoot != null) {
                root = appWindowRoot
            }
        }
        val captured = UiTreeExtractor.capture(root)
        latestNodeMap = captured.nodeMap
        return captured
    }

    fun tapNode(targetId: Int): Boolean {
        val node = latestNodeMap[targetId] ?: return false
        val pkg = node.packageName?.toString().orEmpty()
        if (!isPackageAllowed(pkg)) return false

        // 1. Direct accessibility click if supported by the node
        if (node.isClickable && node.performAction(AccessibilityNodeInfo.ACTION_CLICK)) {
            return true
        }

        // 2. Real finger-tap gesture at visible screen center (works on Camera shutter, Gmail WebView, Compose, RN)
        val rect = Rect()
        node.getBoundsInScreen(rect)
        val dm = resources.displayMetrics
        if (!rect.isEmpty &&
            rect.centerX() in 1 until dm.widthPixels &&
            rect.centerY() in 1 until dm.heightPixels
        ) {
            val cx = rect.centerX().toFloat()
            val cy = rect.centerY().toFloat()
            val path = Path().apply { moveTo(cx, cy) }
            val stroke = GestureDescription.StrokeDescription(path, 0L, 65L)
            val dispatched = dispatchGesture(
                GestureDescription.Builder().addStroke(stroke).build(),
                null,
                null,
            )
            if (dispatched) return true
        }

        // 3. Fallback: walk up to clickable parent container
        var parent: AccessibilityNodeInfo? = node.parent
        while (parent != null && !parent.isClickable) {
            parent = parent.parent
        }
        return parent != null && parent.performAction(AccessibilityNodeInfo.ACTION_CLICK)
    }

    fun typeText(targetId: Int?, text: String, submit: Boolean = false): Boolean {
        var node: AccessibilityNodeInfo? = if (targetId != null) latestNodeMap[targetId] else null
        if (node == null) {
            node = rootInActiveWindow?.findFocus(AccessibilityNodeInfo.FOCUS_INPUT)
        }
        if (node == null) return false

        val pkg = node.packageName?.toString().orEmpty()
        if (!isPackageAllowed(pkg)) return false

        val editableNode = findEditableDescendant(node, depth = 0) ?: node
        if (!editableNode.isFocused) {
            if (targetId != null) tapNode(targetId)
            editableNode.performAction(AccessibilityNodeInfo.ACTION_CLICK)
            editableNode.performAction(AccessibilityNodeInfo.ACTION_FOCUS)
            try {
                Thread.sleep(90L)
            } catch (_: InterruptedException) {
            }
        }

        val args = Bundle().apply {
            putCharSequence(AccessibilityNodeInfo.ACTION_ARGUMENT_SET_TEXT_CHARSEQUENCE, text)
        }
        var typed = editableNode.performAction(AccessibilityNodeInfo.ACTION_SET_TEXT, args)

        // Fallback for rich-text / WebView compose boxes (e.g., Gmail Body / Chrome forms): Clipboard + Paste
        if (!typed) {
            try {
                val cm = getSystemService(Context.CLIPBOARD_SERVICE) as ClipboardManager
                val prev = cm.primaryClip
                cm.setPrimaryClip(ClipData.newPlainText("aira_input", text))
                editableNode.performAction(AccessibilityNodeInfo.ACTION_FOCUS)
                typed = editableNode.performAction(AccessibilityNodeInfo.ACTION_PASTE)
                if (prev != null && prev.itemCount > 0) {
                    // Leave short breathing room for paste to commit before restoring previous clip if needed
                }
            } catch (_: Exception) {
            }
        }

        if (typed && submit && Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
            editableNode.performAction(AccessibilityNodeInfo.AccessibilityAction.ACTION_IME_ENTER.id)
        }
        return typed
    }

    private fun findEditableDescendant(node: AccessibilityNodeInfo, depth: Int): AccessibilityNodeInfo? {
        if (node.isEditable) return node
        if (depth >= 4) return null
        for (i in 0 until node.childCount) {
            val child = node.getChild(i) ?: continue
            val match = findEditableDescendant(child, depth + 1)
            if (match != null) return match
        }
        return null
    }

    fun scrollScreen(direction: String): Boolean {
        val metrics = resources.displayMetrics
        val w = metrics.widthPixels.toFloat()
        val h = metrics.heightPixels.toFloat()
        val path = Path()
        when (direction.lowercase()) {
            "up" -> {
                path.moveTo(w * 0.5f, h * 0.30f)
                path.lineTo(w * 0.5f, h * 0.75f)
            }
            "left" -> {
                path.moveTo(w * 0.80f, h * 0.5f)
                path.lineTo(w * 0.20f, h * 0.5f)
            }
            "right" -> {
                path.moveTo(w * 0.20f, h * 0.5f)
                path.lineTo(w * 0.80f, h * 0.5f)
            }
            else -> {
                path.moveTo(w * 0.5f, h * 0.75f)
                path.lineTo(w * 0.5f, h * 0.30f)
            }
        }
        val stroke = GestureDescription.StrokeDescription(path, 0L, 280L)
        return dispatchGesture(GestureDescription.Builder().addStroke(stroke).build(), null, null)
    }

    fun navigateBack(): Boolean = performGlobalAction(GLOBAL_ACTION_BACK)

    fun navigateHome(): Boolean = performGlobalAction(GLOBAL_ACTION_HOME)

    fun launchApp(packageName: String): Boolean {
        if (!isPackageAllowed(packageName)) return false
        var intent = packageManager.getLaunchIntentForPackage(packageName)
        if (intent == null) {
            val query = Intent(Intent.ACTION_MAIN, null).apply {
                addCategory(Intent.CATEGORY_LAUNCHER)
                setPackage(packageName)
            }
            val infos = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
                packageManager.queryIntentActivities(query, PackageManager.ResolveInfoFlags.of(0L))
            } else {
                @Suppress("DEPRECATION")
                packageManager.queryIntentActivities(query, 0)
            }
            val cls = infos.firstOrNull()?.activityInfo?.name
            if (!cls.isNullOrBlank()) {
                intent = Intent(Intent.ACTION_MAIN).apply {
                    addCategory(Intent.CATEGORY_LAUNCHER)
                    setClassName(packageName, cls)
                }
            }
        }
        if (intent == null) return false
        intent.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        return try {
            startActivity(intent)
            true
        } catch (_: Exception) {
            false
        }
    }
}
