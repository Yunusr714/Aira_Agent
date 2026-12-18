package com.aira.agent

import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.net.Uri
import android.os.Build
import android.provider.AlarmClock
import android.provider.MediaStore

/**
 * Android System & App Intents Toolbox:
 * Executes safe, permitted intents across both user & system apps (Gmail mailto,
 * Camera photo/video, Maps geo/nav, YouTube search, WhatsApp, Dialer, Clock Alarm, Browser),
 * and cleanly falls back to launching the permitted app when a custom link fails.
 */
object AppIntentToolbox {

    private val ALLOWED_SCHEMES = setOf(
        "https",
        "http",
        "geo",
        "google.navigation",
        "tel",
        "mailto",
        "aira",
    )

    fun executeUri(context: Context, uriString: String, packageName: String?): Boolean {
        val raw = uriString.trim()
        val allowed = AiraConfigStore.getPermittedPackages(context)
        val requestedPkg = packageName?.trim().orEmpty()

        if (requestedPkg.isNotEmpty() && allowed.isNotEmpty() && requestedPkg !in allowed) {
            return false
        }

        if (raw.isEmpty()) {
            return if (requestedPkg.isNotEmpty()) launchPermittedApp(context, requestedPkg, allowed) else false
        }

        val uri = try {
            Uri.parse(raw)
        } catch (_: Exception) {
            return if (requestedPkg.isNotEmpty()) launchPermittedApp(context, requestedPkg, allowed) else false
        }

        val scheme = uri.scheme?.lowercase().orEmpty()
        if (scheme !in ALLOWED_SCHEMES) {
            // Never fail with "unsupported link" when user already permitted the target app!
            return if (requestedPkg.isNotEmpty()) launchPermittedApp(context, requestedPkg, allowed) else false
        }

        if (scheme == "aira" && uri.host == "alarm") {
            val hour = uri.getQueryParameter("hour")?.toIntOrNull()
            val minute = uri.getQueryParameter("min")?.toIntOrNull()
            val label = uri.getQueryParameter("msg").orEmpty().ifBlank { "AIRA Alarm" }
            val alarmIntent = Intent(AlarmClock.ACTION_SET_ALARM).apply {
                addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
                if (hour != null) putExtra(AlarmClock.EXTRA_HOUR, hour.coerceIn(0, 23))
                if (minute != null) putExtra(AlarmClock.EXTRA_MINUTES, minute.coerceIn(0, 59))
                putExtra(AlarmClock.EXTRA_MESSAGE, label)
            }
            return tryStartIntent(context, alarmIntent)
        }

        if (scheme == "aira" && uri.host == "camera") {
            val mode = uri.getQueryParameter("mode").orEmpty().lowercase()
            val action = if (mode == "video") {
                MediaStore.ACTION_VIDEO_CAPTURE
            } else {
                MediaStore.ACTION_IMAGE_CAPTURE
            }
            val camIntent = Intent(action).apply {
                addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
                if (requestedPkg.isNotEmpty()) setPackage(requestedPkg)
            }
            if (tryStartIntent(context, camIntent)) return true
            if (requestedPkg.isNotEmpty()) return launchPermittedApp(context, requestedPkg, allowed)
            return false
        }

        val action = when (scheme) {
            "tel" -> Intent.ACTION_DIAL
            "mailto" -> Intent.ACTION_SENDTO
            else -> Intent.ACTION_VIEW
        }

        val intent = Intent(action, uri).apply {
            addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
            if (requestedPkg.isNotEmpty()) {
                setPackage(requestedPkg)
            }
        }

        val resolved = resolveActivityCompat(context.packageManager, intent)
        if (resolved == null && requestedPkg.isNotEmpty()) {
            intent.setPackage(null)
            val fallback = resolveActivityCompat(context.packageManager, intent)
            if (fallback != null) {
                val targetPkg = fallback.activityInfo?.packageName.orEmpty()
                if (scheme in setOf("tel", "mailto") || allowed.isEmpty() || targetPkg in allowed) {
                    if (tryStartIntent(context, intent)) return true
                }
            }
            // Fall back to launching the permitted app directly so UI-Tree automation can drive it
            return launchPermittedApp(context, requestedPkg, allowed)
        } else if (resolved == null) {
            return false
        } else if (scheme !in setOf("tel", "mailto")) {
            val targetPkg = resolved.activityInfo?.packageName.orEmpty()
            if (allowed.isNotEmpty() && targetPkg !in allowed) {
                return false
            }
        }

        return if (tryStartIntent(context, intent)) {
            true
        } else if (requestedPkg.isNotEmpty()) {
            launchPermittedApp(context, requestedPkg, allowed)
        } else {
            false
        }
    }

    fun launchPermittedApp(
        context: Context,
        packageName: String,
        allowed: Set<String> = AiraConfigStore.getPermittedPackages(context),
    ): Boolean {
        if (allowed.isNotEmpty() && packageName !in allowed) return false
        val pm = context.packageManager
        val launch = pm.getLaunchIntentForPackage(packageName) ?: Intent(Intent.ACTION_MAIN).apply {
            addCategory(Intent.CATEGORY_LAUNCHER)
            setPackage(packageName)
        }
        launch.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        return tryStartIntent(context, launch)
    }

    private fun resolveActivityCompat(pm: PackageManager, intent: Intent) =
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            pm.resolveActivity(intent, PackageManager.ResolveInfoFlags.of(PackageManager.MATCH_DEFAULT_ONLY.toLong()))
        } else {
            @Suppress("DEPRECATION")
            pm.resolveActivity(intent, PackageManager.MATCH_DEFAULT_ONLY)
        }

    private fun tryStartIntent(context: Context, intent: Intent): Boolean =
        try {
            context.startActivity(intent)
            true
        } catch (_: Exception) {
            false
        }
}
