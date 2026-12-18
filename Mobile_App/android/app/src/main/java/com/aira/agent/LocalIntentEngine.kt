package com.aira.agent

import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.os.BatteryManager
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

data class LocalIntentResult(
    val handled: Boolean,
    val spokenResponse: String = "",
    val continueConversation: Boolean = false,
    val launchedPackage: String = "",
)

/**
 * On-device Hybrid AI fast-path for instant, zero-latency responses to common queries
 * and single-step commands (works offline even when the app UI is closed).
 */
object LocalIntentEngine {

    fun tryHandle(
        context: Context,
        rawCommand: String,
        allowLocalAppLaunch: Boolean = false,
    ): LocalIntentResult {
        val cleaned = rawCommand
            .trim()
            .lowercase(Locale.getDefault())
            .replace(Regex("^(hey|hi|ok)\\s+aira[,:\\s]*"), "")
            .trim()

        if (cleaned.isEmpty()) {
            return LocalIntentResult(true, "Yes, I am listening. How can I help?", continueConversation = true)
        }

        // Instant zero-latency greeting responses
        if (cleaned in setOf("hi", "hello", "hey", "hey there", "hii", "good morning", "good afternoon", "good evening", "how are you")) {
            val greeting = when (cleaned) {
                "how are you" -> "I'm doing great and running 100% on your device! How can I help?"
                else -> "Hey! I'm AIRA, your on-device assistant. What would you like me to do?"
            }
            return LocalIntentResult(true, greeting, continueConversation = true)
        }

        // Time query
        if (cleaned.contains("what's the time") ||
            cleaned.contains("what is the time") ||
            cleaned.contains("what time") ||
            cleaned.contains("tell me the time") ||
            cleaned.contains("current time") ||
            cleaned.contains("time right now") ||
            cleaned.contains("time now") ||
            cleaned == "time"
        ) {
            val timeStr = SimpleDateFormat("h:mm a", Locale.getDefault()).format(Date())
            return LocalIntentResult(true, "It is $timeStr.", continueConversation = true)
        }

        // Date query
        if (cleaned.contains("what's the date") ||
            cleaned.contains("what is the date") ||
            cleaned.contains("what date") ||
            cleaned.contains("today's date") ||
            cleaned.contains("todays date") ||
            cleaned.contains("current date") ||
            cleaned.contains("what day is it") ||
            cleaned.contains("what day is today")
        ) {
            val dateStr = SimpleDateFormat("EEEE, MMMM d, yyyy", Locale.getDefault()).format(Date())
            return LocalIntentResult(true, "Today is $dateStr.", continueConversation = true)
        }

        // Battery level
        if (cleaned.contains("battery")) {
            val bm = context.getSystemService(Context.BATTERY_SERVICE) as? BatteryManager
            val pct = bm?.getIntProperty(BatteryManager.BATTERY_PROPERTY_CAPACITY) ?: -1
            if (pct in 0..100) {
                return LocalIntentResult(true, "Your battery is at $pct percent.", continueConversation = true)
            }
        }

        // Direct navigation
        if (cleaned == "go home" || cleaned == "home screen") {
            AiraAccessibilityService.instance?.navigateHome()
            return LocalIntentResult(true, "Going to the home screen.")
        }
        if (cleaned == "go back" || cleaned == "back") {
            AiraAccessibilityService.instance?.navigateBack()
            return LocalIntentResult(true, "Going back.")
        }

        // Single-step "open <app>" fallback ONLY when cloud AI is offline/unauthenticated.
        // When signed in, AgentLoopRunner launches the app + observes its live UI Tree for Onscreen Awareness.
        val openMatch = Regex("^(?:open|launch|start)\\s+([a-z0-9 ._-]+)$").find(cleaned)
        if (allowLocalAppLaunch && openMatch != null && !cleaned.contains(" and ") && !cleaned.contains(" then ")) {
            val appQuery = openMatch.groupValues[1].trim()
            val pm = context.packageManager
            val launcherIntent = Intent(Intent.ACTION_MAIN, null).apply {
                addCategory(Intent.CATEGORY_LAUNCHER)
            }
            val resolveInfos = pm.queryIntentActivities(launcherIntent, 0)
            val target = resolveInfos.firstOrNull { ri ->
                val label = ri.loadLabel(pm).toString().lowercase(Locale.getDefault())
                label == appQuery || label.contains(appQuery)
            }
            if (target != null) {
                val pkgName = target.activityInfo.packageName
                val appLabel = target.loadLabel(pm).toString()
                val allowed = AiraConfigStore.getPermittedPackages(context)
                if (!allowed.contains(pkgName)) {
                    return LocalIntentResult(
                        true,
                        "$appLabel is not permitted. Please allow it in AIRA's Permissions screen.",
                    )
                }
                val launchIntent = pm.getLaunchIntentForPackage(pkgName)
                if (launchIntent != null) {
                    launchIntent.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
                    context.startActivity(launchIntent)
                    return LocalIntentResult(
                        handled = true,
                        spokenResponse = "Opened $appLabel.",
                        continueConversation = true,
                        launchedPackage = pkgName,
                    )
                }
            }
        }

        return LocalIntentResult(false)
    }
}
