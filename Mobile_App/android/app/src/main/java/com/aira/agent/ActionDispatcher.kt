package com.aira.agent

import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraManager
import android.net.Uri
import android.provider.AlarmClock
import android.provider.CalendarContract
import kotlinx.coroutines.delay

/**
 * Centralized ActionDispatcher mapping validated [ActionId] values strictly to dedicated
 * native Kotlin handlers. The LLM never directly invokes Android APIs or arbitrary methods.
 */
object ActionDispatcher {

    private var flashlightOn = false

    fun handlerNameFor(action: ActionId): String = when (action) {
        ActionId.DRAFT_EMAIL -> "EmailActionHandler"
        ActionId.PREPARE_WHATSAPP_MESSAGE, ActionId.WHATSAPP_OPEN_CHAT -> "WhatsAppActionHandler"
        ActionId.SET_ALARM -> "AlarmActionHandler"
        ActionId.TOGGLE_FLASHLIGHT -> "FlashlightActionHandler"
        ActionId.CREATE_REMINDER -> "ReminderActionHandler"
        ActionId.OPEN_APP -> "AppActionHandler"
        ActionId.SEARCH_YOUTUBE, ActionId.PLAY_YOUTUBE -> "YouTubeActionHandler"
        ActionId.SEARCH_LOCATION -> "MapsActionHandler"
        ActionId.OPEN_CAMERA -> "CameraActionHandler"
        ActionId.DIAL_PHONE -> "DialActionHandler"
        ActionId.OPEN_URL -> "BrowserActionHandler"
        ActionId.CONVERSATIONAL_RESPONSE -> "ConversationResponseHandler"
        ActionId.CLARIFICATION_REQUIRED -> "ClarificationHandler"
        ActionId.UI_AUTOMATION -> "UiAutomationHandler"
        ActionId.UNSUPPORTED_ACTION -> "UnsupportedHandler"
    }

    suspend fun dispatch(
        context: Context,
        plan: CommandIntentPlan,
        allowedSet: Set<String>,
        isLocked: Boolean,
        emailDraft: GeneratedEmail?,
        resolvedMessage: String,
        onStatus: (phase: String, message: String) -> Unit,
        onStep: (message: String) -> Unit,
        onConfirm: suspend (appLabel: String, prompt: String, preview: String) -> Boolean,
    ): ActionExecutionResult {
        return when (plan.action) {
            ActionId.DRAFT_EMAIL -> handleDraftEmail(
                context, plan, allowedSet, isLocked, emailDraft, onStatus, onStep, onConfirm,
            )
            ActionId.PREPARE_WHATSAPP_MESSAGE -> handleWhatsAppMessage(
                context, plan, allowedSet, isLocked, resolvedMessage, onStatus, onStep, onConfirm,
            )
            ActionId.WHATSAPP_OPEN_CHAT -> handleWhatsAppOpenChat(
                context, plan, allowedSet, isLocked, onStatus, onStep,
            )
            ActionId.TOGGLE_FLASHLIGHT -> handleFlashlight(context, plan.state, onStatus)
            ActionId.SET_ALARM -> handleSetAlarm(context, plan, onStatus, onStep)
            ActionId.CREATE_REMINDER -> handleCreateReminder(context, plan, onStatus, onStep)
            ActionId.OPEN_APP -> handleOpenApp(context, plan.appName, allowedSet, isLocked, onStatus, onStep)
            ActionId.SEARCH_YOUTUBE -> handleYouTube(context, plan.query, false, allowedSet, isLocked, onStatus, onStep)
            ActionId.PLAY_YOUTUBE -> handleYouTube(context, plan.query, true, allowedSet, isLocked, onStatus, onStep)
            ActionId.SEARCH_LOCATION -> handleMaps(context, plan.query, allowedSet, isLocked, onStatus, onStep)
            ActionId.OPEN_CAMERA -> handleCamera(context, allowedSet, isLocked, onStatus, onStep)
            ActionId.DIAL_PHONE -> handleDial(context, plan.recipient, isLocked, onStatus, onStep, onConfirm)
            ActionId.OPEN_URL -> handleOpenUrl(context, plan.query, allowedSet, isLocked, onStatus, onStep)
            ActionId.CONVERSATIONAL_RESPONSE -> ActionExecutionResult(
                success = true,
                spokenResponse = plan.replyText.ifBlank { "I'm ready to help." },
                continueConversation = true,
                statusDetail = "conversation",
            )
            ActionId.CLARIFICATION_REQUIRED -> ActionExecutionResult(
                success = false,
                spokenResponse = plan.clarificationQuestion.ifBlank { "Could you clarify what you would like me to do?" },
                continueConversation = true,
                statusDetail = "clarification_required",
            )
            ActionId.UI_AUTOMATION -> ActionExecutionResult(
                success = false,
                spokenResponse = "",
                needsFallbackUiLoop = true,
                remainingUiSubtask = plan.query,
            )
            ActionId.UNSUPPORTED_ACTION -> ActionExecutionResult(
                success = false,
                spokenResponse = "I can't perform that action yet.",
                continueConversation = true,
                statusDetail = "unsupported",
            )
        }
    }

    private suspend fun handleDraftEmail(
        context: Context,
        plan: CommandIntentPlan,
        allowedSet: Set<String>,
        isLocked: Boolean,
        emailDraft: GeneratedEmail?,
        onStatus: (String, String) -> Unit,
        onStep: (String) -> Unit,
        onConfirm: suspend (String, String, String) -> Boolean,
    ): ActionExecutionResult {
        if (isLocked) {
            return ActionExecutionResult(false, "Please unlock your phone first to prepare an email.", false, "locked")
        }
        val recipient = normalizeSpokenEmail(plan.recipient)
        if (recipient.isBlank() || !Regex("[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\\.[A-Za-z]{2,}").matches(recipient)) {
            return ActionExecutionResult(
                false,
                "Who should I send this email to? Please provide the recipient's email address.",
                true,
                "missing_recipient",
            )
        }
        if (emailDraft == null) {
            return ActionExecutionResult(
                false,
                "I couldn't generate valid email content right now. Please try again with a bit more detail.",
                true,
                "email_generation_failed",
            )
        }

        val mailPkg = resolveEmailPackage(context, allowedSet)
        if (allowedSet.isNotEmpty() && mailPkg == null) {
            return ActionExecutionResult(
                false,
                "Gmail or Email is not permitted. Please enable it in Permissions.",
                false,
                "permission_denied",
            )
        }

        val targetPkg = mailPkg ?: "com.google.android.gm"
        val mailUri = buildString {
            append("mailto:").append(recipient)
            append("?subject=").append(Uri.encode(emailDraft.subject))
            append("&body=").append(Uri.encode(emailDraft.body))
        }

        if (plan.wantsSend) {
            onStatus("awaiting_confirmation", "Waiting for confirmation...")
            val approved = onConfirm(
                "Gmail",
                "Send this email to $recipient?",
                "To: $recipient\nSubject: ${emailDraft.subject}\n\n${emailDraft.body}",
            )
            if (!approved) {
                return ActionExecutionResult(false, "Okay, email cancelled.", false, "cancelled")
            }
        }

        onStatus("executing", "Opening email composer...")
        onStep("Opening email composer...")
        val opened = AppIntentToolbox.executeUri(context, mailUri, targetPkg)
        if (!opened) {
            return ActionExecutionResult(false, "Could not open an email app for $recipient.", false, "launch_failed")
        }

        return ActionExecutionResult(
            success = true,
            spokenResponse = if (plan.wantsSend) {
                "Email composer is open for $recipient. Please tap Send when ready."
            } else {
                "Email draft prepared for $recipient."
            },
            continueConversation = true,
            statusDetail = "email_composer_opened",
        )
    }

    private suspend fun handleWhatsAppMessage(
        context: Context,
        plan: CommandIntentPlan,
        allowedSet: Set<String>,
        isLocked: Boolean,
        resolvedMessage: String,
        onStatus: (String, String) -> Unit,
        onStep: (String) -> Unit,
        onConfirm: suspend (String, String, String) -> Boolean,
    ): ActionExecutionResult {
        if (isLocked) {
            return ActionExecutionResult(false, "Please unlock your phone first to prepare a WhatsApp message.", false, "locked")
        }
        val waPkg = resolveWhatsAppPackage(context)
            ?: return ActionExecutionResult(false, "WhatsApp is not installed on this device.", false, "whatsapp_not_installed")

        if (allowedSet.isNotEmpty() && waPkg !in allowedSet) {
            return ActionExecutionResult(
                false,
                "WhatsApp is not permitted. Please enable WhatsApp in Permissions.",
                false,
                "permission_denied",
            )
        }

        if (plan.recipient.isBlank()) {
            return ActionExecutionResult(
                false,
                "Who would you like to message on WhatsApp?",
                true,
                "missing_recipient",
            )
        }
        if (resolvedMessage.isBlank()) {
            return ActionExecutionResult(
                false,
                "What message would you like to prepare for ${plan.recipient} on WhatsApp?",
                true,
                "missing_message",
            )
        }

        onStatus("executing", "Finding ${plan.recipient} in contacts...")
        onStep("Finding ${plan.recipient} in contacts...")

        val lookup = ContactsResolver.resolveByName(context, plan.recipient)
        when (lookup) {
            is ContactLookupResult.PermissionDenied -> {
                return ActionExecutionResult(
                    false,
                    "Contacts permission is needed to find ${plan.recipient}. Please grant Contacts permission in Android Settings for AIRA.",
                    true,
                    "contacts_permission_denied",
                )
            }
            is ContactLookupResult.Ambiguous -> {
                val names = lookup.matches.joinToString(", ") { "${it.displayName} (${it.phoneNumber.takeLast(4)})" }
                return ActionExecutionResult(
                    false,
                    "I found multiple contacts for ${plan.recipient}: $names. Which one should I use?",
                    true,
                    "ambiguous_contact",
                )
            }
            is ContactLookupResult.MissingPhoneNumber -> {
                return ActionExecutionResult(
                    false,
                    "${lookup.displayName} does not have a phone number saved in your contacts.",
                    true,
                    "missing_phone_number",
                )
            }
            is ContactLookupResult.NotFound -> {
                return ActionExecutionResult(
                    false,
                    "I couldn't find ${plan.recipient} in your contacts. Please check the name or provide a phone number.",
                    true,
                    "contact_not_found",
                )
            }
            is ContactLookupResult.Found -> {
                val contact = lookup.contact
                onStatus("executing", "Preparing WhatsApp message...")
                onStep("Preparing WhatsApp message for ${contact.displayName}...")

                onStatus("awaiting_confirmation", "Waiting for confirmation...")
                val approved = onConfirm(
                    "WhatsApp",
                    "Open WhatsApp with this message to ${contact.displayName}?",
                    "To: ${contact.displayName}\nMessage: $resolvedMessage",
                )
                if (!approved) {
                    return ActionExecutionResult(false, "Okay, WhatsApp message cancelled.", false, "cancelled")
                }

                onStatus("executing", "Opening WhatsApp...")
                onStep("Opening WhatsApp...")
                val phoneDigits = ContactsResolver.normalizeForWhatsApp(contact.phoneNumber)
                val uri = "https://api.whatsapp.com/send?phone=$phoneDigits&text=${Uri.encode(resolvedMessage)}"
                val opened = AppIntentToolbox.executeUri(context, uri, waPkg)
                if (!opened) {
                    return ActionExecutionResult(false, "Could not open WhatsApp for ${contact.displayName}.", false, "launch_failed")
                }

                return ActionExecutionResult(
                    success = true,
                    spokenResponse = "Message prepared for ${contact.displayName} in WhatsApp. Please tap Send when ready.",
                    continueConversation = true,
                    statusDetail = "whatsapp_composer_opened",
                )
            }
        }
    }

    private fun handleWhatsAppOpenChat(
        context: Context,
        plan: CommandIntentPlan,
        allowedSet: Set<String>,
        isLocked: Boolean,
        onStatus: (String, String) -> Unit,
        onStep: (String) -> Unit,
    ): ActionExecutionResult {
        if (isLocked) {
            return ActionExecutionResult(false, "Please unlock your phone first to open WhatsApp.", false, "locked")
        }
        val waPkg = resolveWhatsAppPackage(context)
            ?: return ActionExecutionResult(false, "WhatsApp is not installed on this device.", false, "whatsapp_not_installed")
        if (allowedSet.isNotEmpty() && waPkg !in allowedSet) {
            return ActionExecutionResult(false, "WhatsApp is not permitted. Enable it in Permissions.", false, "permission_denied")
        }
        onStatus("executing", "Opening WhatsApp...")
        onStep("Opening WhatsApp...")
        if (!AppIntentToolbox.launchPermittedApp(context, waPkg, allowedSet)) {
            return ActionExecutionResult(false, "Could not open WhatsApp.", false, "launch_failed")
        }
        val subtask = if (plan.recipient.isNotBlank()) "open chat with ${plan.recipient}" else "open top chat"
        return ActionExecutionResult(
            success = true,
            spokenResponse = "",
            needsFallbackUiLoop = true,
            remainingUiSubtask = subtask,
        )
    }

    private fun handleFlashlight(
        context: Context,
        desiredState: String,
        onStatus: (String, String) -> Unit,
    ): ActionExecutionResult {
        val cm = context.getSystemService(Context.CAMERA_SERVICE) as? CameraManager
            ?: return ActionExecutionResult(false, "Flashlight is not available on this device.", false, "no_camera_service")
        return try {
            val cameraId = cm.cameraIdList.firstOrNull { id ->
                cm.getCameraCharacteristics(id).get(CameraCharacteristics.FLASH_INFO_AVAILABLE) == true
            } ?: return ActionExecutionResult(false, "No flashlight found on this device.", false, "no_flash")

            val target = when (desiredState.lowercase()) {
                "on", "enable", "true" -> true
                "off", "disable", "false" -> false
                else -> !flashlightOn
            }
            onStatus("executing", if (target) "Turning on flashlight..." else "Turning off flashlight...")
            cm.setTorchMode(cameraId, target)
            flashlightOn = target
            ActionExecutionResult(
                success = true,
                spokenResponse = if (target) "Flashlight turned on." else "Flashlight turned off.",
                continueConversation = true,
                statusDetail = if (target) "flashlight_on" else "flashlight_off",
            )
        } catch (e: Exception) {
            ActionExecutionResult(false, "Could not change flashlight state: ${e.message}", false, "flashlight_error")
        }
    }

    private fun handleSetAlarm(
        context: Context,
        plan: CommandIntentPlan,
        onStatus: (String, String) -> Unit,
        onStep: (String) -> Unit,
    ): ActionExecutionResult {
        val hour = plan.hour
        val minute = plan.minute ?: 0
        if (hour == null) {
            return ActionExecutionResult(false, "What time should I set the alarm for?", true, "missing_alarm_time")
        }
        onStatus("executing", "Setting alarm...")
        onStep("Opening Clock to set alarm...")
        val intent = Intent(AlarmClock.ACTION_SET_ALARM).apply {
            addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
            putExtra(AlarmClock.EXTRA_HOUR, hour.coerceIn(0, 23))
            putExtra(AlarmClock.EXTRA_MINUTES, minute.coerceIn(0, 59))
            putExtra(AlarmClock.EXTRA_MESSAGE, plan.label.ifBlank { "AIRA Alarm" })
        }
        return try {
            context.startActivity(intent)
            ActionExecutionResult(
                true,
                "Alarm requested for %02d:%02d.".format(hour, minute),
                true,
                "alarm_intent_sent",
            )
        } catch (_: Exception) {
            ActionExecutionResult(false, "Could not open the Clock app to set an alarm.", false, "alarm_failed")
        }
    }

    private fun handleCreateReminder(
        context: Context,
        plan: CommandIntentPlan,
        onStatus: (String, String) -> Unit,
        onStep: (String) -> Unit,
    ): ActionExecutionResult {
        val title = plan.label.ifBlank { plan.purpose.ifBlank { plan.message } }
        if (title.isBlank()) {
            return ActionExecutionResult(false, "What would you like to be reminded about?", true, "missing_reminder_title")
        }
        onStatus("executing", "Opening calendar reminder...")
        onStep("Preparing reminder...")
        val intent = Intent(Intent.ACTION_INSERT).apply {
            data = CalendarContract.Events.CONTENT_URI
            addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
            putExtra(CalendarContract.Events.TITLE, title)
        }
        return try {
            context.startActivity(intent)
            ActionExecutionResult(true, "Opened reminder editor for $title.", true, "reminder_opened")
        } catch (_: Exception) {
            ActionExecutionResult(false, "Could not open a Calendar/Reminder app.", false, "reminder_failed")
        }
    }

    private fun handleOpenApp(
        context: Context,
        appName: String,
        allowedSet: Set<String>,
        isLocked: Boolean,
        onStatus: (String, String) -> Unit,
        onStep: (String) -> Unit,
    ): ActionExecutionResult {
        if (isLocked) {
            return ActionExecutionResult(false, "Please unlock your phone first.", false, "locked")
        }
        if (appName.isBlank()) {
            return ActionExecutionResult(false, "Which app would you like me to open?", true, "missing_app")
        }
        val pm = context.packageManager
        val q = Intent(Intent.ACTION_MAIN, null).apply { addCategory(Intent.CATEGORY_LAUNCHER) }
        val infos = if (android.os.Build.VERSION.SDK_INT >= android.os.Build.VERSION_CODES.TIRAMISU) {
            pm.queryIntentActivities(q, PackageManager.ResolveInfoFlags.of(0L))
        } else {
            @Suppress("DEPRECATION")
            pm.queryIntentActivities(q, 0)
        }
        val targetNorm = appName.lowercase().replace(Regex("[^a-z0-9]"), "")
        var bestPkg = ""
        var bestLabel = ""
        var bestScore = 0.0
        for (ri in infos) {
            val pkg = ri.activityInfo?.packageName ?: continue
            if (pkg == context.packageName) continue
            val label = ri.loadLabel(pm).toString().trim()
            val lblNorm = label.lowercase().replace(Regex("[^a-z0-9]"), "")
            val score = when {
                lblNorm == targetNorm -> 1.0
                lblNorm.contains(targetNorm) || targetNorm.contains(lblNorm) -> 0.85
                else -> 0.0
            }
            if (score > bestScore) {
                bestScore = score
                bestPkg = pkg
                bestLabel = label
            }
        }
        if (bestPkg.isBlank()) {
            return ActionExecutionResult(false, "I couldn't find $appName installed on your phone.", true, "app_not_found")
        }
        if (allowedSet.isNotEmpty() && bestPkg !in allowedSet) {
            return ActionExecutionResult(false, "$bestLabel is not permitted. Enable it in Permissions.", false, "permission_denied")
        }
        onStatus("executing", "Opening $bestLabel...")
        onStep("Opening $bestLabel...")
        return if (AppIntentToolbox.launchPermittedApp(context, bestPkg, allowedSet)) {
            ActionExecutionResult(true, "Opened $bestLabel.", true, "app_opened")
        } else {
            ActionExecutionResult(false, "Could not launch $bestLabel.", false, "launch_failed")
        }
    }

    private fun handleYouTube(
        context: Context,
        query: String,
        wantsPlay: Boolean,
        allowedSet: Set<String>,
        isLocked: Boolean,
        onStatus: (String, String) -> Unit,
        onStep: (String) -> Unit,
    ): ActionExecutionResult {
        if (isLocked) return ActionExecutionResult(false, "Please unlock your phone first to open YouTube.", false, "locked")
        val ytPkg = "com.google.android.youtube"
        if (allowedSet.isNotEmpty() && ytPkg !in allowedSet) {
            return ActionExecutionResult(false, "YouTube is not permitted. Enable it in Permissions.", false, "permission_denied")
        }
        if (query.isBlank()) {
            return handleOpenApp(context, "YouTube", allowedSet, false, onStatus, onStep)
        }
        onStatus("executing", if (wantsPlay) "Searching YouTube to play..." else "Searching YouTube...")
        onStep("Opening YouTube for \"$query\"...")
        val uri = "https://www.youtube.com/results?search_query=${Uri.encode(query)}"
        if (!AppIntentToolbox.executeUri(context, uri, ytPkg)) {
            return ActionExecutionResult(false, "Could not open YouTube.", false, "launch_failed")
        }
        return if (wantsPlay) {
            ActionExecutionResult(
                success = true,
                spokenResponse = "",
                needsFallbackUiLoop = true,
                remainingUiSubtask = "play first video for $query",
            )
        } else {
            ActionExecutionResult(true, "Opened YouTube results for $query.", true, "youtube_search_opened")
        }
    }

    private fun handleMaps(
        context: Context,
        query: String,
        allowedSet: Set<String>,
        isLocked: Boolean,
        onStatus: (String, String) -> Unit,
        onStep: (String) -> Unit,
    ): ActionExecutionResult {
        if (isLocked) return ActionExecutionResult(false, "Please unlock your phone first to open Maps.", false, "locked")
        val mapsPkg = "com.google.android.apps.maps"
        if (allowedSet.isNotEmpty() && mapsPkg !in allowedSet) {
            return ActionExecutionResult(false, "Google Maps is not permitted. Enable it in Permissions.", false, "permission_denied")
        }
        onStatus("executing", "Opening Google Maps...")
        onStep("Searching Maps for \"$query\"...")
        val uri = "geo:0,0?q=${Uri.encode(query)}"
        return if (AppIntentToolbox.executeUri(context, uri, mapsPkg)) {
            ActionExecutionResult(true, "Showing $query in Google Maps.", true, "maps_opened")
        } else {
            ActionExecutionResult(false, "Could not open Google Maps.", false, "launch_failed")
        }
    }

    private fun handleCamera(
        context: Context,
        allowedSet: Set<String>,
        isLocked: Boolean,
        onStatus: (String, String) -> Unit,
        onStep: (String) -> Unit,
    ): ActionExecutionResult {
        if (isLocked) return ActionExecutionResult(false, "Please unlock your phone first to open Camera.", false, "locked")
        onStatus("executing", "Opening Camera...")
        onStep("Opening Camera...")
        val camPkg = allowedSet.firstOrNull { it.contains("camera", ignoreCase = true) }
        return if (AppIntentToolbox.executeUri(context, "aira://camera", camPkg)) {
            ActionExecutionResult(true, "Camera is open.", true, "camera_opened")
        } else {
            ActionExecutionResult(false, "Could not open Camera.", false, "launch_failed")
        }
    }

    private suspend fun handleDial(
        context: Context,
        recipient: String,
        isLocked: Boolean,
        onStatus: (String, String) -> Unit,
        onStep: (String) -> Unit,
        onConfirm: suspend (String, String, String) -> Boolean,
    ): ActionExecutionResult {
        if (isLocked) return ActionExecutionResult(false, "Please unlock your phone first.", false, "locked")
        if (recipient.isBlank()) return ActionExecutionResult(false, "Who would you like to call?", true, "missing_recipient")
        val lookup = ContactsResolver.resolveByName(context, recipient)
        return when (lookup) {
            is ContactLookupResult.Found -> {
                onStatus("awaiting_confirmation", "Waiting for confirmation...")
                val approved = onConfirm("Phone", "Open dialer for ${lookup.contact.displayName}?", lookup.contact.phoneNumber)
                if (!approved) return ActionExecutionResult(false, "Call cancelled.", false, "cancelled")
                onStep("Opening dialer...")
                if (AppIntentToolbox.executeUri(context, "tel:${lookup.contact.phoneNumber}", null)) {
                    ActionExecutionResult(true, "Dialer opened for ${lookup.contact.displayName}.", true, "dialer_opened")
                } else {
                    ActionExecutionResult(false, "Could not open the dialer.", false, "launch_failed")
                }
            }
            is ContactLookupResult.Ambiguous -> ActionExecutionResult(false, "Multiple contacts match $recipient. Which one?", true, "ambiguous_contact")
            is ContactLookupResult.PermissionDenied -> ActionExecutionResult(false, "Contacts permission is needed to find $recipient.", true, "contacts_permission_denied")
            is ContactLookupResult.MissingPhoneNumber -> ActionExecutionResult(false, "${lookup.displayName} has no phone number saved.", true, "missing_phone_number")
            is ContactLookupResult.NotFound -> ActionExecutionResult(false, "Couldn't find $recipient in contacts.", true, "contact_not_found")
        }
    }

    private fun handleOpenUrl(
        context: Context,
        url: String,
        allowedSet: Set<String>,
        isLocked: Boolean,
        onStatus: (String, String) -> Unit,
        onStep: (String) -> Unit,
    ): ActionExecutionResult {
        if (isLocked) return ActionExecutionResult(false, "Please unlock your phone first.", false, "locked")
        if (url.isBlank()) return ActionExecutionResult(false, "Which link should I open?", true, "missing_url")
        val normalized = if (url.startsWith("http://") || url.startsWith("https://")) url else "https://$url"
        onStatus("executing", "Opening link...")
        onStep("Opening $normalized...")
        return if (AppIntentToolbox.executeUri(context, normalized, null)) {
            ActionExecutionResult(true, "Opened link.", true, "url_opened")
        } else {
            ActionExecutionResult(false, "Could not open that link.", false, "launch_failed")
        }
    }

    private fun resolveWhatsAppPackage(context: Context): String? {
        val pm = context.packageManager
        for (pkg in listOf("com.whatsapp", "com.whatsapp.w4b")) {
            try {
                pm.getPackageInfo(pkg, 0)
                return pkg
            } catch (_: PackageManager.NameNotFoundException) {
            }
        }
        return null
    }

    private fun resolveEmailPackage(context: Context, allowedSet: Set<String>): String? {
        val pm = context.packageManager
        val preferred = listOf(
            "com.google.android.gm",
            "com.samsung.android.email.provider",
            "com.microsoft.office.outlook",
            "com.yahoo.mobile.client.android.mail",
        )
        for (pkg in preferred) {
            if (allowedSet.isNotEmpty() && pkg !in allowedSet) continue
            try {
                pm.getPackageInfo(pkg, 0)
                return pkg
            } catch (_: PackageManager.NameNotFoundException) {
            }
        }
        return allowedSet.firstOrNull { it.contains("mail", ignoreCase = true) || it.contains("gm", ignoreCase = true) }
    }

    fun normalizeSpokenEmail(input: String): String =
        input.replace(
            Regex(
                "\\b([a-zA-Z0-9._-]+)\\s+at\\s+(gmail|yahoo|outlook|hotmail|icloud|protonmail|proton)\\s+dot\\s+(com|in|org|net|edu|co\\.in)\\b",
                RegexOption.IGNORE_CASE,
            ),
        ) { mr ->
            "${mr.groupValues[1].lowercase()}@${mr.groupValues[2].lowercase()}.${mr.groupValues[3].lowercase()}"
        }.trim()
}

