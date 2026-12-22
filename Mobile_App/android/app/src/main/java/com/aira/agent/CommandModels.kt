package com.aira.agent

import java.util.UUID
import java.util.concurrent.atomic.AtomicBoolean

/**
 * Validated, typed action identifiers produced by the Intent Understanding stage
 * and executed exclusively by [ActionDispatcher].
 */
enum class ActionId {
    DRAFT_EMAIL,
    PREPARE_WHATSAPP_MESSAGE,
    OPEN_APP,
    SEARCH_YOUTUBE,
    PLAY_YOUTUBE,
    SEARCH_LOCATION,
    SET_ALARM,
    CREATE_REMINDER,
    TOGGLE_FLASHLIGHT,
    OPEN_URL,
    DIAL_PHONE,
    OPEN_CAMERA,
    WHATSAPP_OPEN_CHAT,
    CONVERSATIONAL_RESPONSE,
    CLARIFICATION_REQUIRED,
    UNSUPPORTED_ACTION,
    UI_AUTOMATION,
    ;

    companion object {
        fun fromRaw(raw: String?): ActionId {
            val norm = raw?.trim()?.uppercase()?.replace('-', '_')?.replace(' ', '_').orEmpty()
            return when (norm) {
                "DRAFT_EMAIL", "SEND_EMAIL", "EMAIL", "COMPOSE_EMAIL", "WRITE_EMAIL" -> DRAFT_EMAIL
                "PREPARE_WHATSAPP_MESSAGE", "SEND_WHATSAPP_MESSAGE", "WHATSAPP_MESSAGE",
                "SEND_WHATSAPP", "WHATSAPP", "MESSAGE_WHATSAPP", -> PREPARE_WHATSAPP_MESSAGE
                "WHATSAPP_OPEN_CHAT", "OPEN_WHATSAPP_CHAT", "OPEN_TOP_CHAT" -> WHATSAPP_OPEN_CHAT
                "OPEN_APP", "LAUNCH_APP", "OPEN" -> OPEN_APP
                "SEARCH_YOUTUBE", "YOUTUBE_SEARCH" -> SEARCH_YOUTUBE
                "PLAY_YOUTUBE", "YOUTUBE_PLAY", "PLAY_VIDEO", "PLAY_SONG" -> PLAY_YOUTUBE
                "SEARCH_LOCATION", "MAPS_SEARCH", "NAVIGATE", "OPEN_MAPS" -> SEARCH_LOCATION
                "SET_ALARM", "ALARM" -> SET_ALARM
                "CREATE_REMINDER", "REMINDER", "SET_REMINDER" -> CREATE_REMINDER
                "TOGGLE_FLASHLIGHT", "FLASHLIGHT", "TORCH" -> TOGGLE_FLASHLIGHT
                "OPEN_URL", "OPEN_URI" -> OPEN_URL
                "DIAL_PHONE", "CALL_PHONE", "CALL", "DIAL" -> DIAL_PHONE
                "OPEN_CAMERA", "CAMERA", "TAKE_PHOTO" -> OPEN_CAMERA
                "CONVERSATIONAL_RESPONSE", "CONVERSATION", "ANSWER", "CHAT", "REPLY", "DONE" -> CONVERSATIONAL_RESPONSE
                "CLARIFICATION_REQUIRED", "CLARIFY", "ASK_USER" -> CLARIFICATION_REQUIRED
                "UI_AUTOMATION", "UI_STEP" -> UI_AUTOMATION
                else -> UNSUPPORTED_ACTION
            }
        }
    }
}

/**
 * Isolated per-command execution context. Every command receives a unique [requestId]
 * and its own [cancelled] token so stale callbacks or older tasks cannot overwrite
 * or execute side effects for newer commands.
 */
class RequestContext(
    val command: String,
    val source: String,
    val requestId: String = UUID.randomUUID().toString().take(8),
    val startedAtMs: Long = System.currentTimeMillis(),
    val cancelled: AtomicBoolean = AtomicBoolean(false),
) {
    fun isCancelled(): Boolean = cancelled.get()
    fun cancel() {
        cancelled.set(true)
    }
}

/**
 * Structured output of Stage 1 (Intent Understanding).
 */
data class CommandIntentPlan(
    val action: ActionId,
    val recipient: String = "",
    val message: String = "",
    val purpose: String = "",
    val subject: String = "",
    val appName: String = "",
    val query: String = "",
    val state: String = "", // e.g. "on", "off", "toggle" for flashlight
    val hour: Int? = null,
    val minute: Int? = null,
    val label: String = "",
    val generateContent: Boolean = false,
    val wantsSend: Boolean = false,
    val clarificationQuestion: String = "",
    val replyText: String = "",
    val rawJson: String = "",
)

/**
 * Validated output of Stage 2 (Dedicated Email Generation).
 */
data class GeneratedEmail(
    val subject: String,
    val body: String,
)

/**
 * Preserved snapshot of the most recent email draft for relevant follow-up commands only
 * (e.g. "Make it more professional"). Never leaked into WhatsApp or other app commands.
 */
data class EmailDraftContext(
    val recipient: String,
    val subject: String,
    val body: String,
    val purpose: String,
    val createdAtMs: Long = System.currentTimeMillis(),
)

/**
 * Low-level telemetry returned from a single local LLM inference call.
 */
data class RawInferenceResult(
    val text: String,
    val engineId: String,
    val initTimeMs: Long = 0L,
    val promptBuildMs: Long = 0L,
    val promptTokens: Int = 0,
    val ttftMs: Long = 0L,
    val inferenceTimeMs: Long = 0L,
    val outputChars: Int = 0,
    val approxOutputTokens: Int = 0,
    val cancelled: Boolean = false,
    val timedOut: Boolean = false,
    val error: String = "",
) {
    val tokensPerSecond: Double
        get() = if (inferenceTimeMs > 0 && approxOutputTokens > 0) {
            (approxOutputTokens * 1000.0) / inferenceTimeMs.toDouble()
        } else {
            0.0
        }
}

/**
 * Outcome returned by a native Kotlin ActionHandler.
 */
data class ActionExecutionResult(
    val success: Boolean,
    val spokenResponse: String,
    val continueConversation: Boolean = true,
    val statusDetail: String = "",
    val needsFallbackUiLoop: Boolean = false,
    val remainingUiSubtask: String = "",
)

/**
 * Developer diagnostic record captured per command execution.
 */
data class PipelineDiagnosticRecord(
    val requestId: String,
    val commandRedacted: String,
    val engineId: String,
    val modelInitialized: Boolean,
    val promptTokens: Int,
    val rawOutputRedacted: String,
    val parsedAction: String,
    val validationStatus: String,
    val selectedHandler: String,
    val initMs: Long,
    val promptMs: Long,
    val ttftMs: Long,
    val inferenceMs: Long,
    val parseMs: Long,
    val actionMs: Long,
    val totalMs: Long,
    val tokensPerSec: Double,
    val usedMemoryMb: Long,
    val finalStatus: String,
    val errorDetail: String = "",
    val timestampMs: Long = System.currentTimeMillis(),
)

