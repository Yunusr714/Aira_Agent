package com.aira.agent

import android.content.Context

data class IntentStageResult(
    val plan: CommandIntentPlan?,
    val rawInference: RawInferenceResult,
    val parseTimeMs: Long,
    val validationStatus: String,
    val errorDetail: String = "",
)

data class EmailStageResult(
    val email: GeneratedEmail?,
    val rawInference: RawInferenceResult,
    val parseTimeMs: Long,
    val validationStatus: String,
    val errorDetail: String = "",
)

data class MessageStageResult(
    val message: String?,
    val rawInference: RawInferenceResult,
    val parseTimeMs: Long,
    val validationStatus: String,
    val errorDetail: String = "",
)

/**
 * Clean two-stage local LLM pipeline using the initialized Gemma 3 1B / Qwen 3.5 2B engine:
 *  - Stage 1: Compact structured Intent Understanding (NO UI tree, NO angle-bracket templates).
 *  - Stage 2: Dedicated Email or Message Content Generation ONLY when generate_content is true.
 * Every output is strictly validated by [LlmOutputValidator] with at most one bounded retry.
 */
object IntentAndContentEngine {

    private const val INTENT_SYSTEM_PROMPT = """Map the user command to ONE JSON object:
{"action":"DRAFT_EMAIL|PREPARE_WHATSAPP_MESSAGE|OPEN_APP|PLAY_YOUTUBE|SEARCH_YOUTUBE|SEARCH_LOCATION|SET_ALARM|TOGGLE_FLASHLIGHT|CONVERSATIONAL_RESPONSE","parameters":{}}
Parameters: recipient, message, purpose, app_name, query, state ("on"/"off"), hour, minute, generate_content (true/false).
WhatsApp commands MUST use PREPARE_WHATSAPP_MESSAGE. Exact quoted/given messages set generate_content=false. Output JSON only."""

    private const val EMAIL_SYSTEM_PROMPT = """Write a polite, concise email. Reply ONLY with JSON:
{"subject":"...","body":"..."}
Use complete real sentences separated by \n\n. No placeholders or brackets. Do not invent dates or medical details."""

    private const val MESSAGE_SYSTEM_PROMPT = """Write one short friendly WhatsApp message. Reply ONLY with JSON:
{"message":"..."}
No placeholders or brackets."""

    fun classifyIntent(
        context: Context,
        reqCtx: RequestContext,
        previousEmail: EmailDraftContext?,
    ): IntentStageResult {
        val includeEmailCtx = previousEmail != null && LlmOutputValidator.isEmailFollowUp(reqCtx.command)
        val userPrompt = buildString {
            if (includeEmailCtx && previousEmail != null) {
                append("Previous email draft context:\n")
                if (previousEmail.recipient.isNotBlank()) {
                    append("recipient: ").append(previousEmail.recipient).append('\n')
                }
                append("subject: ").append(previousEmail.subject).append('\n')
                append("purpose: ").append(previousEmail.purpose).append("\n\n")
            }
            append("User command: ").append(reqCtx.command.trim().take(320))
        }

        val first = LocalLlmRouter.runTaskPrompt(
            context = context,
            systemPrompt = INTENT_SYSTEM_PROMPT,
            userPrompt = userPrompt,
            expectJson = true,
            maxOutputTokens = 128,
            maxOutputChars = 420,
            temperature = 0.05f,
            timeoutSec = 12L,
            externalCancel = reqCtx.cancelled,
        )
        DiagnosticLogger.logStage(reqCtx.requestId, "intent_raw_1", first.text)

        if (reqCtx.isCancelled()) {
            return IntentStageResult(null, first, 0L, "cancelled", "Request cancelled")
        }

        val parseStart = System.currentTimeMillis()
        var parsed = LlmOutputValidator.parseIntentJson(first.text)
        var validationError = when {
            first.error.isNotBlank() && parsed == null -> "engine_error:${first.error}"
            first.timedOut && parsed == null -> "timeout"
            LlmOutputValidator.hasRepetitionLoop(first.text) -> "repetition_loop"
            parsed == null -> "invalid_intent_json"
            else -> LlmOutputValidator.checkAppConsistency(reqCtx.command, parsed)
        }
        var totalParseMs = System.currentTimeMillis() - parseStart
        var finalRaw = first

        // Bounded single correction attempt if JSON was invalid or contradicted the requested app
        if (validationError != null && !reqCtx.isCancelled() && first.error.isBlank()) {
            val correctionPrompt = buildString {
                append("Your previous output had an error: ").append(validationError).append(".\n")
                append("Fix it and output one valid JSON object matching the user command.\n")
                append("User command: ").append(reqCtx.command.trim().take(320))
            }
            val retry = LocalLlmRouter.runTaskPrompt(
                context = context,
                systemPrompt = INTENT_SYSTEM_PROMPT,
                userPrompt = correctionPrompt,
                expectJson = true,
                maxOutputTokens = 128,
                maxOutputChars = 420,
                temperature = 0.02f,
                timeoutSec = 10L,
                externalCancel = reqCtx.cancelled,
            )
            DiagnosticLogger.logStage(reqCtx.requestId, "intent_raw_2", retry.text)
            val retryParseStart = System.currentTimeMillis()
            val retryParsed = LlmOutputValidator.parseIntentJson(retry.text)
            val retryErr = when {
                LlmOutputValidator.hasRepetitionLoop(retry.text) -> "repetition_loop"
                retryParsed == null -> "invalid_intent_json"
                else -> LlmOutputValidator.checkAppConsistency(reqCtx.command, retryParsed)
            }
            totalParseMs += (System.currentTimeMillis() - retryParseStart)
            finalRaw = retry.copy(
                initTimeMs = first.initTimeMs + retry.initTimeMs,
                promptBuildMs = first.promptBuildMs + retry.promptBuildMs,
                inferenceTimeMs = first.inferenceTimeMs + retry.inferenceTimeMs,
                approxOutputTokens = first.approxOutputTokens + retry.approxOutputTokens,
            )
            if (retryErr == null && retryParsed != null) {
                parsed = retryParsed
                validationError = null
            } else {
                parsed = null
                validationError = retryErr
            }
        }

        // Preserve email follow-up recipient/purpose if user asked to rewrite the existing draft
        if (validationError == null && parsed != null && includeEmailCtx && previousEmail != null) {
            if (parsed.action == ActionId.DRAFT_EMAIL) {
                parsed = parsed.copy(
                    recipient = parsed.recipient.ifBlank { previousEmail.recipient },
                    purpose = parsed.purpose.ifBlank { previousEmail.purpose },
                    generateContent = true,
                )
            }
        }

        return IntentStageResult(
            plan = if (validationError == null) parsed else null,
            rawInference = finalRaw,
            parseTimeMs = totalParseMs,
            validationStatus = if (validationError == null) "ok" else validationError,
            errorDetail = validationError.orEmpty(),
        )
    }

    fun generateEmail(
        context: Context,
        reqCtx: RequestContext,
        recipient: String,
        purpose: String,
        previousEmail: EmailDraftContext?,
    ): EmailStageResult {
        val isRewrite = previousEmail != null && LlmOutputValidator.isEmailFollowUp(reqCtx.command)
        val userPrompt = buildString {
            append("User request: ").append(reqCtx.command.trim().take(280)).append('\n')
            if (purpose.isNotBlank()) {
                append("Purpose: ").append(purpose.trim().take(200)).append('\n')
            }
            if (recipient.isNotBlank()) {
                append("Recipient address: ").append(recipient.trim()).append('\n')
            }
            if (isRewrite && previousEmail != null) {
                append("Previous subject: ").append(previousEmail.subject).append('\n')
                append("Previous body: ").append(previousEmail.body.take(360)).append('\n')
                append("Revise the email according to the user request above.\n")
            }
            append("Write the final JSON object now.")
        }

        val first = LocalLlmRouter.runTaskPrompt(
            context = context,
            systemPrompt = EMAIL_SYSTEM_PROMPT,
            userPrompt = userPrompt,
            expectJson = true,
            maxOutputTokens = 180,
            maxOutputChars = 650,
            temperature = 0.35f,
            timeoutSec = 14L,
            externalCancel = reqCtx.cancelled,
        )
        DiagnosticLogger.logStage(reqCtx.requestId, "email_raw_1", first.text)

        val parseStart = System.currentTimeMillis()
        val (email1, status1) = LlmOutputValidator.parseAndValidateEmail(first.text, reqCtx.command)
        var totalParseMs = System.currentTimeMillis() - parseStart

        if (email1 != null || reqCtx.isCancelled()) {
            return EmailStageResult(email1, first, totalParseMs, status1, if (email1 == null) status1 else "")
        }

        // Bounded regeneration attempt when leakage/placeholder/repetition was detected
        val retryPrompt = buildString {
            append("Generate a real, polite email for this request without any placeholders or brackets: ")
            append(purpose.ifBlank { reqCtx.command.trim() }.take(240))
            if (recipient.isNotBlank()) append(" To: ").append(recipient)
            append(". Return JSON with real \"subject\" and \"body\" strings.")
        }
        val retry = LocalLlmRouter.runTaskPrompt(
            context = context,
            systemPrompt = EMAIL_SYSTEM_PROMPT,
            userPrompt = retryPrompt,
            expectJson = true,
            maxOutputTokens = 180,
            maxOutputChars = 650,
            temperature = 0.4f,
            timeoutSec = 14L,
            externalCancel = reqCtx.cancelled,
        )
        DiagnosticLogger.logStage(reqCtx.requestId, "email_raw_2", retry.text)
        val p2Start = System.currentTimeMillis()
        val (email2, status2) = LlmOutputValidator.parseAndValidateEmail(retry.text, reqCtx.command)
        totalParseMs += (System.currentTimeMillis() - p2Start)
        val combinedRaw = retry.copy(
            initTimeMs = first.initTimeMs + retry.initTimeMs,
            promptBuildMs = first.promptBuildMs + retry.promptBuildMs,
            inferenceTimeMs = first.inferenceTimeMs + retry.inferenceTimeMs,
            approxOutputTokens = first.approxOutputTokens + retry.approxOutputTokens,
        )
        return EmailStageResult(email2, combinedRaw, totalParseMs, status2, if (email2 == null) status2 else "")
    }

    fun generateWhatsAppMessage(
        context: Context,
        reqCtx: RequestContext,
        recipient: String,
        purpose: String,
    ): MessageStageResult {
        val userPrompt = buildString {
            append("Write a ready-to-send WhatsApp message for this request: ")
            append(purpose.ifBlank { reqCtx.command.trim() }.take(240))
            if (recipient.isNotBlank()) append("\nRecipient: ").append(recipient)
            append("\nReturn JSON with the \"message\" field now.")
        }

        val raw = LocalLlmRouter.runTaskPrompt(
            context = context,
            systemPrompt = MESSAGE_SYSTEM_PROMPT,
            userPrompt = userPrompt,
            expectJson = true,
            maxOutputTokens = 100,
            maxOutputChars = 320,
            temperature = 0.4f,
            timeoutSec = 10L,
            externalCancel = reqCtx.cancelled,
        )
        DiagnosticLogger.logStage(reqCtx.requestId, "wa_msg_raw", raw.text)
        val parseStart = System.currentTimeMillis()
        val (msg, status) = LlmOutputValidator.validateMessageText(raw.text)
        val parseMs = System.currentTimeMillis() - parseStart
        return MessageStageResult(msg, raw, parseMs, status, if (msg == null) status else "")
    }
}

