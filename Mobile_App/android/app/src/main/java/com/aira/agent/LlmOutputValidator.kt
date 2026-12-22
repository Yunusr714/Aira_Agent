package com.aira.agent

import org.json.JSONObject

/**
 * Pure-Kotlin validator, JSON extractor, prompt-leakage detector, repetition guard,
 * and cross-app consistency checker shared by the local LLM pipeline and JVM unit tests.
 */
object LlmOutputValidator {

    private val CHAR_REPEAT_REGEX = Regex("(.)\\1{6,}")
    private val ANGLE_PLACEHOLDER_REGEX = Regex("<\\s*(?:short|concise|brief|email|subject|body|message|name|recipient|your|insert|placeholder|3\\s+concise|text|content|date|reason|topic|reply|summary)[^>]{0,40}>", RegexOption.IGNORE_CASE)
    private val GENERIC_ANGLE_TAG_REGEX = Regex("<[a-zA-Z0-9][a-zA-Z0-9 _./-]{1,42}>")
    private val SQUARE_PLACEHOLDER_REGEX = Regex("\\[(?:your\\s*name|name|recipient|date|dates|subject|body|company|insert[^\\]]*|placeholder|email|phone|signature|title|sender)[^\\]]*]", RegexOption.IGNORE_CASE)
    private val SCHEMA_TOKEN_REGEX = Regex("\\b(?:str\\|null|int\\|null|bool\\|null|tap\\|type\\|scroll|draft_email\\|prepare_whatsapp)\\b", RegexOption.IGNORE_CASE)

    private val PROMPT_LEAK_PHRASES = listOf(
        "never use bracket placeholders",
        "never write brackets",
        "output strictly",
        "return only valid json",
        "output one tiny json",
        "based on your request, i am currently processing",
        "i am currently processing the command",
        "keys: {",
        "short subject",
        "concise sentences",
    )

    private val EMAIL_FOLLOWUP_REGEX = Regex(
        "\\b(?:make it|rewrite|edit it|change the (?:subject|body|tone)|more (?:professional|formal|polite|concise|friendly|casual|short)|shorter|longer|update the (?:email|draft)|that email|this email|the draft)\\b",
        RegexOption.IGNORE_CASE,
    )

    private val EXPLICIT_WHATSAPP_REGEX = Regex("\\b(?:whatsapp|watsapp|whatsap|whats app)\\b", RegexOption.IGNORE_CASE)
    private val EXPLICIT_EMAIL_REGEX = Regex("\\b(?:gmail|email|e-mail|mail)\\b|[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\\.[A-Za-z]{2,}", RegexOption.IGNORE_CASE)
    private val EXPLICIT_YOUTUBE_REGEX = Regex("\\byoutube\\b", RegexOption.IGNORE_CASE)
    private val EXPLICIT_FLASHLIGHT_REGEX = Regex("\\b(?:flashlight|torch)\\b", RegexOption.IGNORE_CASE)
    private val EXPLICIT_ALARM_REGEX = Regex("\\b(?:alarm|wake me up)\\b", RegexOption.IGNORE_CASE)

    /**
     * Detects single-character loops ("aaaaaaa") as well as repeated phrase/sentence loops
     * (e.g. "Based on your request, I am currently processing the command..." repeated 2+ times).
     */
    fun hasRepetitionLoop(text: String): Boolean {
        if (text.isBlank()) return false
        if (CHAR_REPEAT_REGEX.containsMatchIn(text)) return true

        val normalized = text.lowercase().replace(Regex("\\s+"), " ").trim()
        if (normalized.length < 48) return false

        // Check sentence-level duplicates
        val sentences = normalized
            .split(Regex("[.!?]+"))
            .map { it.trim() }
            .filter { it.length >= 16 }
        if (sentences.size >= 2) {
            val seen = HashSet<String>()
            var dupCount = 0
            for (s in sentences) {
                if (!seen.add(s)) {
                    dupCount++
                    if (dupCount >= 1) return true
                }
            }
        }

        // Check sliding 5-word n-gram repetition (catches loops without punctuation)
        val words = normalized.split(' ').filter { it.isNotBlank() }
        if (words.size >= 12) {
            val gramCounts = HashMap<String, Int>()
            val windowSize = 5
            for (i in 0..words.size - windowSize) {
                val gram = words.subList(i, i + windowSize).joinToString(" ")
                val c = (gramCounts[gram] ?: 0) + 1
                if (c >= 3) return true
                gramCounts[gram] = c
            }
        }

        return false
    }

    /**
     * Returns true if the text contains leaked prompt instructions, angle/square bracket
     * placeholders, or raw schema tokens.
     */
    fun hasPromptLeakage(text: String): Boolean {
        if (text.isBlank()) return false
        val low = text.lowercase()
        if (PROMPT_LEAK_PHRASES.any { low.contains(it) }) return true
        if (ANGLE_PLACEHOLDER_REGEX.containsMatchIn(text)) return true
        if (GENERIC_ANGLE_TAG_REGEX.containsMatchIn(text)) return true
        if (SQUARE_PLACEHOLDER_REGEX.containsMatchIn(text)) return true
        if (SCHEMA_TOKEN_REGEX.containsMatchIn(text)) return true
        val trimmed = text.trim()
        if (trimmed == "str" || trimmed == "null" || trimmed == "string" || trimmed == "int") return true
        return false
    }

    /**
     * Returns true if the command is clearly a follow-up to the previous email draft
     * (e.g. "make it more professional") and does NOT switch to another app.
     */
    fun isEmailFollowUp(command: String): Boolean {
        if (command.isBlank()) return false
        if (EXPLICIT_WHATSAPP_REGEX.containsMatchIn(command) ||
            EXPLICIT_YOUTUBE_REGEX.containsMatchIn(command) ||
            EXPLICIT_FLASHLIGHT_REGEX.containsMatchIn(command) ||
            EXPLICIT_ALARM_REGEX.containsMatchIn(command)
        ) {
            return false
        }
        return EMAIL_FOLLOWUP_REGEX.containsMatchIn(command)
    }

    /**
     * Extracts the first balanced JSON object substring from raw model output,
     * stripping markdown fences and any <think>...</think> preamble.
     */
    fun extractBalancedJson(raw: String): String? {
        val cleaned = raw
            .replace(Regex("<think>.*?</think>", setOf(RegexOption.DOT_MATCHES_ALL, RegexOption.IGNORE_CASE)), "")
            .trim()
        val start = cleaned.indexOf('{')
        if (start < 0) return null
        var depth = 0
        var inString = false
        var escaped = false
        for (i in start until cleaned.length) {
            val ch = cleaned[i]
            if (escaped) {
                escaped = false
                continue
            }
            if (ch == '\\') {
                escaped = true
                continue
            }
            if (ch == '"') {
                inString = !inString
                continue
            }
            if (!inString) {
                if (ch == '{') depth++
                else if (ch == '}') {
                    depth--
                    if (depth == 0) {
                        return cleaned.substring(start, i + 1)
                    }
                }
            }
        }
        return null
    }

    fun hasBalancedJsonObject(text: String): Boolean = extractBalancedJson(text) != null

    /**
     * Parses a structured Stage 1 Intent JSON response into [CommandIntentPlan].
     */
    fun parseIntentJson(raw: String): CommandIntentPlan? {
        val jsonStr = extractBalancedJson(raw) ?: return null
        return try {
            val obj = JSONObject(jsonStr)
            val action = ActionId.fromRaw(obj.optString("action", ""))
            val params = obj.optJSONObject("parameters") ?: obj

            fun cleanField(key: String): String {
                if (params.isNull(key)) return ""
                val v = params.optString(key, "").trim()
                if (v.equals("null", ignoreCase = true) || v.equals("none", ignoreCase = true) || v == "str") return ""
                return v
            }

            CommandIntentPlan(
                action = action,
                recipient = cleanField("recipient"),
                message = cleanField("message"),
                purpose = cleanField("purpose"),
                subject = cleanField("subject"),
                appName = cleanField("app_name").ifBlank { cleanField("app") },
                query = cleanField("query"),
                state = cleanField("state").lowercase(),
                hour = if (params.has("hour") && !params.isNull("hour")) params.optInt("hour", -1).takeIf { it in 0..23 } else null,
                minute = if (params.has("minute") && !params.isNull("minute")) params.optInt("minute", -1).takeIf { it in 0..59 } else null,
                label = cleanField("label"),
                generateContent = params.optBoolean("generate_content", false),
                wantsSend = params.optBoolean("wants_send", false),
                clarificationQuestion = cleanField("question").ifBlank { cleanField("clarification_question") },
                replyText = cleanField("reply").ifBlank { cleanField("response") },
                rawJson = jsonStr,
            )
        } catch (_: Exception) {
            null
        }
    }

    /**
     * Parses a dedicated Stage 2 Email Generation JSON response.
     * Supports standard JSON `{"subject":"...","body":"..."}` as well as line-based
     * `Subject: ...` fallback only when the output passes leakage & repetition checks.
     */
    fun parseAndValidateEmail(raw: String, originalCommand: String): Pair<GeneratedEmail?, String> {
        if (raw.isBlank()) return null to "empty_output"
        if (hasRepetitionLoop(raw)) return null to "repetition_loop"

        val jsonStr = extractBalancedJson(raw)
        var subject = ""
        var body = ""

        if (jsonStr != null) {
            try {
                val obj = JSONObject(jsonStr)
                subject = obj.optString("subject", "").trim()
                body = obj.optString("body", "").trim()
                    .replace("\\n", "\n")
                    .replace("\\\"", "\"")
            } catch (_: Exception) {
                return null to "malformed_json"
            }
        } else {
            val cleaned = raw
                .replace(Regex("^```(?:json)?\\s*", RegexOption.IGNORE_CASE), "")
                .replace(Regex("\\s*```$"), "")
                .trim()
            val lines = cleaned.lines()
            val subjLine = lines.firstOrNull { it.trim().startsWith("Subject:", ignoreCase = true) }
            if (subjLine != null) {
                subject = subjLine.substringAfter(':').trim()
                body = lines.filter { it !== subjLine }.joinToString("\n").trim()
            } else {
                return null to "no_structured_email"
            }
        }

        val validationError = validateEmailDraft(subject, body, originalCommand)
        return if (validationError == null) {
            GeneratedEmail(subject = subject, body = body) to "ok"
        } else {
            null to validationError
        }
    }

    fun validateEmailDraft(subject: String, body: String, originalCommand: String): String? {
        if (subject.isBlank()) return "missing_subject"
        if (body.isBlank()) return "missing_body"
        if (subject.length < 3 || subject.length > 140) return "invalid_subject_length"
        if (body.length < 20) return "body_too_short"
        if (hasPromptLeakage(subject)) return "prompt_leakage_in_subject"
        if (hasPromptLeakage(body)) return "prompt_leakage_in_body"
        if (hasRepetitionLoop(body)) return "repetition_in_body"
        if (subject.equals(originalCommand.trim(), ignoreCase = true)) return "subject_echoed_command"
        return null
    }

    fun validateMessageText(raw: String): Pair<String?, String> {
        val cleaned = raw
            .replace(Regex("^```(?:json)?\\s*", RegexOption.IGNORE_CASE), "")
            .replace(Regex("\\s*```$"), "")
            .trim()
            .trim('"')
        val jsonStr = extractBalancedJson(cleaned)
        val text = if (jsonStr != null) {
            try {
                val obj = JSONObject(jsonStr)
                obj.optString("message", obj.optString("body", obj.optString("text", ""))).trim()
            } catch (_: Exception) {
                ""
            }
        } else {
            cleaned
        }
        if (text.isBlank()) return null to "empty_message"
        if (hasPromptLeakage(text)) return null to "prompt_leakage_in_message"
        if (hasRepetitionLoop(text)) return null to "repetition_in_message"
        return text to "ok"
    }

    /**
     * Ensures the model's chosen action does not contradict an app explicitly named by the user.
     * Prevents e.g. WhatsApp requests from ever routing to Gmail!
     */
    fun checkAppConsistency(userCommand: String, plan: CommandIntentPlan): String? {
        val mentionsWhatsApp = EXPLICIT_WHATSAPP_REGEX.containsMatchIn(userCommand)
        val mentionsEmail = EXPLICIT_EMAIL_REGEX.containsMatchIn(userCommand)
        val mentionsYouTube = EXPLICIT_YOUTUBE_REGEX.containsMatchIn(userCommand)
        val mentionsFlashlight = EXPLICIT_FLASHLIGHT_REGEX.containsMatchIn(userCommand)
        val mentionsAlarm = EXPLICIT_ALARM_REGEX.containsMatchIn(userCommand)

        if (mentionsWhatsApp && !mentionsEmail) {
            if (plan.action == ActionId.DRAFT_EMAIL) {
                return "mismatch_expected_whatsapp_got_email"
            }
            if (plan.action == ActionId.OPEN_APP && plan.appName.contains("mail", ignoreCase = true)) {
                return "mismatch_expected_whatsapp_got_mail_app"
            }
        }
        if (mentionsEmail && !mentionsWhatsApp) {
            if (plan.action == ActionId.PREPARE_WHATSAPP_MESSAGE || plan.action == ActionId.WHATSAPP_OPEN_CHAT) {
                return "mismatch_expected_email_got_whatsapp"
            }
        }
        if (mentionsYouTube && !mentionsEmail && !mentionsWhatsApp) {
            if (plan.action == ActionId.DRAFT_EMAIL || plan.action == ActionId.PREPARE_WHATSAPP_MESSAGE) {
                return "mismatch_expected_youtube_got_${plan.action.name.lowercase()}"
            }
        }
        if (mentionsFlashlight && plan.action != ActionId.TOGGLE_FLASHLIGHT && plan.action != ActionId.CLARIFICATION_REQUIRED) {
            return "mismatch_expected_flashlight_got_${plan.action.name.lowercase()}"
        }
        if (mentionsAlarm && plan.action != ActionId.SET_ALARM && plan.action != ActionId.CLARIFICATION_REQUIRED) {
            return "mismatch_expected_alarm_got_${plan.action.name.lowercase()}"
        }
        return null
    }
}

