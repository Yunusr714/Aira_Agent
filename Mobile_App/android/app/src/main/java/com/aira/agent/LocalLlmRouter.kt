package com.aira.agent

import android.content.Context
import okhttp3.OkHttpClient
import okhttp3.Request
import org.json.JSONObject
import java.io.File
import java.io.FileOutputStream
import java.util.concurrent.TimeUnit

/**
 * Unified local-LLM facade + shared prompt/JSON/download utilities for:
 *  - Gemma 3 1B (MediaPipe GenAI `.task`)
 *  - Qwen 3.5 2B (Google LiteRT-LM `.litertlm`)
 */
object LocalLlmRouter {

    private val REPEAT_LOOP_REGEX = Regex("(.)\\1{6,}")
    private val PLACEHOLDER_LINE_REGEX = Regex("\\[[A-Za-z0-9 _.-]{2,32}]")

    fun isAnyModelReady(context: Context): Boolean =
        LocalGemmaEngine.isModelReady(context) || LocalQwenEngine.isModelReady(context)

    fun activeModelId(context: Context): String {
        val preferred = AiraConfigStore.getActiveLocalModel(context)
        if (preferred == AiraConfigStore.MODEL_QWEN_3_5_2B && LocalQwenEngine.isModelReady(context)) {
            return AiraConfigStore.MODEL_QWEN_3_5_2B
        }
        if (preferred == AiraConfigStore.MODEL_GEMMA_3_1B && LocalGemmaEngine.isModelReady(context)) {
            return AiraConfigStore.MODEL_GEMMA_3_1B
        }
        if (LocalQwenEngine.isModelReady(context)) return AiraConfigStore.MODEL_QWEN_3_5_2B
        if (LocalGemmaEngine.isModelReady(context)) return AiraConfigStore.MODEL_GEMMA_3_1B
        return preferred
    }

    fun selectActiveModel(context: Context, modelId: String): String {
        val normalized = if (modelId == AiraConfigStore.MODEL_QWEN_3_5_2B) {
            AiraConfigStore.MODEL_QWEN_3_5_2B
        } else {
            AiraConfigStore.MODEL_GEMMA_3_1B
        }
        AiraConfigStore.setActiveLocalModel(context, normalized)
        // Release the inactive model from RAM cleanly to prevent Samsung mem-pressure kills
        if (normalized == AiraConfigStore.MODEL_QWEN_3_5_2B) {
            LocalGemmaEngine.release()
        } else {
            LocalQwenEngine.release()
        }
        return normalized
    }

    fun answerQuestionClean(
        context: Context,
        question: String,
        memorySummary: String,
        chatSummary: String,
    ): String = when (activeModelId(context)) {
        AiraConfigStore.MODEL_QWEN_3_5_2B ->
            LocalQwenEngine.answerQuestionClean(context, question, memorySummary, chatSummary)
        else ->
            LocalGemmaEngine.answerQuestionClean(context, question, memorySummary, chatSummary)
    }

    fun expandBriefContent(
        context: Context,
        channel: String,
        briefCommand: String,
        recipient: String = "",
    ): Pair<String, String> = when (activeModelId(context)) {
        AiraConfigStore.MODEL_QWEN_3_5_2B ->
            LocalQwenEngine.expandBriefContent(context, channel, briefCommand, recipient)
        else ->
            LocalGemmaEngine.expandBriefContent(context, channel, briefCommand, recipient)
    }

    fun planLocalStep(
        context: Context,
        command: String,
        currentPkg: String,
        compactUiTree: String,
        permittedAppsCsv: String,
        historySummary: String,
        memorySummary: String,
        chatSummary: String,
        confirmed: Boolean,
        stepIdx: Int,
    ): LocalGemmaDecision = when (activeModelId(context)) {
        AiraConfigStore.MODEL_QWEN_3_5_2B -> LocalQwenEngine.planLocalStep(
            context, command, currentPkg, compactUiTree, permittedAppsCsv,
            historySummary, memorySummary, chatSummary, confirmed, stepIdx,
        )
        else -> LocalGemmaEngine.planLocalStep(
            context, command, currentPkg, compactUiTree, permittedAppsCsv,
            historySummary, memorySummary, chatSummary, confirmed, stepIdx,
        )
    }

    fun releaseAll() {
        LocalGemmaEngine.release()
        LocalQwenEngine.release()
    }

    fun downloadModelFile(
        url: String,
        target: File,
        minBytes: Long,
        label: String,
        onProgress: (percent: Int, downloadedMb: Long, totalMb: Long) -> Unit,
    ): File {
        require(url.startsWith("https://") || url.startsWith("http://")) {
            "Enter a valid https:// download URL for $label."
        }
        val tmp = File(target.parentFile, "${target.name}.tmp")
        val dlClient = OkHttpClient.Builder()
            .connectTimeout(30, TimeUnit.SECONDS)
            .readTimeout(300, TimeUnit.SECONDS)
            .followRedirects(true)
            .build()

        val req = Request.Builder().url(url).build()
        dlClient.newCall(req).execute().use { resp ->
            if (!resp.isSuccessful) {
                throw IllegalStateException("Download failed with HTTP ${resp.code}")
            }
            val body = resp.body ?: throw IllegalStateException("Empty download body")
            val totalBytes = body.contentLength()
            var copied = 0L
            val buf = ByteArray(64 * 1024)
            var lastPct = -1

            body.byteStream().use { input ->
                FileOutputStream(tmp).use { output ->
                    while (true) {
                        val read = input.read(buf)
                        if (read <= 0) break
                        output.write(buf, 0, read)
                        copied += read
                        val pct = if (totalBytes > 0) ((copied * 100L) / totalBytes).toInt() else 0
                        if (pct != lastPct) {
                            lastPct = pct
                            onProgress(
                                pct.coerceIn(0, 100),
                                copied / (1024L * 1024L),
                                maxOf(0L, totalBytes / (1024L * 1024L)),
                            )
                        }
                    }
                }
            }
        }
        if (tmp.length() < minBytes) {
            tmp.delete()
            throw IllegalStateException("Downloaded file is too small to be a valid $label bundle.")
        }
        if (target.exists()) target.delete()
        if (!tmp.renameTo(target)) {
            throw IllegalStateException("Could not save downloaded $label file.")
        }
        return target
    }

    fun deleteFileAndTmp(target: File): Boolean {
        var ok = true
        val tmp = File(target.parentFile, "${target.name}.tmp")
        if (tmp.exists()) ok = tmp.delete() && ok
        if (target.exists()) ok = target.delete() && ok
        return ok && !target.exists()
    }

    fun hasLoopPattern(text: String): Boolean = REPEAT_LOOP_REGEX.containsMatchIn(text)

    fun hasBalancedJsonObject(text: String): Boolean {
        val start = text.indexOf('{')
        if (start < 0) return false
        var depth = 0
        var inString = false
        var escaped = false
        for (i in start until text.length) {
            val ch = text[i]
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
                    if (depth == 0) return true
                }
            }
        }
        return false
    }

    fun cleanPlainReply(raw: String, command: String): String {
        return raw.trim()
            .removePrefix("```json")
            .removePrefix("```")
            .removeSuffix("```")
            .replace(PLACEHOLDER_LINE_REGEX, "")
            .replace(Regex("^(?:AIRA|Assistant|Answer):\\s*", RegexOption.IGNORE_CASE), "")
            .replace("\n", " ")
            .trim()
            .take(360)
            .let { if (isEchoOf(it, command)) "" else it }
    }

    fun isEchoOf(reply: String, command: String): Boolean {
        val a = reply.lowercase().replace(Regex("[^a-z0-9]"), "")
        val b = command.lowercase().replace(Regex("[^a-z0-9]"), "")
        if (a.isEmpty() || b.isEmpty()) return false
        return a == b || (b.length >= 6 && (a.startsWith(b) && a.length - b.length <= 4))
    }

    fun parseExpandedContent(channel: String, raw: String, briefCommand: String): Pair<String, String> {
        val lines = raw.trim()
            .removePrefix("```")
            .removeSuffix("```")
            .trim()
            .lines()
            .map { it.replace(PLACEHOLDER_LINE_REGEX, "").trimEnd() }
            .filter { line ->
                val low = line.trim().lowercase()
                line.isNotBlank() && low != "sincerely," && low != "best regards,"
            }
        return if (channel == "email" && lines.isNotEmpty()) {
            val subjLine = lines.firstOrNull { it.lowercase().startsWith("subject:") }
            val subject = subjLine?.substringAfter(':')?.trim()?.ifBlank { "Update" } ?: "Update"
            val bodyLines = lines.filter { it != subjLine }
            val body = bodyLines.joinToString("\n").trim().ifBlank { cleanPlainReply(raw, briefCommand) }
            subject to body
        } else {
            "Message" to cleanPlainReply(raw, briefCommand)
        }
    }

    fun buildPlanBody(
        command: String,
        currentPkg: String,
        compactUiTree: String,
        permittedAppsCsv: String,
        historySummary: String,
        memorySummary: String,
        chatSummary: String,
        confirmed: Boolean,
        stepIdx: Int,
        uiLimit: Int,
        permLimit: Int,
        histLimit: Int,
        memLimit: Int,
        chatLimit: Int,
    ): String = buildString {
        append("You control an Android screen using UI_TREE ids. Output ONE tiny JSON object only.\n")
        append("Keys: {\"action\":\"tap|type|scroll|open_app|open_uri|confirm_required|done\",\"target_id\":int|null,\"text_input\":str|null,\"package_name\":str|null,\"submit\":bool,\"spoken_response\":str}\n")
        append("Rules: Use exact [id] from UI_TREE. NEVER return action=\"done\" until you actually tapped/typed to finish CMD. Keep spoken_response strictly about CMD.\n")
        append("Example tap Search button [4]: {\"action\":\"tap\",\"target_id\":4,\"spoken_response\":\"Tapping search.\"}\n")
        append("Example type 'ndd' into [7]: {\"action\":\"type\",\"target_id\":7,\"text_input\":\"ndd\",\"submit\":true,\"spoken_response\":\"Entering destination.\"}\n")
        if (permLimit > 0 && permittedAppsCsv.isNotBlank()) {
            append("APPS: ").append(permittedAppsCsv.take(permLimit)).append('\n')
        }
        if (memLimit > 0 && memorySummary.isNotBlank()) {
            append("MEM: ").append(memorySummary.take(memLimit)).append('\n')
        }
        if (chatLimit > 0 && chatSummary.isNotBlank()) {
            append("CHAT: ").append(chatSummary.take(chatLimit)).append('\n')
        }
        append("PKG: ").append(currentPkg.ifBlank { "none" })
        append(" | STEP: ").append(stepIdx)
        append(" | CONFIRMED: ").append(confirmed).append('\n')
        if (histLimit > 0 && historySummary.isNotBlank() && historySummary != "[]") {
            append("DONE_STEPS: ").append(historySummary.take(histLimit)).append('\n')
        }
        if (uiLimit > 0) {
            append("UI_TREE:\n").append(compactUiTree.ifBlank { "(empty)" }.take(uiLimit)).append('\n')
        }
        append("CMD: ").append(command).append('\n')
    }

    fun parseLocalJson(raw: String, command: String): LocalGemmaDecision {
        val trimmed = raw.trim()
            .removePrefix("```json")
            .removePrefix("```")
            .removeSuffix("```")
            .trim()
        val start = trimmed.indexOf('{')
        val end = trimmed.lastIndexOf('}')
        if (start < 0 || end <= start) {
            val looksBrokenJson = trimmed.startsWith("{") ||
                trimmed.contains("\"action\"") ||
                trimmed.contains("target_id") ||
                hasLoopPattern(trimmed)
            val fallbackText = trimmed.replace("\n", " ").trim().take(220)
            return if (!looksBrokenJson && fallbackText.isNotEmpty() && !isEchoOf(fallbackText, command)) {
                LocalGemmaDecision(
                    action = "done",
                    spokenResponse = fallbackText,
                    continueConversation = true,
                )
            } else {
                LocalGemmaDecision(
                    action = "done",
                    spokenResponse = "I see the screen, tell me which button or text you'd like me to interact with.",
                    continueConversation = true,
                )
            }
        }
        return try {
            val jsonSub = trimmed.substring(start, end + 1)
            val obj = JSONObject(jsonSub)
            val rawAction = obj.optString("action", "done").trim().lowercase()
            val action = when (rawAction) {
                "click", "press", "select" -> "tap"
                "input", "enter", "set_text", "write" -> "type"
                "swipe" -> "scroll"
                "open", "launch", "launch_app" -> "open_app"
                "open_url", "intent", "uri" -> "open_uri"
                "confirm", "ask_confirmation" -> "confirm_required"
                "reply", "respond", "answer", "chat", "speak", "complete" -> "done"
                else -> rawAction
            }
            val targetId = if (obj.isNull("target_id")) null else {
                val rawId = obj.optLong("target_id", -1L)
                if (rawId in 0..300) rawId.toInt() else null
            }
            val textInput = if (obj.isNull("text_input")) "" else obj.optString("text_input", "")
            val pkgName = if (obj.isNull("package_name")) "" else obj.optString("package_name", "")
            val dir = if (obj.isNull("direction")) "down" else obj.optString("direction", "down").ifBlank { "down" }
            val rawSpoken = if (obj.isNull("spoken_response")) "" else obj.optString("spoken_response", "")
            val spoken = if (action == "done" && (isEchoOf(rawSpoken, command) || rawSpoken.contains("{"))) "" else rawSpoken
            val promptTxt = if (obj.isNull("confirmation_prompt")) "" else obj.optString("confirmation_prompt", "")

            LocalGemmaDecision(
                action = action,
                targetId = targetId,
                textInput = textInput,
                packageName = pkgName,
                direction = dir,
                submit = obj.optBoolean("submit", false),
                spokenResponse = spoken,
                requiresConfirmation = obj.optBoolean("requires_confirmation", action == "confirm_required"),
                confirmationPrompt = promptTxt.ifBlank { spoken },
                continueConversation = obj.optBoolean("continue_conversation", true),
            )
        } catch (_: Exception) {
            LocalGemmaDecision(
                action = "done",
                spokenResponse = "I heard you. Please tell me the exact action or item on screen.",
                continueConversation = true,
            )
        }
    }
}
