package com.aira.agent

import android.content.Context
import android.util.Log
import com.google.mediapipe.tasks.genai.llminference.LlmInference
import com.google.mediapipe.tasks.genai.llminference.LlmInferenceSession
import com.google.mediapipe.tasks.genai.llminference.ProgressListener
import okhttp3.OkHttpClient
import okhttp3.Request
import org.json.JSONObject
import java.io.File
import java.io.FileOutputStream
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean

data class LocalGemmaDecision(
    val action: String,
    val targetId: Int? = null,
    val textInput: String = "",
    val packageName: String = "",
    val direction: String = "down",
    val submit: Boolean = false,
    val spokenResponse: String = "",
    val requiresConfirmation: Boolean = false,
    val confirmationPrompt: String = "",
    val continueConversation: Boolean = true,
)

/**
 * Fast, Memory-Safe On-Device Agent Brain backed by MediaPipe Gemma 3 1B (.task):
 *  - Compact 896-token KV window to eliminate Samsung mem-pressure-event kills.
 *  - Per-turn LlmInferenceSession (low temperature + topK) with streaming early-stop
 *    on balanced JSON `}` or token repetition (`777777...`) -> 1-3s latency instead of 30s loops.
 *  - GPU-preferred delegate with automatic CPU fallback.
 *  - Dedicated plain-text Q&A (`answerQuestionClean`) & Skydive expansion (`expandBriefContent`).
 */
object LocalGemmaEngine {

    private const val TAG = "AIRA_GEMMA"
    private const val MIN_MODEL_BYTES = 20_000_000L
    private const val MAX_CONTEXT_TOKENS = 896
    private const val SAFE_INPUT_TOKEN_BUDGET = 620
    private const val STREAM_TIMEOUT_SEC = 14L

    private val REPEAT_LOOP_REGEX = Regex("(.)\\1{6,}")
    private val PLACEHOLDER_LINE_REGEX = Regex("\\[[A-Za-z0-9 _.-]{2,32}]")

    private val lock = Any()
    private var llm: LlmInference? = null
    private var loadedPath: String = ""

    fun isModelReady(context: Context): Boolean {
        val f = File(AiraConfigStore.getGemmaModelPath(context))
        return f.exists() && f.isFile && f.length() >= MIN_MODEL_BYTES
    }

    fun getModelSizeMb(context: Context): Long {
        val f = File(AiraConfigStore.getGemmaModelPath(context))
        if (!f.exists()) return 0L
        return f.length() / (1024L * 1024L)
    }

    fun downloadModel(
        context: Context,
        url: String = AiraConfigStore.DEFAULT_GEMMA_URL,
        onProgress: (percent: Int, downloadedMb: Long, totalMb: Long) -> Unit,
    ): File {
        val cleanedUrl = url.trim().ifBlank { AiraConfigStore.DEFAULT_GEMMA_URL }
        require(cleanedUrl.startsWith("https://") || cleanedUrl.startsWith("http://")) {
            "Enter a valid https:// download URL for gemma3-1b-it-int4.task."
        }
        val target = AiraConfigStore.getDefaultGemmaModelFile(context)
        val tmp = File(target.parentFile, "${target.name}.tmp")
        val dlClient = OkHttpClient.Builder()
            .connectTimeout(30, TimeUnit.SECONDS)
            .readTimeout(240, TimeUnit.SECONDS)
            .followRedirects(true)
            .build()

        val req = Request.Builder().url(cleanedUrl).build()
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
        if (tmp.length() < MIN_MODEL_BYTES) {
            tmp.delete()
            throw IllegalStateException("Downloaded file is too small to be a Gemma 3 1B .task bundle.")
        }
        if (target.exists()) target.delete()
        if (!tmp.renameTo(target)) {
            throw IllegalStateException("Could not save downloaded model file.")
        }
        AiraConfigStore.setGemmaModelPath(context, target.absolutePath)
        synchronized(lock) {
            releaseLocked()
        }
        return target
    }

    /**
     * Plain-text conversational Q&A (no JSON overhead) so Gemma 3 1B answers cleanly without echoing questions.
     */
    fun answerQuestionClean(
        context: Context,
        question: String,
        memorySummary: String,
        chatSummary: String,
    ): String {
        if (!isModelReady(context)) {
            return "Download Gemma 3 1B Local in Setup to answer general questions offline."
        }
        val prompt = buildString {
            append("<start_of_turn>user\n")
            append("You are AIRA, a helpful voice assistant. Give a clear, direct, factual answer in 1 to 3 short sentences suitable for speaking aloud. Never repeat the question.\n")
            if (memorySummary.isNotBlank()) append("Context: ").append(memorySummary.take(140)).append('\n')
            if (chatSummary.isNotBlank()) append("Recent: ").append(chatSummary.take(140)).append('\n')
            append("Question: ").append(question.take(220)).append('\n')
            append("<end_of_turn>\n<start_of_turn>model\n")
        }
        val raw = runSessionBounded(
            context = context,
            expectJson = false,
            maxOutputChars = 420,
            temperature = 0.3f,
        ) { engine ->
            clampSimplePrompt(engine, prompt, question)
        }
        val cleaned = cleanPlainReply(raw, question)
        Log.i(TAG, "QA raw='${raw.take(120)}' -> clean='${cleaned.take(120)}'")
        if (cleaned.isNotBlank() && !isEchoOf(cleaned, question)) {
            return cleaned
        }
        val retryPrompt = "<start_of_turn>user\nExplain in 2 short clear sentences: ${question.take(160)}\n<end_of_turn>\n<start_of_turn>model\n"
        val raw2 = try {
            runSessionBounded(context, expectJson = false, maxOutputChars = 320, temperature = 0.35f) { engine ->
                clampSimplePrompt(engine, retryPrompt, question)
            }
        } catch (_: Throwable) {
            ""
        }
        val cleaned2 = cleanPlainReply(raw2, question)
        return if (cleaned2.isNotBlank() && !isEchoOf(cleaned2, question)) {
            cleaned2
        } else {
            "I heard your question. Could you rephrase it with a few more words?"
        }
    }

    /**
     * Skydive Content Expansion: expands brief user topics into complete ready-to-send messages.
     */
    fun expandBriefContent(
        context: Context,
        channel: String,
        briefCommand: String,
        recipient: String = "",
    ): Pair<String, String> {
        if (!isModelReady(context)) {
            return "Quick note" to briefCommand
        }
        val prompt = if (channel == "email") {
            buildString {
                append("<start_of_turn>user\n")
                append("Write a natural, polite email ready to send.\n")
                append("Format strictly:\nSubject: <short natural subject>\n<3 concise sentences>\n")
                append("Never write brackets like [Your Name] or placeholders. Sign off with 'Best regards,' only if needed.\n")
                if (recipient.isNotBlank()) append("Recipient: ").append(recipient).append('\n')
                append("Topic: ").append(briefCommand.take(220)).append('\n')
                append("<end_of_turn>\n<start_of_turn>model\n")
            }
        } else {
            buildString {
                append("<start_of_turn>user\n")
                append("Write one natural, friendly ready-to-send WhatsApp message (1 to 3 sentences, no bracket placeholders).\n")
                append("Topic: ").append(briefCommand.take(220)).append('\n')
                append("<end_of_turn>\n<start_of_turn>model\n")
            }
        }
        return try {
            val raw = runSessionBounded(
                context = context,
                expectJson = false,
                maxOutputChars = 560,
                temperature = 0.35f,
            ) { engine ->
                clampSimplePrompt(engine, prompt, briefCommand)
            }
            Log.i(TAG, "Expand ($channel) raw='${raw.take(160)}'")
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
            if (channel == "email" && lines.isNotEmpty()) {
                val subjLine = lines.firstOrNull { it.lowercase().startsWith("subject:") }
                val subject = subjLine?.substringAfter(':')?.trim()?.ifBlank { "Update" } ?: "Update"
                val bodyLines = lines.filter { it != subjLine }
                val body = bodyLines.joinToString("\n").trim().ifBlank { cleanPlainReply(raw, briefCommand) }
                subject to body
            } else {
                "Message" to cleanPlainReply(raw, briefCommand)
            }
        } catch (t: Throwable) {
            Log.w(TAG, "Expand failed: ${t.message}")
            "Update" to briefCommand
        }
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
    ): LocalGemmaDecision {
        if (!isModelReady(context)) {
            return LocalGemmaDecision(
                action = "fail",
                spokenResponse = "Gemma 3 1B local model is not downloaded yet. Open Settings to download it.",
                continueConversation = false,
            )
        }

        val raw = try {
            runSessionBounded(
                context = context,
                expectJson = true,
                maxOutputChars = 280,
                temperature = 0.15f,
            ) { engine ->
                buildBoundedPrompt(
                    engine = engine,
                    command = command,
                    currentPkg = currentPkg,
                    compactUiTree = compactUiTree,
                    permittedAppsCsv = permittedAppsCsv,
                    historySummary = historySummary,
                    memorySummary = memorySummary,
                    chatSummary = chatSummary,
                    confirmed = confirmed,
                    stepIdx = stepIdx,
                )
            }
        } catch (t: Throwable) {
            return LocalGemmaDecision(
                action = "fail",
                spokenResponse = "Local Gemma error: ${t.message ?: "inference failed"}",
                continueConversation = false,
            )
        }

        Log.i(TAG, "Plan step=$stepIdx pkg=$currentPkg raw='${raw.take(200)}'")
        val parsed = parseLocalJson(raw, command)
        if (parsed.action == "open_app" && parsed.packageName.isNotBlank() && parsed.packageName == currentPkg) {
            return LocalGemmaDecision(
                action = "done",
                spokenResponse = "App is open. Tell me what you'd like to do next on this screen.",
                continueConversation = true,
            )
        }
        return parsed
    }

    private fun ensureEngineLocked(context: Context): LlmInference {
        val modelPath = AiraConfigStore.getGemmaModelPath(context)
        if (llm == null || loadedPath != modelPath) {
            releaseLocked()
            val appCtx = context.applicationContext
            llm = try {
                val gpuOpts = LlmInference.LlmInferenceOptions.builder()
                    .setModelPath(modelPath)
                    .setMaxTokens(MAX_CONTEXT_TOKENS)
                    .setPreferredBackend(LlmInference.Backend.GPU)
                    .build()
                Log.i(TAG, "Initializing Gemma 3 1B with GPU backend (maxTokens=$MAX_CONTEXT_TOKENS)")
                LlmInference.createFromOptions(appCtx, gpuOpts)
            } catch (gpuErr: Throwable) {
                Log.w(TAG, "GPU backend unavailable (${gpuErr.message}); falling back to CPU")
                val cpuOpts = LlmInference.LlmInferenceOptions.builder()
                    .setModelPath(modelPath)
                    .setMaxTokens(MAX_CONTEXT_TOKENS)
                    .setPreferredBackend(LlmInference.Backend.CPU)
                    .build()
                LlmInference.createFromOptions(appCtx, cpuOpts)
            }
            loadedPath = modelPath
        }
        return llm!!
    }

    private fun runSessionBounded(
        context: Context,
        expectJson: Boolean,
        maxOutputChars: Int,
        temperature: Float,
        promptBuilder: (LlmInference) -> String,
    ): String {
        synchronized(lock) {
            val engine = ensureEngineLocked(context)
            val boundedPrompt = promptBuilder(engine)
            val tokenCount = try {
                engine.sizeInTokens(boundedPrompt)
            } catch (_: Throwable) {
                boundedPrompt.length / 3
            }
            if (tokenCount >= MAX_CONTEXT_TOKENS - 80) {
                throw IllegalStateException("Prompt too large ($tokenCount tokens) for local Gemma window.")
            }

            val sessionOpts = LlmInferenceSession.LlmInferenceSessionOptions.builder()
                .setTemperature(temperature)
                .setTopK(24)
                .setTopP(0.9f)
                .build()

            val session = LlmInferenceSession.createFromOptions(engine, sessionOpts)
            val sb = StringBuilder(256)
            val latch = CountDownLatch(1)
            val cancelled = AtomicBoolean(false)

            try {
                session.addQueryChunk(boundedPrompt)
                session.generateResponseAsync(
                    ProgressListener { partialResult, done ->
                        if (!partialResult.isNullOrEmpty() && !cancelled.get()) {
                            sb.append(partialResult)
                            val acc = sb.toString()

                            val hasLoop = REPEAT_LOOP_REGEX.containsMatchIn(acc)
                            val tooLong = acc.length >= maxOutputChars
                            val jsonComplete = expectJson && hasBalancedJsonObject(acc)

                            if (hasLoop || tooLong || jsonComplete) {
                                if (cancelled.compareAndSet(false, true)) {
                                    try {
                                        session.cancelGenerateResponseAsync()
                                    } catch (_: Throwable) {
                                    }
                                    latch.countDown()
                                }
                                return@ProgressListener
                            }
                        }
                        if (done) {
                            latch.countDown()
                        }
                    },
                )
                val finished = latch.await(STREAM_TIMEOUT_SEC, TimeUnit.SECONDS)
                if (!finished && cancelled.compareAndSet(false, true)) {
                    Log.w(TAG, "Gemma session timed out after ${STREAM_TIMEOUT_SEC}s; returning partial output")
                    try {
                        session.cancelGenerateResponseAsync()
                    } catch (_: Throwable) {
                    }
                }
                return sb.toString()
            } finally {
                try {
                    session.close()
                } catch (_: Throwable) {
                }
            }
        }
    }

    private fun hasBalancedJsonObject(text: String): Boolean {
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

    private fun buildBoundedPrompt(
        engine: LlmInference,
        command: String,
        currentPkg: String,
        compactUiTree: String,
        permittedAppsCsv: String,
        historySummary: String,
        memorySummary: String,
        chatSummary: String,
        confirmed: Boolean,
        stepIdx: Int,
    ): String {
        data class Budget(
            val uiLimit: Int,
            val permLimit: Int,
            val histLimit: Int,
            val memLimit: Int,
            val chatLimit: Int,
        )

        val stages = listOf(
            Budget(850, 300, 180, 120, 100),
            Budget(550, 220, 120, 0, 0),
            Budget(320, 160, 0, 0, 0),
            Budget(160, 100, 0, 0, 0),
        )

        fun render(b: Budget, cmdOverride: String = command.take(200)): String = buildString {
            append("<start_of_turn>user\n")
            append("You control an Android screen using UI_TREE ids. Output ONE tiny JSON object only.\n")
            append("Keys: {\"action\":\"tap|type|scroll|open_app|open_uri|confirm_required|done\",\"target_id\":int|null,\"text_input\":str|null,\"package_name\":str|null,\"submit\":bool,\"spoken_response\":str}\n")
            append("Example tap Search button [4]: {\"action\":\"tap\",\"target_id\":4,\"spoken_response\":\"Tapping search.\"}\n")
            append("Example type 'ndd' into [7]: {\"action\":\"type\",\"target_id\":7,\"text_input\":\"ndd\",\"submit\":true,\"spoken_response\":\"Entering destination.\"}\n")
            if (b.permLimit > 0 && permittedAppsCsv.isNotBlank()) {
                append("APPS: ").append(permittedAppsCsv.take(b.permLimit)).append('\n')
            }
            if (b.memLimit > 0 && memorySummary.isNotBlank()) {
                append("MEM: ").append(memorySummary.take(b.memLimit)).append('\n')
            }
            if (b.chatLimit > 0 && chatSummary.isNotBlank()) {
                append("CHAT: ").append(chatSummary.take(b.chatLimit)).append('\n')
            }
            append("PKG: ").append(currentPkg.ifBlank { "none" })
            append(" | STEP: ").append(stepIdx)
            append(" | CONFIRMED: ").append(confirmed).append('\n')
            if (b.histLimit > 0 && historySummary.isNotBlank() && historySummary != "[]") {
                append("DONE_STEPS: ").append(historySummary.take(b.histLimit)).append('\n')
            }
            if (b.uiLimit > 0) {
                append("UI_TREE:\n").append(compactUiTree.ifBlank { "(empty)" }.take(b.uiLimit)).append('\n')
            }
            append("CMD: ").append(cmdOverride).append('\n')
            append("<end_of_turn>\n<start_of_turn>model\n")
        }

        fun countTokens(p: String): Int = try {
            engine.sizeInTokens(p)
        } catch (_: Throwable) {
            (p.length / 3) + 32
        }

        for (stage in stages) {
            val candidate = render(stage)
            if (countTokens(candidate) <= SAFE_INPUT_TOKEN_BUDGET) {
                return candidate
            }
        }
        return render(Budget(0, 80, 0, 0, 0), command.take(100))
    }

    private fun clampSimplePrompt(engine: LlmInference, prompt: String, fallbackCmd: String): String {
        val tokens = try {
            engine.sizeInTokens(prompt)
        } catch (_: Throwable) {
            prompt.length / 3
        }
        return if (tokens <= SAFE_INPUT_TOKEN_BUDGET) {
            prompt
        } else {
            "<start_of_turn>user\nReply clearly in 2 short sentences: ${fallbackCmd.take(100)}\n<end_of_turn>\n<start_of_turn>model\n"
        }
    }

    private fun cleanPlainReply(raw: String, command: String): String {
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

    private fun isEchoOf(reply: String, command: String): Boolean {
        val a = reply.lowercase().replace(Regex("[^a-z0-9]"), "")
        val b = command.lowercase().replace(Regex("[^a-z0-9]"), "")
        if (a.isEmpty() || b.isEmpty()) return false
        return a == b || (b.length >= 6 && (a.startsWith(b) && a.length - b.length <= 4))
    }

    private fun parseLocalJson(raw: String, command: String): LocalGemmaDecision {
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
                REPEAT_LOOP_REGEX.containsMatchIn(trimmed)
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

    fun release() {
        synchronized(lock) {
            releaseLocked()
        }
    }

    private fun releaseLocked() {
        try {
            llm?.close()
        } catch (_: Throwable) {
        }
        llm = null
        loadedPath = ""
    }
}
