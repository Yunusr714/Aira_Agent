package com.aira.agent

import android.content.Context
import android.util.Log
import com.google.mediapipe.tasks.genai.llminference.LlmInference
import com.google.mediapipe.tasks.genai.llminference.LlmInferenceSession
import com.google.mediapipe.tasks.genai.llminference.ProgressListener
import java.io.File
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
 * Fast, Memory-Safe On-Device Gemma 3 1B Engine backed by MediaPipe GenAI (.task):
 *  - Compact 896-token KV window to avoid Samsung mem-pressure-event kills.
 *  - Per-turn LlmInferenceSession with early-stop on balanced JSON `}` or token loops.
 *  - Clean `deleteModel` freeing native weights & disk storage on demand.
 */
object LocalGemmaEngine {

    private const val TAG = "AIRA_GEMMA"
    private const val MIN_MODEL_BYTES = 20_000_000L
    private const val MAX_CONTEXT_TOKENS = 896
    private const val SAFE_INPUT_TOKEN_BUDGET = 620
    private const val STREAM_TIMEOUT_SEC = 14L

    private val lock = Any()
    private var llm: LlmInference? = null
    private var loadedPath: String = ""

    fun isEngineInitialized(): Boolean = synchronized(lock) { llm != null }

    fun warmUp(context: Context) {
        if (!isModelReady(context)) return
        synchronized(lock) {
            try {
                ensureEngineLocked(context)
            } catch (t: Throwable) {
                Log.w(TAG, "Gemma warmUp skipped: ${t.message}")
            }
        }
    }

    fun runTaskPrompt(
        context: Context,
        systemPrompt: String,
        userPrompt: String,
        expectJson: Boolean,
        maxOutputTokens: Int,
        maxOutputChars: Int,
        temperature: Float,
        timeoutSec: Long = STREAM_TIMEOUT_SEC,
        externalCancel: AtomicBoolean? = null,
    ): RawInferenceResult {
        if (!isModelReady(context)) {
            return RawInferenceResult(
                text = "",
                engineId = AiraConfigStore.MODEL_GEMMA_3_1B,
                error = "Gemma 3 1B model file is not downloaded.",
            )
        }
        val promptStart = System.currentTimeMillis()
        val fullPrompt = buildString {
            append("<start_of_turn>user\n")
            if (systemPrompt.isNotBlank()) {
                append(systemPrompt.trim()).append("\n\n")
            }
            append(userPrompt.trim())
            append("\n<end_of_turn>\n<start_of_turn>model\n")
        }
        val promptBuildMs = System.currentTimeMillis() - promptStart

        return synchronized(lock) {
            val initStart = System.currentTimeMillis()
            val wasLoaded = llm != null
            val engine = try {
                ensureEngineLocked(context)
            } catch (t: Throwable) {
                return@synchronized RawInferenceResult(
                    text = "",
                    engineId = AiraConfigStore.MODEL_GEMMA_3_1B,
                    error = "Gemma init failed: ${t.message}",
                )
            }
            val initMs = if (wasLoaded) 0L else (System.currentTimeMillis() - initStart)
            if (initMs > 0L) LatencyTracker.lastModelInitMs = initMs

            val tokenCount = try {
                engine.sizeInTokens(fullPrompt)
            } catch (_: Throwable) {
                fullPrompt.length / 3
            }
            if (tokenCount >= MAX_CONTEXT_TOKENS - 64) {
                return@synchronized RawInferenceResult(
                    text = "",
                    engineId = AiraConfigStore.MODEL_GEMMA_3_1B,
                    initTimeMs = initMs,
                    promptBuildMs = promptBuildMs,
                    promptTokens = tokenCount,
                    error = "Prompt too large ($tokenCount tokens) for local Gemma window.",
                )
            }

            val topK = if (expectJson) 16 else 32
            val sessionOpts = LlmInferenceSession.LlmInferenceSessionOptions.builder()
                .setTemperature(temperature)
                .setTopK(topK)
                .setTopP(if (expectJson) 0.85f else 0.9f)
                .build()

            val session = LlmInferenceSession.createFromOptions(engine, sessionOpts)
            val sb = StringBuilder(256)
            val latch = CountDownLatch(1)
            val cancelled = AtomicBoolean(false)
            val timedOut = AtomicBoolean(false)
            val infStart = System.currentTimeMillis()
            var ttftMs = 0L

            try {
                session.addQueryChunk(fullPrompt)
                session.generateResponseAsync(
                    ProgressListener { partialResult, done ->
                        if (externalCancel?.get() == true) {
                            if (cancelled.compareAndSet(false, true)) {
                                try {
                                    session.cancelGenerateResponseAsync()
                                } catch (_: Throwable) {
                                }
                                latch.countDown()
                            }
                            return@ProgressListener
                        }
                        if (!partialResult.isNullOrEmpty() && !cancelled.get()) {
                            if (ttftMs == 0L) {
                                ttftMs = System.currentTimeMillis() - infStart
                            }
                            sb.append(partialResult)
                            val acc = sb.toString()

                            val hasLoop = LocalLlmRouter.hasLoopPattern(acc)
                            val tooLong = acc.length >= maxOutputChars || (acc.length / 3) >= maxOutputTokens
                            val jsonComplete = expectJson && LocalLlmRouter.hasBalancedJsonObject(acc)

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
                val finished = latch.await(timeoutSec, TimeUnit.SECONDS)
                if (!finished && cancelled.compareAndSet(false, true)) {
                    timedOut.set(true)
                    try {
                        session.cancelGenerateResponseAsync()
                    } catch (_: Throwable) {
                    }
                }
                val totalInfMs = System.currentTimeMillis() - infStart
                val outText = sb.toString()
                val approxOutTokens = maxOf(0, (outText.length + 3) / 4)
                return@synchronized RawInferenceResult(
                    text = outText,
                    engineId = AiraConfigStore.MODEL_GEMMA_3_1B,
                    initTimeMs = initMs,
                    promptBuildMs = promptBuildMs,
                    promptTokens = tokenCount,
                    ttftMs = ttftMs,
                    inferenceTimeMs = totalInfMs,
                    outputChars = outText.length,
                    approxOutputTokens = approxOutTokens,
                    cancelled = externalCancel?.get() == true,
                    timedOut = timedOut.get(),
                )
            } finally {
                try {
                    session.close()
                } catch (_: Throwable) {
                }
            }
        }
    }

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
        val target = AiraConfigStore.getDefaultGemmaModelFile(context)
        val installed = LocalLlmRouter.downloadModelFile(
            url = cleanedUrl,
            target = target,
            minBytes = MIN_MODEL_BYTES,
            label = "gemma3-1b-it-int4.task",
            onProgress = onProgress,
        )
        AiraConfigStore.setGemmaModelPath(context, installed.absolutePath)
        synchronized(lock) {
            releaseLocked()
        }
        return installed
    }

    fun deleteModel(context: Context): Boolean {
        synchronized(lock) {
            releaseLocked()
        }
        val target = File(AiraConfigStore.getGemmaModelPath(context))
        val deleted = LocalLlmRouter.deleteFileAndTmp(target)
        AiraConfigStore.setGemmaModelPath(context, "")
        if (AiraConfigStore.getActiveLocalModel(context) == AiraConfigStore.MODEL_GEMMA_3_1B &&
            LocalQwenEngine.isModelReady(context)
        ) {
            AiraConfigStore.setActiveLocalModel(context, AiraConfigStore.MODEL_QWEN_3_5_2B)
        }
        return deleted
    }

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
        val cleaned = LocalLlmRouter.cleanPlainReply(raw, question)
        Log.i(TAG, "QA raw='${raw.take(120)}' -> clean='${cleaned.take(120)}'")
        if (cleaned.isNotBlank() && !LocalLlmRouter.isEchoOf(cleaned, question)) {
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
        val cleaned2 = LocalLlmRouter.cleanPlainReply(raw2, question)
        return if (cleaned2.isNotBlank() && !LocalLlmRouter.isEchoOf(cleaned2, question)) {
            cleaned2
        } else {
            "I heard your question. Could you rephrase it with a few more words?"
        }
    }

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
                append("Write a polite, ready-to-send email based on the topic below.\n")
                append("Return ONLY one JSON object with fields \"subject\" and \"body\".\n")
                append("Use real sentences only. Do not include placeholders, angle brackets, or square brackets. Do not invent dates or medical diagnoses.\n")
                if (recipient.isNotBlank()) append("Recipient: ").append(recipient).append('\n')
                append("Topic: ").append(briefCommand.take(220)).append('\n')
                append("<end_of_turn>\n<start_of_turn>model\n")
            }
        } else {
            buildString {
                append("<start_of_turn>user\n")
                append("Write one short, friendly WhatsApp message ready to send. Use real words only, no placeholders or brackets.\n")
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
            LocalLlmRouter.parseExpandedContent(channel, raw, briefCommand)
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
        val parsed = LocalLlmRouter.parseLocalJson(raw, command)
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

                            val hasLoop = LocalLlmRouter.hasLoopPattern(acc)
                            val tooLong = acc.length >= maxOutputChars
                            val jsonComplete = expectJson && LocalLlmRouter.hasBalancedJsonObject(acc)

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
            append(
                LocalLlmRouter.buildPlanBody(
                    command = cmdOverride,
                    currentPkg = currentPkg,
                    compactUiTree = compactUiTree,
                    permittedAppsCsv = permittedAppsCsv,
                    historySummary = historySummary,
                    memorySummary = memorySummary,
                    chatSummary = chatSummary,
                    confirmed = confirmed,
                    stepIdx = stepIdx,
                    uiLimit = b.uiLimit,
                    permLimit = b.permLimit,
                    histLimit = b.histLimit,
                    memLimit = b.memLimit,
                    chatLimit = b.chatLimit,
                ),
            )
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
