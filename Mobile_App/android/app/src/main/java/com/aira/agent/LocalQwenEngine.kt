package com.aira.agent

import android.content.Context
import android.util.Log
import com.google.ai.edge.litertlm.Backend
import com.google.ai.edge.litertlm.Content
import com.google.ai.edge.litertlm.Contents
import com.google.ai.edge.litertlm.ConversationConfig
import com.google.ai.edge.litertlm.Engine
import com.google.ai.edge.litertlm.EngineConfig
import com.google.ai.edge.litertlm.Message
import com.google.ai.edge.litertlm.MessageCallback
import com.google.ai.edge.litertlm.SamplerConfig
import com.google.ai.edge.litertlm.ThinkingConfig
import java.io.File
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean

/**
 * On-Device Qwen 3.5 2B Engine powered by Google LiteRT-LM (`litertlm-android:0.19.1`):
 *  - Loads official `Qwen3.5-2B_int8.litertlm` cleanly with CPU-first (recommended for 8GB Android) -> GPU fallback.
 *  - Uses `ThinkingConfig(enableThinking = false)` + `SamplerConfig` + early-stop on JSON `}`
 *    for crisp mobile agent execution & Skydive content expansion.
 */
object LocalQwenEngine {

    private const val TAG = "AIRA_QWEN"
    private const val MIN_MODEL_BYTES = 100_000_000L
    private const val MAX_CONTEXT_TOKENS = 1024
    private const val STREAM_TIMEOUT_SEC = 30L

    private val lock = Any()
    private var engine: Engine? = null
    private var loadedPath: String = ""

    fun isEngineInitialized(): Boolean = synchronized(lock) {
        val e = engine
        e != null && e.isInitialized()
    }

    fun warmUp(context: Context) {
        if (!isModelReady(context)) return
        synchronized(lock) {
            try {
                ensureEngineLocked(context)
            } catch (t: Throwable) {
                Log.w(TAG, "Qwen warmUp skipped: ${t.message}")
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
        temperature: Double,
        timeoutSec: Long = STREAM_TIMEOUT_SEC,
        externalCancel: AtomicBoolean? = null,
    ): RawInferenceResult {
        if (!isModelReady(context)) {
            return RawInferenceResult(
                text = "",
                engineId = AiraConfigStore.MODEL_QWEN_3_5_2B,
                error = "Qwen 3.5 2B model file is not downloaded.",
            )
        }
        val promptBuildStart = System.currentTimeMillis()
        val sysClean = systemPrompt.trim()
        val userClean = userPrompt.trim()
        val promptBuildMs = System.currentTimeMillis() - promptBuildStart
        val approxPromptTokens = ((sysClean.length + userClean.length) + 3) / 4

        return synchronized(lock) {
            val initStart = System.currentTimeMillis()
            val wasLoaded = isEngineInitialized()
            val eng = try {
                ensureEngineLocked(context)
            } catch (t: Throwable) {
                return@synchronized RawInferenceResult(
                    text = "",
                    engineId = AiraConfigStore.MODEL_QWEN_3_5_2B,
                    error = "Qwen LiteRT-LM init failed: ${t.message}",
                )
            }
            val initMs = if (wasLoaded) 0L else (System.currentTimeMillis() - initStart)
            if (initMs > 0L) LatencyTracker.lastModelInitMs = initMs

            val topK = if (expectJson) 16 else 32
            val convConfig = ConversationConfig(
                systemInstruction = Contents.of(sysClean),
                samplerConfig = SamplerConfig(topK, if (expectJson) 0.85 else 0.9, temperature, 42),
                maxOutputToken = maxOutputTokens,
                thinkingConfig = ThinkingConfig(false),
            )
            val conv = eng.createConversation(convConfig)
            val sb = StringBuilder(256)
            val latch = CountDownLatch(1)
            val cancelled = AtomicBoolean(false)
            val timedOut = AtomicBoolean(false)
            val infStart = System.currentTimeMillis()
            var ttftMs = 0L
            var errMsg = ""

            try {
                conv.sendMessageAsync(
                    userClean,
                    object : MessageCallback {
                        override fun onMessage(message: Message) {
                            if (externalCancel?.get() == true) {
                                if (cancelled.compareAndSet(false, true)) {
                                    try {
                                        conv.cancelProcess()
                                    } catch (_: Throwable) {
                                    }
                                    latch.countDown()
                                }
                                return
                            }
                            if (cancelled.get()) return
                            // Only extract Content.Text items; NEVER fall back to message.toString()
                            val chunk = message.contents.contents
                                .filterIsInstance<Content.Text>()
                                .joinToString("") { it.text }
                            if (chunk.isNotEmpty()) {
                                if (ttftMs == 0L) {
                                    ttftMs = System.currentTimeMillis() - infStart
                                }
                                val current = sb.toString()
                                // Handle both incremental token chunks AND cumulative message snapshots safely
                                if (current.isNotEmpty() && chunk.startsWith(current) && chunk.length > current.length) {
                                    sb.setLength(0)
                                    sb.append(chunk)
                                } else {
                                    sb.append(chunk)
                                }
                                val acc = sb.toString()
                                val hasLoop = LocalLlmRouter.hasLoopPattern(acc)
                                val tooLong = acc.length >= maxOutputChars
                                val jsonDone = expectJson && LocalLlmRouter.hasBalancedJsonObject(acc)
                                if (hasLoop || tooLong || jsonDone) {
                                    if (cancelled.compareAndSet(false, true)) {
                                        try {
                                            conv.cancelProcess()
                                        } catch (_: Throwable) {
                                        }
                                        latch.countDown()
                                    }
                                }
                            }
                        }

                        override fun onDone() {
                            latch.countDown()
                        }

                        override fun onError(throwable: Throwable) {
                            errMsg = throwable.message.orEmpty()
                            Log.w(TAG, "LiteRT-LM stream error: $errMsg")
                            latch.countDown()
                        }
                    },
                )
                val finished = latch.await(timeoutSec, TimeUnit.SECONDS)
                if (!finished && cancelled.compareAndSet(false, true)) {
                    timedOut.set(true)
                    Log.w(TAG, "LiteRT-LM timed out after ${timeoutSec}s")
                    try {
                        conv.cancelProcess()
                    } catch (_: Throwable) {
                    }
                }
                val totalInfMs = System.currentTimeMillis() - infStart
                val outText = sb.toString()
                return@synchronized RawInferenceResult(
                    text = outText,
                    engineId = AiraConfigStore.MODEL_QWEN_3_5_2B,
                    initTimeMs = initMs,
                    promptBuildMs = promptBuildMs,
                    promptTokens = approxPromptTokens,
                    ttftMs = ttftMs,
                    inferenceTimeMs = totalInfMs,
                    outputChars = outText.length,
                    approxOutputTokens = maxOf(0, (outText.length + 3) / 4),
                    cancelled = externalCancel?.get() == true,
                    timedOut = timedOut.get(),
                    error = errMsg,
                )
            } finally {
                try {
                    conv.close()
                } catch (_: Throwable) {
                }
            }
        }
    }

    fun isModelReady(context: Context): Boolean {
        // Remove legacy qwen35_2b_q4.litertlm if present since it lacks prefill signatures
        val legacy = File(File(context.applicationContext.filesDir, "models"), "qwen35_2b_q4.litertlm")
        if (legacy.exists()) {
            LocalLlmRouter.deleteFileAndTmp(legacy)
        }
        val f = File(AiraConfigStore.getQwenModelPath(context))
        return f.exists() && f.isFile && f.length() >= MIN_MODEL_BYTES
    }

    fun getModelSizeMb(context: Context): Long {
        val f = File(AiraConfigStore.getQwenModelPath(context))
        if (!f.exists()) return 0L
        return f.length() / (1024L * 1024L)
    }

    fun downloadModel(
        context: Context,
        url: String = AiraConfigStore.DEFAULT_QWEN_URL,
        onProgress: (percent: Int, downloadedMb: Long, totalMb: Long) -> Unit,
    ): File {
        val cleanedUrl = url.trim().ifBlank { AiraConfigStore.DEFAULT_QWEN_URL }
        val target = AiraConfigStore.getDefaultQwenModelFile(context)
        val installed = LocalLlmRouter.downloadModelFile(
            url = cleanedUrl,
            target = target,
            minBytes = MIN_MODEL_BYTES,
            label = "Qwen 3.5 2B (.litertlm)",
            onProgress = onProgress,
        )
        AiraConfigStore.setQwenModelPath(context, installed.absolutePath)
        synchronized(lock) {
            releaseLocked()
        }
        return installed
    }

    fun deleteModel(context: Context): Boolean {
        synchronized(lock) {
            releaseLocked()
        }
        val target = File(AiraConfigStore.getQwenModelPath(context))
        val deleted = LocalLlmRouter.deleteFileAndTmp(target)
        AiraConfigStore.setQwenModelPath(context, "")
        if (AiraConfigStore.getActiveLocalModel(context) == AiraConfigStore.MODEL_QWEN_3_5_2B &&
            LocalGemmaEngine.isModelReady(context)
        ) {
            AiraConfigStore.setActiveLocalModel(context, AiraConfigStore.MODEL_GEMMA_3_1B)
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
            return "Download Qwen 3.5 2B in Setup to answer questions offline."
        }
        val sysPrompt = "You are AIRA, a helpful voice assistant. Give a clear, direct answer in 1 to 3 short spoken sentences. Never repeat the question."
        val userPrompt = buildString {
            if (memorySummary.isNotBlank()) append("Context: ").append(memorySummary.take(140)).append('\n')
            if (chatSummary.isNotBlank()) append("Recent: ").append(chatSummary.take(140)).append('\n')
            append("Question: ").append(question.take(260))
        }
        val raw = runConversation(
            context = context,
            systemPrompt = sysPrompt,
            userPrompt = userPrompt,
            expectJson = false,
            maxOutputTokens = 160,
            maxOutputChars = 420,
            temperature = 0.25,
        )
        val cleaned = LocalLlmRouter.cleanPlainReply(raw, question)
        Log.i(TAG, "Qwen QA raw='${raw.take(120)}' -> clean='${cleaned.take(120)}'")
        return if (cleaned.isNotBlank() && !LocalLlmRouter.isEchoOf(cleaned, question)) {
            cleaned
        } else {
            "I heard your question. Could you rephrase it with a few more details?"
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
        val sysPrompt = if (channel == "email") {
            "Write a polite, ready-to-send email based on the topic. Reply ONLY with a JSON object having keys \"subject\" and \"body\". Use real sentences only. Do not output placeholders, angle brackets, or square brackets. Do not invent dates or medical conditions."
        } else {
            "Write one short, friendly WhatsApp message ready to send. Use real words only with no placeholders or brackets."
        }
        val userPrompt = buildString {
            if (recipient.isNotBlank()) append("Recipient: ").append(recipient).append('\n')
            append("Topic: ").append(briefCommand.take(240))
        }
        return try {
            val raw = runConversation(
                context = context,
                systemPrompt = sysPrompt,
                userPrompt = userPrompt,
                expectJson = false,
                maxOutputTokens = 220,
                maxOutputChars = 560,
                temperature = 0.3,
            )
            Log.i(TAG, "Qwen Expand ($channel) raw='${raw.take(160)}'")
            LocalLlmRouter.parseExpandedContent(channel, raw, briefCommand)
        } catch (t: Throwable) {
            Log.w(TAG, "Qwen expand failed: ${t.message}")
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
                spokenResponse = "Qwen 3.5 2B model is not downloaded yet. Open Settings to download it.",
                continueConversation = false,
            )
        }

        val userPrompt = LocalLlmRouter.buildPlanBody(
            command = command.take(220),
            currentPkg = currentPkg,
            compactUiTree = compactUiTree,
            permittedAppsCsv = permittedAppsCsv,
            historySummary = historySummary,
            memorySummary = memorySummary,
            chatSummary = chatSummary,
            confirmed = confirmed,
            stepIdx = stepIdx,
            uiLimit = 950,
            permLimit = 320,
            histLimit = 200,
            memLimit = 120,
            chatLimit = 120,
        )

        val raw = try {
            runConversation(
                context = context,
                systemPrompt = "Output ONE valid JSON object matching the schema to control Android.",
                userPrompt = userPrompt,
                expectJson = true,
                maxOutputTokens = 140,
                maxOutputChars = 280,
                temperature = 0.15,
            )
        } catch (t: Throwable) {
            return LocalGemmaDecision(
                action = "fail",
                spokenResponse = "Local Qwen LiteRT-LM error: ${t.message ?: "inference failed"}",
                continueConversation = false,
            )
        }

        Log.i(TAG, "Qwen Plan step=$stepIdx pkg=$currentPkg raw='${raw.take(200)}'")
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

    private fun ensureEngineLocked(context: Context): Engine {
        val modelPath = AiraConfigStore.getQwenModelPath(context)
        val existing = engine
        if (existing != null && existing.isInitialized() && loadedPath == modelPath) {
            return existing
        }
        releaseLocked()
        val cacheDir = File(modelPath).parentFile?.absolutePath
        val initializedEngine = try {
            val cpuCfg = EngineConfig(
                modelPath = modelPath,
                backend = Backend.CPU(),
                maxNumTokens = MAX_CONTEXT_TOKENS,
                cacheDir = cacheDir,
            )
            Log.i(TAG, "Initializing Qwen 3.5 2B via LiteRT-LM CPU (maxTokens=$MAX_CONTEXT_TOKENS)")
            Engine(cpuCfg).apply { initialize() }
        } catch (cpuErr: Throwable) {
            Log.w(TAG, "LiteRT-LM CPU init failed (${cpuErr.message}); falling back to GPU")
            try {
                val gpuCfg = EngineConfig(
                    modelPath = modelPath,
                    backend = Backend.GPU(),
                    maxNumTokens = MAX_CONTEXT_TOKENS,
                    cacheDir = cacheDir,
                )
                Engine(gpuCfg).apply { initialize() }
            } catch (gpuErr: Throwable) {
                Log.e(TAG, "LiteRT-LM GPU fallback also failed (${gpuErr.message})", gpuErr)
                throw gpuErr
            }
        }
        engine = initializedEngine
        loadedPath = modelPath
        return initializedEngine
    }

    private fun runConversation(
        context: Context,
        systemPrompt: String,
        userPrompt: String,
        expectJson: Boolean,
        maxOutputTokens: Int,
        maxOutputChars: Int,
        temperature: Double,
    ): String {
        synchronized(lock) {
            val eng = ensureEngineLocked(context)
            val convConfig = ConversationConfig(
                systemInstruction = Contents.of(systemPrompt),
                samplerConfig = SamplerConfig(24, 0.9, temperature, 42),
                maxOutputToken = maxOutputTokens,
                thinkingConfig = ThinkingConfig(false),
            )
            val conv = eng.createConversation(convConfig)
            val sb = StringBuilder(256)
            val latch = CountDownLatch(1)
            val cancelled = AtomicBoolean(false)

            try {
                conv.sendMessageAsync(
                    userPrompt,
                    object : MessageCallback {
                        override fun onMessage(message: Message) {
                            if (cancelled.get()) return
                            val chunk = message.contents.contents
                                .filterIsInstance<Content.Text>()
                                .joinToString("") { it.text }
                            if (chunk.isNotEmpty()) {
                                val current = sb.toString()
                                if (current.isNotEmpty() && chunk.startsWith(current) && chunk.length > current.length) {
                                    sb.setLength(0)
                                    sb.append(chunk)
                                } else {
                                    sb.append(chunk)
                                }
                                val acc = sb.toString()
                                val hasLoop = LocalLlmRouter.hasLoopPattern(acc)
                                val tooLong = acc.length >= maxOutputChars
                                val jsonDone = expectJson && LocalLlmRouter.hasBalancedJsonObject(acc)
                                if (hasLoop || tooLong || jsonDone) {
                                    if (cancelled.compareAndSet(false, true)) {
                                        try {
                                            conv.cancelProcess()
                                        } catch (_: Throwable) {
                                        }
                                        latch.countDown()
                                    }
                                }
                            }
                        }

                        override fun onDone() {
                            latch.countDown()
                        }

                        override fun onError(throwable: Throwable) {
                            Log.w(TAG, "LiteRT-LM stream error: ${throwable.message}")
                            latch.countDown()
                        }
                    },
                )
                val finished = latch.await(STREAM_TIMEOUT_SEC, TimeUnit.SECONDS)
                if (!finished && cancelled.compareAndSet(false, true)) {
                    Log.w(TAG, "LiteRT-LM timed out after ${STREAM_TIMEOUT_SEC}s")
                    try {
                        conv.cancelProcess()
                    } catch (_: Throwable) {
                    }
                }
                return sb.toString()
            } finally {
                try {
                    conv.close()
                } catch (_: Throwable) {
                }
            }
        }
    }

    fun release() {
        synchronized(lock) {
            releaseLocked()
        }
    }

    private fun releaseLocked() {
        try {
            val e = engine
            if (e != null && e.isInitialized()) {
                e.close()
            }
        } catch (_: Throwable) {
        }
        engine = null
        loadedPath = ""
    }
}
