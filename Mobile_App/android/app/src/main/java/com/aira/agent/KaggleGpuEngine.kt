package com.aira.agent

import android.content.Context
import android.util.Log
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import org.json.JSONArray
import org.json.JSONObject
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean

data class KaggleCheckResult(
    val ok: Boolean,
    val message: String,
    val availableModels: List<String> = emptyList(),
)

/**
 * Option 3: Kaggle Notebook GPU Engine (Ollama / OpenAI-compatible endpoint via ngrok / Cloudflare Tunnel).
 * Runs larger models (e.g., qwen2.5:14b or qwen2.5:7b) on Kaggle's free T4x2 GPU with 0 MB phone RAM.
 */
object KaggleGpuEngine {

    private const val TAG = "AIRA_KAGGLE"
    private val JSON_MEDIA = "application/json; charset=utf-8".toMediaType()

    private val client = OkHttpClient.Builder()
        .connectTimeout(15, TimeUnit.SECONDS)
        .readTimeout(60, TimeUnit.SECONDS)
        .writeTimeout(20, TimeUnit.SECONDS)
        .build()

    fun isModelReady(context: Context): Boolean {
        val url = AiraConfigStore.getKaggleBaseUrl(context)
        return url.startsWith("https://") || url.startsWith("http://")
    }

    fun isEngineInitialized(context: Context): Boolean = isModelReady(context)

    fun warmUp(@Suppress("UNUSED_PARAMETER") context: Context) {
        // Remote GPU engine requires zero local RAM warm-up
    }

    fun release() {
        // Nothing heavy held in local RAM
    }

    fun testConnection(rawUrl: String, model: String): KaggleCheckResult {
        val cleaned = normalizeBaseUrl(rawUrl)
        if (!cleaned.startsWith("https://") && !cleaned.startsWith("http://")) {
            return KaggleCheckResult(false, "URL must start with https:// or http://")
        }
        val root = if (cleaned.endsWith("/v1")) cleaned.removeSuffix("/v1") else cleaned

        // 1. Try OpenAI-compatible /v1/models first
        val modelsUrl = if (cleaned.endsWith("/v1")) "$cleaned/models" else "$cleaned/v1/models"
        try {
            val req = Request.Builder()
                .url(modelsUrl)
                .header("ngrok-skip-browser-warning", "true")
                .get()
                .build()
            client.newCall(req).execute().use { resp ->
                val body = resp.body?.string().orEmpty()
                if (resp.isSuccessful) {
                    val models = parseOpenAiModels(body)
                    return KaggleCheckResult(
                        ok = true,
                        message = if (models.isNotEmpty()) {
                            "Connected! Ready on Kaggle GPU (${models.joinToString(", ")})"
                        } else {
                            "Connected to Kaggle GPU ($model)"
                        },
                        availableModels = models,
                    )
                }
                if (resp.code == 404 && (body.contains("ngrok", true) || body.contains("<html", true))) {
                    return KaggleCheckResult(false, "Kaggle ngrok tunnel is offline. Re-run the notebook cell and paste the new URL.")
                }
            }
        } catch (_: Throwable) {
            // Fall through to Ollama /api/tags
        }

        // 2. Fallback to Ollama native /api/tags
        return try {
            val req = Request.Builder()
                .url("$root/api/tags")
                .header("ngrok-skip-browser-warning", "true")
                .get()
                .build()
            client.newCall(req).execute().use { resp ->
                val body = resp.body?.string().orEmpty()
                if (resp.isSuccessful) {
                    val models = parseOllamaTags(body)
                    KaggleCheckResult(
                        ok = true,
                        message = if (models.isNotEmpty()) {
                            "Connected to Ollama on Kaggle (${models.joinToString(", ")})"
                        } else {
                            "Connected to Kaggle Ollama ($model)"
                        },
                        availableModels = models,
                    )
                } else {
                    KaggleCheckResult(false, "Endpoint returned HTTP ${resp.code}")
                }
            }
        } catch (t: Throwable) {
            KaggleCheckResult(false, "Cannot reach Kaggle URL: ${t.message ?: "connection failed"}")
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
        timeoutSec: Long = 35L,
        externalCancel: AtomicBoolean? = null,
    ): RawInferenceResult {
        val baseUrl = normalizeBaseUrl(AiraConfigStore.getKaggleBaseUrl(context))
        val model = AiraConfigStore.getKaggleModel(context)
        if (!baseUrl.startsWith("https://") && !baseUrl.startsWith("http://")) {
            return RawInferenceResult(
                text = "",
                engineId = AiraConfigStore.MODEL_KAGGLE_GPU,
                error = "Kaggle GPU URL is not configured.",
            )
        }
        if (externalCancel?.get() == true) {
            return RawInferenceResult(text = "", engineId = AiraConfigStore.MODEL_KAGGLE_GPU, cancelled = true)
        }

        val promptStart = System.currentTimeMillis()
        val sysClean = systemPrompt.trim()
        val userClean = userPrompt.trim()
        val promptBuildMs = System.currentTimeMillis() - promptStart
        val approxPromptTokens = ((sysClean.length + userClean.length) + 3) / 4

        val callClient = client.newBuilder()
            .readTimeout(timeoutSec.coerceAtLeast(15L), TimeUnit.SECONDS)
            .build()

        val infStart = System.currentTimeMillis()
        val rootUrl = if (baseUrl.endsWith("/v1")) baseUrl.removeSuffix("/v1") else baseUrl

        // Prefer Ollama native /api/chat so num_ctx=8192 and keep_alive=-1 stay hot in Kaggle VRAM
        val useOllamaNative = baseUrl.endsWith("/v1") || baseUrl.contains("ngrok") || baseUrl.contains("trycloudflare")
        if (useOllamaNative) {
            try {
                val ollamaPayload = JSONObject().apply {
                    put("model", model)
                    put("stream", false)
                    put("keep_alive", -1)
                    if (expectJson) put("format", "json")
                    put(
                        "options",
                        JSONObject().apply {
                            put("temperature", temperature.toDouble())
                            put("num_predict", maxOutputTokens)
                            put("num_ctx", 8192)
                        },
                    )
                    put(
                        "messages",
                        JSONArray().apply {
                            if (sysClean.isNotBlank()) {
                                put(JSONObject().put("role", "system").put("content", sysClean))
                            }
                            put(JSONObject().put("role", "user").put("content", userClean))
                        },
                    )
                }
                val req = Request.Builder()
                    .url("$rootUrl/api/chat")
                    .header("ngrok-skip-browser-warning", "true")
                    .post(ollamaPayload.toString().toRequestBody(JSON_MEDIA))
                    .build()

                callClient.newCall(req).execute().use { resp ->
                    val bodyStr = resp.body?.string().orEmpty()
                    if (resp.isSuccessful) {
                        val content = JSONObject(bodyStr)
                            .optJSONObject("message")
                            ?.optString("content", "")
                            .orEmpty()
                            .take(maxOutputChars)
                        val infMs = System.currentTimeMillis() - infStart
                        return RawInferenceResult(
                            text = content,
                            engineId = AiraConfigStore.MODEL_KAGGLE_GPU,
                            initTimeMs = 0L,
                            promptBuildMs = promptBuildMs,
                            promptTokens = approxPromptTokens,
                            ttftMs = infMs,
                            inferenceTimeMs = infMs,
                            outputChars = content.length,
                            approxOutputTokens = maxOf(0, (content.length + 3) / 4),
                        )
                    }
                    if (resp.code != 404) {
                        return RawInferenceResult(
                            text = "",
                            engineId = AiraConfigStore.MODEL_KAGGLE_GPU,
                            inferenceTimeMs = System.currentTimeMillis() - infStart,
                            error = "Kaggle Ollama HTTP ${resp.code}",
                        )
                    }
                }
            } catch (t: Throwable) {
                Log.w(TAG, "Ollama /api/chat failed (${t.message}); trying OpenAI /chat/completions")
            }
        }

        // OpenAI-compatible fallback (/v1/chat/completions)
        val chatUrl = if (baseUrl.endsWith("/v1")) "$baseUrl/chat/completions" else "$baseUrl/v1/chat/completions"
        val oaPayload = JSONObject().apply {
            put("model", model)
            put("temperature", temperature.toDouble())
            put("max_tokens", maxOutputTokens)
            if (expectJson) {
                put("response_format", JSONObject().put("type", "json_object"))
            }
            put(
                "messages",
                JSONArray().apply {
                    if (sysClean.isNotBlank()) {
                        put(JSONObject().put("role", "system").put("content", sysClean))
                    }
                    put(JSONObject().put("role", "user").put("content", userClean))
                },
            )
        }
        return try {
            val req = Request.Builder()
                .url(chatUrl)
                .header("Authorization", "Bearer ollama")
                .header("ngrok-skip-browser-warning", "true")
                .post(oaPayload.toString().toRequestBody(JSON_MEDIA))
                .build()
            callClient.newCall(req).execute().use { resp ->
                val bodyStr = resp.body?.string().orEmpty()
                val infMs = System.currentTimeMillis() - infStart
                if (!resp.isSuccessful) {
                    return RawInferenceResult(
                        text = "",
                        engineId = AiraConfigStore.MODEL_KAGGLE_GPU,
                        inferenceTimeMs = infMs,
                        error = "Kaggle GPU HTTP ${resp.code}: ${bodyStr.take(120)}",
                    )
                }
                val content = JSONObject(bodyStr)
                    .optJSONArray("choices")
                    ?.optJSONObject(0)
                    ?.optJSONObject("message")
                    ?.optString("content", "")
                    .orEmpty()
                    .take(maxOutputChars)
                RawInferenceResult(
                    text = content,
                    engineId = AiraConfigStore.MODEL_KAGGLE_GPU,
                    initTimeMs = 0L,
                    promptBuildMs = promptBuildMs,
                    promptTokens = approxPromptTokens,
                    ttftMs = infMs,
                    inferenceTimeMs = infMs,
                    outputChars = content.length,
                    approxOutputTokens = maxOf(0, (content.length + 3) / 4),
                )
            }
        } catch (t: Throwable) {
            RawInferenceResult(
                text = "",
                engineId = AiraConfigStore.MODEL_KAGGLE_GPU,
                inferenceTimeMs = System.currentTimeMillis() - infStart,
                error = "Kaggle GPU unreachable: ${t.message}",
            )
        }
    }

    fun answerQuestionClean(
        context: Context,
        question: String,
        memorySummary: String,
        chatSummary: String,
    ): String {
        val sys = "You are AIRA, a concise, helpful voice assistant. Give a clear, direct answer in 1 to 3 short spoken sentences. Never repeat the question."
        val usr = buildString {
            if (memorySummary.isNotBlank()) append("Context: ").append(memorySummary.take(240)).append('\n')
            if (chatSummary.isNotBlank()) append("Recent: ").append(chatSummary.take(240)).append('\n')
            append("Question: ").append(question.take(400))
        }
        val res = runTaskPrompt(
            context = context,
            systemPrompt = sys,
            userPrompt = usr,
            expectJson = false,
            maxOutputTokens = 200,
            maxOutputChars = 520,
            temperature = 0.25f,
        )
        if (res.error.isNotBlank()) {
            return "Kaggle GPU error: ${res.error}"
        }
        val cleaned = LocalLlmRouter.cleanPlainReply(res.text, question)
        return cleaned.ifBlank { "I couldn't get a clear answer from Kaggle GPU. Please check your notebook tunnel." }
    }

    fun expandBriefContent(
        context: Context,
        channel: String,
        briefCommand: String,
        recipient: String = "",
    ): Pair<String, String> {
        val sys = if (channel == "email") {
            "Write a polite, ready-to-send email. Reply ONLY with JSON having keys \"subject\" and \"body\". Use real sentences separated by \\n\\n. No placeholders or brackets."
        } else {
            "Write one short friendly WhatsApp message ready to send. No placeholders or brackets."
        }
        val usr = buildString {
            if (recipient.isNotBlank()) append("Recipient: ").append(recipient).append('\n')
            append("Request: ").append(briefCommand.take(320))
        }
        val res = runTaskPrompt(
            context = context,
            systemPrompt = sys,
            userPrompt = usr,
            expectJson = channel == "email",
            maxOutputTokens = 240,
            maxOutputChars = 700,
            temperature = 0.35f,
        )
        if (channel == "email") {
            val (email, _) = LlmOutputValidator.parseAndValidateEmail(res.text, briefCommand)
            if (email != null) return email.subject to email.body
        }
        return LocalLlmRouter.parseExpandedContent(channel, res.text, briefCommand)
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
        val userPrompt = LocalLlmRouter.buildPlanBody(
            command = command.take(320),
            currentPkg = currentPkg,
            compactUiTree = compactUiTree,
            permittedAppsCsv = permittedAppsCsv,
            historySummary = historySummary,
            memorySummary = memorySummary,
            chatSummary = chatSummary,
            confirmed = confirmed,
            stepIdx = stepIdx,
            uiLimit = 2400,
            permLimit = 600,
            histLimit = 400,
            memLimit = 200,
            chatLimit = 200,
        )
        val res = runTaskPrompt(
            context = context,
            systemPrompt = "You are AIRA controlling an Android screen. Reply ONLY with one valid JSON object.",
            userPrompt = userPrompt,
            expectJson = true,
            maxOutputTokens = 180,
            maxOutputChars = 480,
            temperature = 0.1f,
        )
        if (res.error.isNotBlank()) {
            return LocalGemmaDecision(
                action = "fail",
                spokenResponse = "Kaggle GPU error: ${res.error}",
                continueConversation = false,
            )
        }
        val parsed = LocalLlmRouter.parseLocalJson(res.text, command)
        if (parsed.action == "open_app" && parsed.packageName.isNotBlank() && parsed.packageName == currentPkg) {
            return LocalGemmaDecision(
                action = "done",
                spokenResponse = "App is open. What would you like to do next on this screen?",
                continueConversation = true,
            )
        }
        return parsed
    }

    private fun normalizeBaseUrl(raw: String): String =
        raw.trim().trimEnd('/')

    private fun parseOpenAiModels(json: String): List<String> {
        return try {
            val arr = JSONObject(json).optJSONArray("data") ?: return emptyList()
            buildList {
                for (i in 0 until arr.length()) {
                    val id = arr.optJSONObject(i)?.optString("id").orEmpty()
                    if (id.isNotBlank()) add(id)
                }
            }
        } catch (_: Throwable) {
            emptyList()
        }
    }

    private fun parseOllamaTags(json: String): List<String> {
        return try {
            val arr = JSONObject(json).optJSONArray("models") ?: return emptyList()
            buildList {
                for (i in 0 until arr.length()) {
                    val name = arr.optJSONObject(i)?.optString("name").orEmpty()
                    if (name.isNotBlank()) add(name)
                }
            }
        } catch (_: Throwable) {
            emptyList()
        }
    }
}

