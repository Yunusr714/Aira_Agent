package com.aira.agent

import android.content.Context
import android.content.SharedPreferences
import java.io.File

/**
 * Persistent on-device configuration store shared across React Native,
 * AiraVoiceService, AiraAccessibilityService, and BootReceiver.
 */
object AiraConfigStore {
    private const val PREFS_NAME = "aira_runtime_prefs"
    private const val KEY_BACKEND_URL = "backend_url"
    private const val KEY_AUTH_TOKEN = "auth_token"
    private const val KEY_HYBRID_MODE = "hybrid_mode"
    private const val KEY_ASSISTANT_ON = "assistant_enabled"
    private const val KEY_PERMITTED_PACKAGES = "permitted_packages"
    private const val KEY_PICOVOICE_ACCESS_KEY = "picovoice_access_key"
    private const val KEY_WAKE_PNN_PATH = "wake_ppn_path"
    private const val KEY_WAKE_SENSITIVITY = "wake_sensitivity"
    private const val KEY_GEMMA_MODEL_PATH = "gemma_model_path"
    private const val KEY_NOISE_ENV = "noise_environment"

    const val DEFAULT_GEMMA_URL =
        "https://huggingface.co/aquhm/gemma3-1b-it-int4-litert/resolve/main/gemma3-1b-it-int4.task"
    const val DEFAULT_VOSK_URL =
        "https://huggingface.co/tech-guy-1991-A/vosk-model-small-en-us-0.15/resolve/main/vosk-model-small-en-us-0.15.zip"

    private fun prefs(context: Context): SharedPreferences =
        context.applicationContext.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)

    fun saveRuntimeConfig(
        context: Context,
        backendUrl: String,
        authToken: String,
        hybridMode: Boolean,
    ) {
        prefs(context).edit()
            .putString(KEY_BACKEND_URL, backendUrl.trimEnd('/'))
            .putString(KEY_AUTH_TOKEN, authToken)
            .putBoolean(KEY_HYBRID_MODE, hybridMode)
            .apply()
    }

    fun getBackendUrl(context: Context): String =
        prefs(context).getString(KEY_BACKEND_URL, "http://10.0.2.2:8000") ?: "http://10.0.2.2:8000"

    fun getAuthToken(context: Context): String =
        prefs(context).getString(KEY_AUTH_TOKEN, "") ?: ""

    fun isHybridMode(context: Context): Boolean =
        prefs(context).getBoolean(KEY_HYBRID_MODE, true)

    fun setAssistantEnabled(context: Context, enabled: Boolean) {
        prefs(context).edit().putBoolean(KEY_ASSISTANT_ON, enabled).apply()
    }

    fun isAssistantEnabled(context: Context): Boolean =
        prefs(context).getBoolean(KEY_ASSISTANT_ON, false)

    fun setPermittedPackages(context: Context, packages: Set<String>) {
        prefs(context).edit().putStringSet(KEY_PERMITTED_PACKAGES, packages).apply()
    }

    fun getPermittedPackages(context: Context): Set<String> =
        prefs(context).getStringSet(KEY_PERMITTED_PACKAGES, emptySet()) ?: emptySet()

    fun setPicovoiceAccessKey(context: Context, accessKey: String) {
        prefs(context).edit().putString(KEY_PICOVOICE_ACCESS_KEY, accessKey.trim()).apply()
    }

    fun getPicovoiceAccessKey(context: Context): String =
        prefs(context).getString(KEY_PICOVOICE_ACCESS_KEY, "") ?: ""

    fun setWakePpnPath(context: Context, path: String) {
        prefs(context).edit().putString(KEY_WAKE_PNN_PATH, path.trim()).apply()
    }

    fun getWakePpnPath(context: Context): String =
        prefs(context).getString(KEY_WAKE_PNN_PATH, "") ?: ""

    fun setWakeSensitivity(context: Context, sensitivity: Float) {
        prefs(context).edit().putFloat(KEY_WAKE_SENSITIVITY, sensitivity.coerceIn(0.1f, 0.95f)).apply()
    }

    fun getWakeSensitivity(context: Context): Float =
        prefs(context).getFloat(KEY_WAKE_SENSITIVITY, 0.65f)

    fun getDefaultGemmaModelFile(context: Context): File {
        val dir = File(context.applicationContext.filesDir, "models")
        if (!dir.exists()) dir.mkdirs()
        return File(dir, "gemma3-1b-it-int4.task")
    }

    fun setGemmaModelPath(context: Context, path: String) {
        prefs(context).edit().putString(KEY_GEMMA_MODEL_PATH, path.trim()).apply()
    }

    fun getGemmaModelPath(context: Context): String {
        val saved = prefs(context).getString(KEY_GEMMA_MODEL_PATH, "")?.trim().orEmpty()
        if (saved.isNotEmpty()) return saved
        return getDefaultGemmaModelFile(context).absolutePath
    }

    fun getVoskModelDir(context: Context): File {
        val dir = File(context.applicationContext.filesDir, "vosk-model")
        if (!dir.exists()) dir.mkdirs()
        return dir
    }

    fun setNoiseEnvironment(context: Context, env: String) {
        prefs(context).edit().putString(KEY_NOISE_ENV, env.trim().lowercase()).apply()
    }

    fun getNoiseEnvironment(context: Context): String =
        prefs(context).getString(KEY_NOISE_ENV, "balanced") ?: "balanced"
}
