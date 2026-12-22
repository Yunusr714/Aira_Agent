package com.aira.agent

import android.content.ComponentName
import android.content.Context
import android.content.Intent
import android.content.pm.ApplicationInfo
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.drawable.BitmapDrawable
import android.graphics.drawable.Drawable
import android.net.Uri
import android.os.Build
import android.os.PowerManager
import android.provider.Settings
import android.util.Base64
import com.facebook.react.bridge.Arguments
import com.facebook.react.bridge.Promise
import com.facebook.react.bridge.ReactApplicationContext
import com.facebook.react.bridge.ReactContextBaseJavaModule
import com.facebook.react.bridge.ReactMethod
import com.facebook.react.bridge.ReadableArray
import com.facebook.react.modules.core.DeviceEventManagerModule
import java.io.ByteArrayOutputStream

/**
 * React Native bridge exposing AIRA's background voice service, installed app scanner
 * with icons, Accessibility/Overlay/Battery permissions, and runtime config sync.
 */
class AiraNativeModule(private val reactContext: ReactApplicationContext) :
    ReactContextBaseJavaModule(reactContext) {

    init {
        AiraVoiceService.statusListener = { running, state, message, lastCmd, confirmPrompt ->
            emitStatusEvent(running, state, message, lastCmd, confirmPrompt)
        }
        AiraVoiceService.chatListener = { type, text, metaJson ->
            emitChatEvent(type, text, metaJson)
        }
    }

    private fun emitChatEvent(type: String, text: String, metaJson: String?) {
        try {
            val payload = Arguments.createMap().apply {
                putString("type", type)
                putString("text", text)
                putString("metaJson", metaJson)
                putDouble("timestamp", System.currentTimeMillis().toDouble())
            }
            if (reactContext.hasActiveReactInstance()) {
                reactContext
                    .getJSModule(DeviceEventManagerModule.RCTDeviceEventEmitter::class.java)
                    .emit("AiraChatEvent", payload)
            }
        } catch (_: Throwable) {
        }
    }

    override fun getName(): String = "AiraNativeModule"

    @ReactMethod
    fun addListener(eventName: String) {
        // Required for NativeEventEmitter
    }

    @ReactMethod
    fun removeListeners(count: Int) {
        // Required for NativeEventEmitter
    }

    @ReactMethod
    fun startAssistant(promise: Promise) {
        try {
            AiraConfigStore.setAssistantEnabled(reactContext, true)
            val intent = Intent(reactContext, AiraVoiceService::class.java).apply {
                action = AiraVoiceService.ACTION_START_VOICE
            }
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
                reactContext.startForegroundService(intent)
            } else {
                reactContext.startService(intent)
            }
            promise.resolve(true)
        } catch (e: Exception) {
            promise.reject("START_ERROR", e.message, e)
        }
    }

    @ReactMethod
    fun stopAssistant(promise: Promise) {
        try {
            AiraConfigStore.setAssistantEnabled(reactContext, false)
            reactContext.stopService(Intent(reactContext, AiraVoiceService::class.java))
            promise.resolve(true)
        } catch (e: Exception) {
            promise.reject("STOP_ERROR", e.message, e)
        }
    }

    @ReactMethod
    fun getAssistantStatus(promise: Promise) {
        val map = Arguments.createMap().apply {
            putBoolean("running", AiraVoiceService.isRunning)
            putString("state", AiraVoiceService.currentState)
            putString("message", AiraVoiceService.currentMessage)
            putString("lastCommand", AiraVoiceService.lastCommand)
            val prompt = AiraVoiceService.pendingConfirmationPrompt
            if (prompt != null) {
                putString("pendingConfirmationPrompt", prompt)
            }
        }
        promise.resolve(map)
    }

    @ReactMethod
    fun runTextCommand(command: String, promise: Promise) {
        try {
            val intent = Intent(reactContext, AiraVoiceService::class.java).apply {
                action = AiraVoiceService.ACTION_RUN_COMMAND
                putExtra(AiraVoiceService.EXTRA_COMMAND, command)
                putExtra(AiraVoiceService.EXTRA_SOURCE, AiraVoiceService.SOURCE_CHAT)
            }
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
                reactContext.startForegroundService(intent)
            } else {
                reactContext.startService(intent)
            }
            promise.resolve(true)
        } catch (e: Exception) {
            promise.reject("CMD_ERROR", e.message, e)
        }
    }

    @ReactMethod
    fun respondToConfirmation(confirmed: Boolean, promise: Promise) {
        try {
            val intent = Intent(reactContext, AiraVoiceService::class.java).apply {
                action = AiraVoiceService.ACTION_CONFIRM
                putExtra(AiraVoiceService.EXTRA_CONFIRMED, confirmed)
            }
            reactContext.startService(intent)
            promise.resolve(true)
        } catch (e: Exception) {
            promise.reject("CONFIRM_ERROR", e.message, e)
        }
    }

    @ReactMethod
    fun getInstalledApps(promise: Promise) {
        try {
            val pm = reactContext.packageManager
            val allowed = AiraConfigStore.getPermittedPackages(reactContext)
            val launcherIntent = Intent(Intent.ACTION_MAIN, null).apply {
                addCategory(Intent.CATEGORY_LAUNCHER)
            }
            val resolveInfos = pm.queryIntentActivities(launcherIntent, 0)
            val seen = HashSet<String>()
            val result = Arguments.createArray()

            for (ri in resolveInfos) {
                val pkg = ri.activityInfo?.packageName ?: continue
                if (pkg == reactContext.packageName || !seen.add(pkg)) continue
                val appInfo = ri.activityInfo.applicationInfo
                val label = ri.loadLabel(pm).toString()
                val isSystem = (appInfo.flags and ApplicationInfo.FLAG_SYSTEM) != 0
                val iconUri = drawableToBase64Uri(ri.loadIcon(pm))

                val item = Arguments.createMap().apply {
                    putString("package_name", pkg)
                    putString("app_name", label)
                    putBoolean("allowed", allowed.contains(pkg))
                    putString("category", if (isSystem) "system" else "user")
                    if (iconUri != null) {
                        putString("icon_base64", iconUri)
                    }
                }
                result.pushMap(item)
            }
            promise.resolve(result)
        } catch (e: Exception) {
            promise.reject("APPS_ERROR", e.message, e)
        }
    }

    @ReactMethod
    fun setPermittedApps(packageNames: ReadableArray, promise: Promise) {
        try {
            val set = HashSet<String>()
            for (i in 0 until packageNames.size()) {
                val pkg = packageNames.getString(i)
                if (!pkg.isNullOrBlank()) {
                    set.add(pkg)
                }
            }
            AiraConfigStore.setPermittedPackages(reactContext, set)
            promise.resolve(true)
        } catch (e: Exception) {
            promise.reject("PERMS_ERROR", e.message, e)
        }
    }

    @ReactMethod
    fun isAccessibilityEnabled(promise: Promise) {
        try {
            val expected = ComponentName(reactContext, AiraAccessibilityService::class.java)
            val enabledServices = Settings.Secure.getString(
                reactContext.contentResolver,
                Settings.Secure.ENABLED_ACCESSIBILITY_SERVICES,
            ).orEmpty()
            val isOn = AiraAccessibilityService.instance != null ||
                enabledServices.split(':').any {
                    ComponentName.unflattenFromString(it) == expected
                }
            promise.resolve(isOn)
        } catch (_: Exception) {
            promise.resolve(false)
        }
    }

    @ReactMethod
    fun openAccessibilitySettings(promise: Promise) {
        val intent = Intent(Settings.ACTION_ACCESSIBILITY_SETTINGS).apply {
            addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        }
        reactContext.startActivity(intent)
        promise.resolve(null)
    }

    @ReactMethod
    fun hasOverlayPermission(promise: Promise) {
        promise.resolve(Settings.canDrawOverlays(reactContext))
    }

    @ReactMethod
    fun requestOverlayPermission(promise: Promise) {
        val intent = Intent(
            Settings.ACTION_MANAGE_OVERLAY_PERMISSION,
            Uri.parse("package:${reactContext.packageName}"),
        ).apply {
            addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        }
        reactContext.startActivity(intent)
        promise.resolve(null)
    }

    @ReactMethod
    fun isIgnoringBatteryOptimizations(promise: Promise) {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.M) {
            promise.resolve(true)
            return
        }
        val pm = reactContext.getSystemService(Context.POWER_SERVICE) as PowerManager
        promise.resolve(pm.isIgnoringBatteryOptimizations(reactContext.packageName))
    }

    @ReactMethod
    fun requestIgnoreBatteryOptimizations(promise: Promise) {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.M) {
            val intent = Intent(
                Settings.ACTION_REQUEST_IGNORE_BATTERY_OPTIMIZATIONS,
                Uri.parse("package:${reactContext.packageName}"),
            ).apply {
                addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
            }
            reactContext.startActivity(intent)
        }
        promise.resolve(null)
    }

    @ReactMethod
    fun syncRuntimeConfig(
        backendUrl: String,
        authToken: String,
        hybridMode: Boolean,
        promise: Promise,
    ) {
        AiraConfigStore.saveRuntimeConfig(reactContext, backendUrl, authToken, hybridMode)
        promise.resolve(true)
    }

    @ReactMethod
    fun setActiveLlmProvider(provider: String, promise: Promise) {
        val selected = LocalLlmRouter.selectActiveModel(reactContext, provider)
        promise.resolve(selected)
    }

    @ReactMethod
    fun getActiveLocalModel(promise: Promise) {
        promise.resolve(LocalLlmRouter.activeModelId(reactContext))
    }

    @ReactMethod
    fun setActiveLocalModel(modelId: String, promise: Promise) {
        try {
            val selected = LocalLlmRouter.selectActiveModel(reactContext, modelId)
            promise.resolve(selected)
        } catch (t: Throwable) {
            promise.reject("MODEL_SELECT_ERROR", t.message, t)
        }
    }

    @ReactMethod
    fun getLocalVoiceModelStatus(promise: Promise) {
        try {
            val map = Arguments.createMap().apply {
                putBoolean("ready", LocalVoiceAsr.isModelReady(reactContext))
                putDouble("sizeMb", LocalVoiceAsr.getModelSizeMb(reactContext).toDouble())
                putString("path", AiraConfigStore.getVoskModelDir(reactContext).absolutePath)
                putString("defaultUrl", AiraConfigStore.DEFAULT_VOSK_URL)
            }
            promise.resolve(map)
        } catch (t: Throwable) {
            promise.reject("VOSK_STATUS_ERROR", t.message, t)
        }
    }

    @ReactMethod
    fun downloadLocalVoiceModel(url: String, promise: Promise) {
        val targetUrl = url.trim().ifEmpty { AiraConfigStore.DEFAULT_VOSK_URL }
        Thread {
            try {
                val installedDir = LocalVoiceAsr.downloadAndInstallModel(
                    reactContext,
                    targetUrl
                ) { percent, downloadedBytes, totalBytes ->
                    try {
                        val payload = Arguments.createMap().apply {
                            putInt("percent", percent)
                            putDouble("downloadedMb", downloadedBytes / (1024.0 * 1024.0))
                            putDouble("totalMb", totalBytes / (1024.0 * 1024.0))
                        }
                        if (reactContext.hasActiveReactInstance()) {
                            reactContext
                                .getJSModule(DeviceEventManagerModule.RCTDeviceEventEmitter::class.java)
                                .emit("AiraVoiceDownloadProgress", payload)
                        }
                    } catch (_: Throwable) {
                    }
                }
                if (AiraVoiceService.isRunning) {
                    val reloadIntent = android.content.Intent(reactContext, AiraVoiceService::class.java).apply {
                        action = AiraVoiceService.ACTION_RELOAD_PIPELINE
                    }
                    reactContext.startService(reloadIntent)
                }
                val result = Arguments.createMap().apply {
                    putBoolean("ready", LocalVoiceAsr.isModelReady(reactContext))
                    putDouble("sizeMb", LocalVoiceAsr.getModelSizeMb(reactContext).toDouble())
                    putString("path", installedDir.absolutePath)
                    putString("defaultUrl", AiraConfigStore.DEFAULT_VOSK_URL)
                }
                promise.resolve(result)
            } catch (t: Throwable) {
                promise.reject("VOSK_DOWNLOAD_ERROR", t.message, t)
            }
        }.start()
    }

    @ReactMethod
    fun deleteLocalVoiceModel(promise: Promise) {
        Thread {
            try {
                val ok = LocalVoiceAsr.deleteModel(reactContext)
                if (AiraVoiceService.isRunning) {
                    val reloadIntent = android.content.Intent(reactContext, AiraVoiceService::class.java).apply {
                        action = AiraVoiceService.ACTION_RELOAD_PIPELINE
                    }
                    reactContext.startService(reloadIntent)
                }
                val result = Arguments.createMap().apply {
                    putBoolean("deleted", ok)
                    putBoolean("ready", LocalVoiceAsr.isModelReady(reactContext))
                    putDouble("sizeMb", LocalVoiceAsr.getModelSizeMb(reactContext).toDouble())
                    putString("path", AiraConfigStore.getVoskModelDir(reactContext).absolutePath)
                    putString("defaultUrl", AiraConfigStore.DEFAULT_VOSK_URL)
                }
                promise.resolve(result)
            } catch (t: Throwable) {
                promise.reject("VOSK_DELETE_ERROR", t.message, t)
            }
        }.start()
    }

    @ReactMethod
    fun configureVoiceEngine(
        picovoiceKey: String,
        sensitivity: Double,
        noiseEnvironment: String,
        promise: Promise,
    ) {
        try {
            AiraConfigStore.setPicovoiceAccessKey(reactContext, picovoiceKey)
            AiraConfigStore.setWakeSensitivity(reactContext, sensitivity.toFloat())
            AiraConfigStore.setNoiseEnvironment(reactContext, noiseEnvironment)
            if (AiraVoiceService.isRunning) {
                val intent = Intent(reactContext, AiraVoiceService::class.java).apply {
                    action = AiraVoiceService.ACTION_RELOAD_PIPELINE
                }
                reactContext.startService(intent)
            }
            promise.resolve(true)
        } catch (e: Exception) {
            promise.reject("VOICE_CFG_ERROR", e.message, e)
        }
    }

    @ReactMethod
    fun getGemmaModelStatus(promise: Promise) {
        val map = Arguments.createMap().apply {
            putBoolean("ready", LocalGemmaEngine.isModelReady(reactContext))
            putDouble("sizeMb", LocalGemmaEngine.getModelSizeMb(reactContext).toDouble())
            putString("path", AiraConfigStore.getGemmaModelPath(reactContext))
            putString("defaultUrl", AiraConfigStore.DEFAULT_GEMMA_URL)
        }
        promise.resolve(map)
    }

    @ReactMethod
    fun downloadGemmaModel(url: String, promise: Promise) {
        val targetUrl = url.trim().ifEmpty { AiraConfigStore.DEFAULT_GEMMA_URL }
        Thread {
            try {
                val file = LocalGemmaEngine.downloadModel(reactContext, targetUrl) { pct, dlMb, totalMb ->
                    if (reactContext.hasActiveReactInstance()) {
                        val evt = Arguments.createMap().apply {
                            putInt("percent", pct)
                            putDouble("downloadedMb", dlMb.toDouble())
                            putDouble("totalMb", totalMb.toDouble())
                        }
                        reactContext
                            .getJSModule(DeviceEventManagerModule.RCTDeviceEventEmitter::class.java)
                            .emit("AiraModelDownloadProgress", evt)
                    }
                }
                val result = Arguments.createMap().apply {
                    putBoolean("ready", true)
                    putDouble("sizeMb", (file.length() / (1024L * 1024L)).toDouble())
                    putString("path", file.absolutePath)
                    putString("defaultUrl", AiraConfigStore.DEFAULT_GEMMA_URL)
                }
                promise.resolve(result)
            } catch (e: Exception) {
                promise.reject("GEMMA_DL_ERROR", e.message, e)
            }
        }.start()
    }

    @ReactMethod
    fun deleteGemmaModel(promise: Promise) {
        Thread {
            try {
                val deleted = LocalGemmaEngine.deleteModel(reactContext)
                val result = Arguments.createMap().apply {
                    putBoolean("deleted", deleted)
                    putBoolean("ready", LocalGemmaEngine.isModelReady(reactContext))
                    putDouble("sizeMb", LocalGemmaEngine.getModelSizeMb(reactContext).toDouble())
                    putString("path", AiraConfigStore.getGemmaModelPath(reactContext))
                    putString("defaultUrl", AiraConfigStore.DEFAULT_GEMMA_URL)
                }
                promise.resolve(result)
            } catch (t: Throwable) {
                promise.reject("GEMMA_DELETE_ERROR", t.message, t)
            }
        }.start()
    }

    @ReactMethod
    fun getQwenModelStatus(promise: Promise) {
        val map = Arguments.createMap().apply {
            putBoolean("ready", LocalQwenEngine.isModelReady(reactContext))
            putDouble("sizeMb", LocalQwenEngine.getModelSizeMb(reactContext).toDouble())
            putString("path", AiraConfigStore.getQwenModelPath(reactContext))
            putString("defaultUrl", AiraConfigStore.DEFAULT_QWEN_URL)
        }
        promise.resolve(map)
    }

    @ReactMethod
    fun downloadQwenModel(url: String, promise: Promise) {
        val targetUrl = url.trim().ifEmpty { AiraConfigStore.DEFAULT_QWEN_URL }
        Thread {
            try {
                val file = LocalQwenEngine.downloadModel(reactContext, targetUrl) { pct, dlMb, totalMb ->
                    if (reactContext.hasActiveReactInstance()) {
                        val evt = Arguments.createMap().apply {
                            putInt("percent", pct)
                            putDouble("downloadedMb", dlMb.toDouble())
                            putDouble("totalMb", totalMb.toDouble())
                        }
                        reactContext
                            .getJSModule(DeviceEventManagerModule.RCTDeviceEventEmitter::class.java)
                            .emit("AiraQwenDownloadProgress", evt)
                    }
                }
                // Auto-select Qwen 3.5 2B once freshly downloaded
                LocalLlmRouter.selectActiveModel(reactContext, AiraConfigStore.MODEL_QWEN_3_5_2B)
                val result = Arguments.createMap().apply {
                    putBoolean("ready", true)
                    putDouble("sizeMb", (file.length() / (1024L * 1024L)).toDouble())
                    putString("path", file.absolutePath)
                    putString("defaultUrl", AiraConfigStore.DEFAULT_QWEN_URL)
                }
                promise.resolve(result)
            } catch (t: Throwable) {
                promise.reject("QWEN_DL_ERROR", t.message, t)
            }
        }.start()
    }

    @ReactMethod
    fun deleteQwenModel(promise: Promise) {
        Thread {
            try {
                val deleted = LocalQwenEngine.deleteModel(reactContext)
                val result = Arguments.createMap().apply {
                    putBoolean("deleted", deleted)
                    putBoolean("ready", LocalQwenEngine.isModelReady(reactContext))
                    putDouble("sizeMb", LocalQwenEngine.getModelSizeMb(reactContext).toDouble())
                    putString("path", AiraConfigStore.getQwenModelPath(reactContext))
                    putString("defaultUrl", AiraConfigStore.DEFAULT_QWEN_URL)
                }
                promise.resolve(result)
            } catch (t: Throwable) {
                promise.reject("QWEN_DELETE_ERROR", t.message, t)
            }
        }.start()
    }

    @ReactMethod
    fun getKaggleConfig(promise: Promise) {
        val map = Arguments.createMap().apply {
            putBoolean("ready", KaggleGpuEngine.isModelReady(reactContext))
            putString("baseUrl", AiraConfigStore.getKaggleBaseUrl(reactContext))
            putString("model", AiraConfigStore.getKaggleModel(reactContext))
        }
        promise.resolve(map)
    }

    @ReactMethod
    fun saveKaggleConfig(baseUrl: String, model: String, activate: Boolean, promise: Promise) {
        try {
            AiraConfigStore.setKaggleConfig(reactContext, baseUrl, model)
            if (activate && KaggleGpuEngine.isModelReady(reactContext)) {
                LocalLlmRouter.selectActiveModel(reactContext, AiraConfigStore.MODEL_KAGGLE_GPU)
            }
            val map = Arguments.createMap().apply {
                putBoolean("ready", KaggleGpuEngine.isModelReady(reactContext))
                putString("baseUrl", AiraConfigStore.getKaggleBaseUrl(reactContext))
                putString("model", AiraConfigStore.getKaggleModel(reactContext))
                putString("activeModel", LocalLlmRouter.activeModelId(reactContext))
            }
            promise.resolve(map)
        } catch (t: Throwable) {
            promise.reject("KAGGLE_SAVE_ERROR", t.message, t)
        }
    }

    @ReactMethod
    fun testKaggleConnection(baseUrl: String, model: String, promise: Promise) {
        Thread {
            try {
                val res = KaggleGpuEngine.testConnection(baseUrl, model)
                val modelsArr = Arguments.createArray()
                for (m in res.availableModels) {
                    modelsArr.pushString(m)
                }
                val map = Arguments.createMap().apply {
                    putBoolean("ok", res.ok)
                    putString("message", res.message)
                    putArray("availableModels", modelsArr)
                }
                promise.resolve(map)
            } catch (t: Throwable) {
                promise.reject("KAGGLE_TEST_ERROR", t.message, t)
            }
        }.start()
    }

    @ReactMethod
    fun setDiagnosticMode(enabled: Boolean, dryRun: Boolean, promise: Promise) {
        DiagnosticLogger.enabled = enabled
        DiagnosticLogger.dryRunMode = dryRun
        promise.resolve(true)
    }

    @ReactMethod
    fun getDiagnosticLogs(promise: Promise) {
        promise.resolve(DiagnosticLogger.getRecordsJson().toString())
    }

    @ReactMethod
    fun clearDiagnosticLogs(promise: Promise) {
        DiagnosticLogger.clear()
        promise.resolve(true)
    }

    @ReactMethod
    fun getBenchmarkMetrics(promise: Promise) {
        try {
            val summary = LatencyTracker.toSummaryJson()
            val map = Arguments.createMap().apply {
                putInt("sampleCount", summary.optInt("sampleCount", 0))
                putDouble("avgAsrMs", summary.optLong("avgAsrMs", 0L).toDouble())
                putDouble("avgLlmMs", summary.optLong("avgLlmMs", 0L).toDouble())
                putDouble("avgTtsFirstAudioMs", summary.optLong("avgTtsFirstAudioMs", 0L).toDouble())
                putDouble("avgActionMs", summary.optLong("avgActionMs", 0L).toDouble())
                putDouble("avgTotalMs", summary.optLong("avgTotalMs", 0L).toDouble())
                putDouble("avgPromptMs", summary.optLong("avgPromptMs", 0L).toDouble())
                putDouble("avgTtftMs", summary.optLong("avgTtftMs", 0L).toDouble())
                putDouble("avgParseMs", summary.optLong("avgParseMs", 0L).toDouble())
                putDouble("avgTokensPerSec", summary.optDouble("avgTokensPerSec", 0.0))
                putDouble("lastModelInitMs", summary.optLong("lastModelInitMs", 0L).toDouble())
                putDouble("usedMemMb", summary.optLong("usedMemMb", 0L).toDouble())
                putString("lastProvider", summary.optString("lastProvider", LocalLlmRouter.activeModelId(reactContext)))
                putBoolean("lastEscalated", summary.optBoolean("lastEscalated", false))
                putString("noiseEnvironment", AiraConfigStore.getNoiseEnvironment(reactContext))
                putBoolean("hasPicovoiceKey", AiraConfigStore.getPicovoiceAccessKey(reactContext).isNotBlank())
                putBoolean("gemmaReady", LocalGemmaEngine.isModelReady(reactContext))
                putBoolean("qwenReady", LocalQwenEngine.isModelReady(reactContext))
                putBoolean("kaggleReady", KaggleGpuEngine.isModelReady(reactContext))
                putString("kaggleBaseUrl", AiraConfigStore.getKaggleBaseUrl(reactContext))
                putString("kaggleModel", AiraConfigStore.getKaggleModel(reactContext))
                putString("activeLocalModel", LocalLlmRouter.activeModelId(reactContext))
                putBoolean("voskReady", LocalVoiceAsr.isModelReady(reactContext))
                putBoolean("engineInitialized", LocalLlmRouter.isActiveEngineInitialized(reactContext))
            }
            promise.resolve(map)
        } catch (e: Exception) {
            promise.reject("METRICS_ERROR", e.message, e)
        }
    }

    private fun drawableToBase64Uri(drawable: Drawable?): String? {
        if (drawable == null) return null
        return try {
            val rawBitmap = if (drawable is BitmapDrawable && drawable.bitmap != null) {
                drawable.bitmap
            } else {
                val w = drawable.intrinsicWidth.coerceAtLeast(1)
                val h = drawable.intrinsicHeight.coerceAtLeast(1)
                val bmp = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
                val canvas = Canvas(bmp)
                drawable.setBounds(0, 0, canvas.width, canvas.height)
                drawable.draw(canvas)
                bmp
            }
            val scaled = Bitmap.createScaledBitmap(rawBitmap, 84, 84, true)
            val stream = ByteArrayOutputStream()
            scaled.compress(Bitmap.CompressFormat.PNG, 85, stream)
            val b64 = Base64.encodeToString(stream.toByteArray(), Base64.NO_WRAP)
            "data:image/png;base64,$b64"
        } catch (_: Exception) {
            null
        }
    }

    private fun emitStatusEvent(
        running: Boolean,
        state: String,
        message: String,
        lastCommand: String,
        confirmPrompt: String?,
    ) {
        if (!reactContext.hasActiveReactInstance()) return
        val payload = Arguments.createMap().apply {
            putBoolean("running", running)
            putString("state", state)
            putString("message", message)
            putString("lastCommand", lastCommand)
            if (confirmPrompt != null) {
                putString("pendingConfirmationPrompt", confirmPrompt)
            }
        }
        reactContext
            .getJSModule(DeviceEventManagerModule.RCTDeviceEventEmitter::class.java)
            .emit("AiraStatusChanged", payload)
    }
}
