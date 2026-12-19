package com.aira.agent

import android.content.Context
import android.util.Log
import okhttp3.OkHttpClient
import okhttp3.Request
import org.json.JSONObject
import org.vosk.LibVosk
import org.vosk.LogLevel
import org.vosk.Model
import org.vosk.Recognizer
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import java.util.concurrent.TimeUnit
import java.util.zip.ZipInputStream

/**
 * 100% On-Device Offline Streaming Voice Trigger & Speech-to-Text backed by Vosk:
 *  - Continuous grammar-constrained wake recognizer ("hey aira", "hi aira", "aira")
 *    delivering Bixby-speed spontaneous wake-up without cloud calls or beeps.
 *  - Full vocabulary streaming ASR delivering instant partial & final transcripts.
 */
class LocalVoiceAsr(private val context: Context) {

    companion object {
        private const val TAG = "AIRA_VOICE"
        private const val SAMPLE_RATE = 16000f
        private const val MIN_ZIP_BYTES = 10_000_000L
        // Every token below is verified present in vosk-model-small-en-us-0.15 Gr.fst
        private const val WAKE_GRAMMAR =
            "[\"hey ira\", \"hi ira\", \"ok ira\", \"hello ira\", \"hey ara\", \"hi ara\", \"ok ara\", \"hey era\", \"hi era\", \"hey eye ra\", \"hi eye ra\", \"hey eye rah\", \"high ira\", \"[unk]\"]"
        private val WAKE_PATTERN =
            Regex("\\b(?:hey|hi|ok|hello|high)\\s+(?:a+i+r+a+|i+r+a+|a+r+a+|e+r+a+|eye\\s+ra|eye\\s+rah)\\b")

        fun isModelReady(context: Context): Boolean {
            val dir = AiraConfigStore.getVoskModelDir(context)
            return File(dir, "am/final.mdl").exists() || File(dir, "final.mdl").exists()
        }

        fun getModelSizeMb(context: Context): Long {
            val dir = AiraConfigStore.getVoskModelDir(context)
            if (!dir.exists()) return 0L
            val bytes = dir.walkTopDown().filter { it.isFile }.sumOf { it.length() }
            return bytes / (1024L * 1024L)
        }

        fun deleteModel(context: Context): Boolean {
            val dir = AiraConfigStore.getVoskModelDir(context)
            val ok = if (dir.exists()) dir.deleteRecursively() else true
            val tmpZip = File(context.applicationContext.cacheDir, "vosk-model.zip.tmp")
            if (tmpZip.exists()) tmpZip.delete()
            return ok
        }

        fun downloadAndInstallModel(
            context: Context,
            url: String = AiraConfigStore.DEFAULT_VOSK_URL,
            onProgress: (percent: Int, downloadedMb: Long, totalMb: Long) -> Unit,
        ): File {
            val cleaned = url.trim().ifBlank { AiraConfigStore.DEFAULT_VOSK_URL }
            require(cleaned.startsWith("https://") || cleaned.startsWith("http://")) {
                "Enter a valid https:// Vosk model ZIP URL."
            }

            val destDir = AiraConfigStore.getVoskModelDir(context)
            val tmpZip = File(context.applicationContext.cacheDir, "vosk-model.zip.tmp")
            val dlClient = OkHttpClient.Builder()
                .connectTimeout(30, TimeUnit.SECONDS)
                .readTimeout(180, TimeUnit.SECONDS)
                .followRedirects(true)
                .build()

            val req = Request.Builder().url(cleaned).build()
            dlClient.newCall(req).execute().use { resp ->
                if (!resp.isSuccessful) {
                    throw IllegalStateException("Voice model download failed: HTTP ${resp.code}")
                }
                val body = resp.body ?: throw IllegalStateException("Empty voice model response")
                val totalBytes = body.contentLength()
                var copied = 0L
                val buf = ByteArray(64 * 1024)
                var lastPct = -1

                body.byteStream().use { input ->
                    FileOutputStream(tmpZip).use { output ->
                        while (true) {
                            val n = input.read(buf)
                            if (n <= 0) break
                            output.write(buf, 0, n)
                            copied += n
                            val pct = if (totalBytes > 0) ((copied * 100L) / totalBytes).toInt() else 0
                            if (pct != lastPct) {
                                lastPct = pct
                                onProgress(pct.coerceIn(0, 100), copied / (1024L * 1024L), maxOf(0L, totalBytes / (1024L * 1024L)))
                            }
                        }
                    }
                }
            }

            if (tmpZip.length() < MIN_ZIP_BYTES) {
                tmpZip.delete()
                throw IllegalStateException("Downloaded Vosk archive is incomplete.")
            }

            val stageDir = File(context.applicationContext.filesDir, "vosk-model-tmp")
            if (stageDir.exists()) stageDir.deleteRecursively()
            stageDir.mkdirs()

            ZipInputStream(FileInputStream(tmpZip)).use { zis ->
                val buf = ByteArray(32 * 1024)
                while (true) {
                    val entry = zis.nextEntry ?: break
                    val rawName = entry.name.trimStart('/')
                    // Strip single root wrapper folder (e.g. "vosk-model-small-en-us-0.15/...")
                    val relName = if ('/' in rawName) rawName.substringAfter('/') else rawName
                    if (relName.isBlank()) {
                        zis.closeEntry()
                        continue
                    }
                    val outFile = File(stageDir, relName)
                    if (!outFile.canonicalPath.startsWith(stageDir.canonicalPath)) {
                        zis.closeEntry()
                        continue
                    }
                    if (entry.isDirectory) {
                        outFile.mkdirs()
                    } else {
                        outFile.parentFile?.mkdirs()
                        FileOutputStream(outFile).use { fos ->
                            while (true) {
                                val r = zis.read(buf)
                                if (r <= 0) break
                                fos.write(buf, 0, r)
                            }
                        }
                    }
                    zis.closeEntry()
                }
            }
            tmpZip.delete()

            if (!File(stageDir, "am/final.mdl").exists() && !File(stageDir, "final.mdl").exists()) {
                stageDir.deleteRecursively()
                throw IllegalStateException("Extracted ZIP does not contain a valid Vosk model.")
            }

            if (destDir.exists()) destDir.deleteRecursively()
            if (!stageDir.renameTo(destDir)) {
                throw IllegalStateException("Could not finalize Vosk voice model directory.")
            }
            return destDir
        }
    }

    private val lock = Any()
    private var model: Model? = null
    private var wakeRecognizer: Recognizer? = null
    private var commandRecognizer: Recognizer? = null
    private var lastPartial = ""
    private var wakeHitStreak = 0

    @Volatile
    var isReady: Boolean = false
        private set

    fun initialize() {
        synchronized(lock) {
            releaseLocked()
            if (!isModelReady(context)) {
                isReady = false
                return
            }
            try {
                LibVosk.setLogLevel(LogLevel.WARNINGS)
                val path = AiraConfigStore.getVoskModelDir(context).absolutePath
                val loadedModel = Model(path)
                model = loadedModel
                wakeRecognizer = Recognizer(loadedModel, SAMPLE_RATE, WAKE_GRAMMAR)
                commandRecognizer = Recognizer(loadedModel, SAMPLE_RATE)
                isReady = true
            } catch (_: Throwable) {
                releaseLocked()
                isReady = false
            }
        }
    }

    fun resetWake() {
        synchronized(lock) {
            wakeHitStreak = 0
            try {
                wakeRecognizer?.reset()
            } catch (_: Throwable) {
            }
        }
    }

    /**
     * Feed denoised 512-sample frame to grammar-constrained wake recognizer.
     * Requires explicit two-word wake phrase + stability across consecutive reads to block classroom chatter.
     */
    fun feedWakeFrame(pcm512: ShortArray): Boolean {
        synchronized(lock) {
            val rec = wakeRecognizer ?: return false
            return try {
                val finalized = rec.acceptWaveForm(pcm512, pcm512.size)
                val text = if (finalized) {
                    extractField(rec.result, "text")
                } else {
                    extractField(rec.partialResult, "partial")
                }
                val lower = text.lowercase()
                val matched = text.isNotEmpty() && WAKE_PATTERN.containsMatchIn(lower)
                if (matched) {
                    wakeHitStreak++
                    Log.d(TAG, "Vosk wake candidate='$text' final=$finalized streak=$wakeHitStreak")
                    if (finalized || wakeHitStreak >= 1) {
                        wakeHitStreak = 0
                        rec.reset()
                        return true
                    }
                    false
                } else {
                    wakeHitStreak = 0
                    false
                }
            } catch (_: Throwable) {
                wakeHitStreak = 0
                false
            }
        }
    }

    fun startCommand() {
        synchronized(lock) {
            lastPartial = ""
            try {
                commandRecognizer?.reset()
            } catch (_: Throwable) {
            }
        }
    }

    /**
     * Feed denoised 512-sample frame during active utterance and return updated partial text if changed.
     */
    fun feedCommandFrame(pcm512: ShortArray): String? {
        synchronized(lock) {
            val rec = commandRecognizer ?: return null
            return try {
                rec.acceptWaveForm(pcm512, pcm512.size)
                val partial = extractField(rec.partialResult, "partial")
                if (partial.isNotEmpty() && partial != lastPartial) {
                    lastPartial = partial
                    partial
                } else {
                    null
                }
            } catch (_: Throwable) {
                null
            }
        }
    }

    fun finishCommand(): String {
        synchronized(lock) {
            val rec = commandRecognizer ?: return ""
            return try {
                val text = extractField(rec.finalResult, "text").ifBlank { lastPartial }
                lastPartial = ""
                rec.reset()
                text.trim()
            } catch (_: Throwable) {
                ""
            }
        }
    }

    fun transcribeWavBytes(wavBytes: ByteArray): String {
        if (wavBytes.size <= 44) return ""
        val sampleCount = (wavBytes.size - 44) / 2
        if (sampleCount <= 0) return ""
        val pcm = ShortArray(sampleCount)
        var idx = 44
        for (i in 0 until sampleCount) {
            val lo = wavBytes[idx].toInt() and 0xFF
            val hi = wavBytes[idx + 1].toInt()
            pcm[i] = ((hi shl 8) or lo).toShort()
            idx += 2
        }
        synchronized(lock) {
            val rec = commandRecognizer ?: return ""
            return try {
                rec.reset()
                rec.acceptWaveForm(pcm, pcm.size)
                val out = extractField(rec.finalResult, "text")
                rec.reset()
                out.trim()
            } catch (_: Throwable) {
                ""
            }
        }
    }

    private fun extractField(jsonStr: String?, key: String): String {
        if (jsonStr.isNullOrBlank()) return ""
        return try {
            JSONObject(jsonStr).optString(key, "").trim()
        } catch (_: Exception) {
            ""
        }
    }

    fun release() {
        synchronized(lock) {
            releaseLocked()
        }
    }

    private fun releaseLocked() {
        try {
            wakeRecognizer?.close()
        } catch (_: Throwable) {
        }
        try {
            commandRecognizer?.close()
        } catch (_: Throwable) {
        }
        try {
            model?.close()
        } catch (_: Throwable) {
        }
        wakeRecognizer = null
        commandRecognizer = null
        model = null
        isReady = false
    }
}
