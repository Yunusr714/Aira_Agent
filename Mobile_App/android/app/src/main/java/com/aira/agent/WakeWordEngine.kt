package com.aira.agent

import ai.picovoice.porcupine.Porcupine
import android.content.Context
import java.io.File

/**
 * Apple "Hey Siri" Two-Pass Wake-Word Architecture (Phase 1):
 *  - Pass 1: Always-on Porcupine keyword detector on denoised 512-sample @ 16 kHz frames
 *            (with graceful Silero-VAD + Whisper fallback if Picovoice AccessKey isn't configured).
 *  - Pass 2: False Trigger Mitigation (FTM) verifying sustained VAD activity and SNR
 *            before escalating into an active streaming conversation turn.
 */
class WakeWordEngine(private val context: Context) {

    private var porcupine: Porcupine? = null

    @Volatile
    var porcupineActive: Boolean = false
        private set

    fun initialize() {
        release()
        val accessKey = AiraConfigStore.getPicovoiceAccessKey(context)
        if (accessKey.isBlank()) {
            porcupineActive = false
            return
        }

        val sensitivity = AiraConfigStore.getWakeSensitivity(context)
        val ppnPath = AiraConfigStore.getWakePpnPath(context)

        try {
            val builder = Porcupine.Builder()
                .setAccessKey(accessKey)
                .setSensitivity(sensitivity)

            if (ppnPath.isNotBlank() && File(ppnPath).exists()) {
                builder.setKeywordPath(ppnPath)
            } else {
                // Use built-in Porcupine keyword until user installs custom "Hey AIRA" .ppn
                builder.setKeyword(Porcupine.BuiltInKeyword.JARVIS)
            }
            porcupine = builder.build(context.applicationContext)
            porcupineActive = true
        } catch (_: Throwable) {
            porcupine = null
            porcupineActive = false
        }
    }

    /**
     * Run Pass 1 keyword detection on a denoised 512-sample @ 16 kHz frame.
     * Returns true if Porcupine detected the trigger phrase.
     */
    fun processPass1(pcm512: ShortArray): Boolean {
        val engine = porcupine ?: return false
        if (pcm512.size != engine.frameLength) return false
        return try {
            engine.process(pcm512) >= 0
        } catch (_: Throwable) {
            false
        }
    }

    /**
     * Pass 2 checker (Apple FTM / SDSD inspired): verifies that wake energy cleared
     * background floor and speech persisted meaningfully rather than a sharp room clatter.
     */
    fun verifyPass2(recentVadHits: Int, recentTotal: Int, peakRms: Double, noiseFloor: Double): Boolean {
        if (recentTotal <= 0) return false
        val vadRatio = recentVadHits.toDouble() / recentTotal
        return vadRatio >= 0.25 && peakRms > maxOf(340.0, noiseFloor * 2.0)
    }

    fun release() {
        try {
            porcupine?.delete()
        } catch (_: Throwable) {
        }
        porcupine = null
        porcupineActive = false
    }
}
