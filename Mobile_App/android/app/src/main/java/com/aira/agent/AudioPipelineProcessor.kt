package com.aira.agent

import android.content.Context
import com.android.audx.AudxDenoiser
import com.konovalov.vad.silero.VadSilero
import com.konovalov.vad.silero.config.FrameSize as SileroFrameSize
import com.konovalov.vad.silero.config.Mode as SileroMode
import com.konovalov.vad.silero.config.SampleRate as SileroSampleRate
import com.konovalov.vad.webrtc.VadWebRTC
import com.konovalov.vad.webrtc.config.FrameSize as WebRtcFrameSize
import com.konovalov.vad.webrtc.config.Mode as WebRtcMode
import com.konovalov.vad.webrtc.config.SampleRate as WebRtcSampleRate

data class ProcessedAudioFrame(
    val cleanedPcm: ShortArray,
    val rms: Double,
    val peak: Int,
    val isSpeechBand: Boolean,
    val isVadSpeech: Boolean,
    val rnnoiseProb: Float,
)

/**
 * Apple HomePod-inspired Far-Field Noise-Resistant Audio Pipeline (Phase 2):
 *  1. 100 Hz HPF + ZCR/Crest feature extraction (VoiceDspProcessor)
 *  2. RNNoise recurrent neural noise suppressor (via AudxDenoiser with 16 kHz native resampler)
 *  3. Dual-Stage VAD Fusion: WebRTC GMM VAD + Silero DNN VAD (512 samples @ 16 kHz)
 * Adapts automatically across classroom, canteen, and outdoor noise environments.
 */
class AudioPipelineProcessor(private val context: Context) {

    companion object {
        const val SAMPLE_RATE = 16000
        const val FRAME_SAMPLES = 512
        private const val OUT_RING_CAP = FRAME_SAMPLES * 8
    }

    private val dsp = VoiceDspProcessor()
    private var audxDenoiser: AudxDenoiser? = null
    private var sileroVad: VadSilero? = null
    private var webrtcVad: VadWebRTC? = null

    private val rnLock = Any()
    private val denoisedRing = ShortArray(OUT_RING_CAP)
    private var denoisedLen = 0
    @Volatile
    private var latestRnnProb = 0.5f

    private val webrtcChunk = ShortArray(480)

    @Volatile
    var rnnoiseActive: Boolean = false
        private set

    @Volatile
    var sileroActive: Boolean = false
        private set

    @Volatile
    var webrtcActive: Boolean = false
        private set

    fun initialize(noiseEnv: String = AiraConfigStore.getNoiseEnvironment(context)) {
        dsp.resetFilter()
        synchronized(rnLock) {
            denoisedLen = 0
        }

        val aggressive = noiseEnv in setOf("canteen", "outdoor")
        if (aggressive) {
            try {
                audxDenoiser = AudxDenoiser.Builder()
                    .inputSampleRate(SAMPLE_RATE)
                    .vadThreshold(0.42f)
                    .collectStatistics(false)
                    .workerThreadName("aira-rnnoise")
                    .onProcessedAudio { result ->
                        latestRnnProb = result.vadProbability
                        val samples = result.audio
                        if (samples.isNotEmpty()) {
                            synchronized(rnLock) {
                                val space = OUT_RING_CAP - denoisedLen
                                val toCopy = minOf(samples.size, space)
                                if (toCopy > 0) {
                                    System.arraycopy(samples, 0, denoisedRing, denoisedLen, toCopy)
                                    denoisedLen += toCopy
                                }
                            }
                        }
                    }
                    .build()
                rnnoiseActive = true
            } catch (_: Throwable) {
                audxDenoiser = null
                rnnoiseActive = false
            }
        } else {
            // In balanced/classroom environments, VOICE_RECOGNITION + 100Hz HPF preserves consonants
            // without async RNNoise ringbuffer jitter or over-suppression.
            audxDenoiser = null
            rnnoiseActive = false
        }

        try {
            sileroVad = VadSilero(
                context = context,
                sampleRate = SileroSampleRate.SAMPLE_RATE_16K,
                frameSize = SileroFrameSize.FRAME_SIZE_512,
                mode = if (aggressive) SileroMode.VERY_AGGRESSIVE else SileroMode.NORMAL,
                silenceDurationMs = 320,
                speechDurationMs = 60,
            )
            sileroActive = true
        } catch (_: Throwable) {
            sileroVad = null
            sileroActive = false
        }

        try {
            webrtcVad = VadWebRTC(
                sampleRate = WebRtcSampleRate.SAMPLE_RATE_16K,
                frameSize = WebRtcFrameSize.FRAME_SIZE_480,
                mode = if (aggressive) WebRtcMode.VERY_AGGRESSIVE else WebRtcMode.AGGRESSIVE,
                silenceDurationMs = 300,
                speechDurationMs = 50,
            )
            webrtcActive = true
        } catch (_: Throwable) {
            webrtcVad = null
            webrtcActive = false
        }
    }

    fun processFrame(rawFrame: ShortArray, count: Int, noiseEnv: String): ProcessedAudioFrame {
        val metrics = dsp.processFrame(rawFrame, count)
        var cleaned = metrics.filtered
        var rnnProb = if (metrics.isSpeechBand) 0.55f else 0.1f

        val denoiser = audxDenoiser
        if (denoiser != null && count == FRAME_SAMPLES) {
            try {
                denoiser.processAudio(metrics.filtered)
                synchronized(rnLock) {
                    if (denoisedLen >= FRAME_SAMPLES) {
                        val out = ShortArray(FRAME_SAMPLES)
                        System.arraycopy(denoisedRing, 0, out, 0, FRAME_SAMPLES)
                        System.arraycopy(denoisedRing, FRAME_SAMPLES, denoisedRing, 0, denoisedLen - FRAME_SAMPLES)
                        denoisedLen -= FRAME_SAMPLES
                        cleaned = out
                    }
                }
                rnnProb = latestRnnProb
            } catch (_: Throwable) {
                // Keep HPF-cleaned frame cleanly if native call fails
            }
        }

        // Run Silero & WebRTC VAD directly on synchronous HPF-cleaned PCM (zero async ringbuffer lag),
        // while keeping RNNoise-cleaned output for downstream ASR in noisy environments.
        val vadInput = metrics.filtered
        val sileroSpeech = try {
            sileroVad?.isSpeech(vadInput) ?: metrics.isSpeechBand
        } catch (_: Throwable) {
            metrics.isSpeechBand
        }

        val webrtcSpeech = try {
            if (webrtcVad != null && vadInput.size >= 480) {
                System.arraycopy(vadInput, 0, webrtcChunk, 0, 480)
                webrtcVad!!.isSpeech(webrtcChunk)
            } else {
                metrics.isSpeechBand
            }
        } catch (_: Throwable) {
            metrics.isSpeechBand
        }

        // Far-field multi-detector fusion tuned by acoustic environment
        val vadPassed = when (noiseEnv) {
            "canteen", "outdoor" -> sileroSpeech && webrtcSpeech && metrics.isSpeechBand && rnnProb >= 0.40f
            "classroom" -> sileroSpeech && (webrtcSpeech || metrics.isSpeechBand)
            else -> sileroSpeech || (webrtcSpeech && metrics.isSpeechBand)
        }

        return ProcessedAudioFrame(
            cleanedPcm = cleaned,
            rms = metrics.rms,
            peak = metrics.peak,
            isSpeechBand = metrics.isSpeechBand,
            isVadSpeech = vadPassed,
            rnnoiseProb = rnnProb,
        )
    }

    fun encodeCleanedWav(
        frames: List<ShortArray>,
        voicedFrames: Int,
        noiseFloorRms: Double,
    ): ByteArray? = dsp.encodeCleanedWav(frames, voicedFrames, noiseFloorRms)

    fun release() {
        try {
            audxDenoiser?.close()
        } catch (_: Throwable) {
        }
        try {
            sileroVad?.close()
        } catch (_: Throwable) {
        }
        try {
            webrtcVad?.close()
        } catch (_: Throwable) {
        }
        audxDenoiser = null
        sileroVad = null
        webrtcVad = null
        rnnoiseActive = false
        sileroActive = false
        webrtcActive = false
    }
}
