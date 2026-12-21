package com.aira.agent

import java.io.ByteArrayOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.abs
import kotlin.math.roundToInt
import kotlin.math.sqrt

data class DspFrameMetrics(
    val filtered: ShortArray,
    val rms: Double,
    val peak: Int,
    val zcr: Double,
    val crestFactor: Double,
    val isSpeechBand: Boolean,
)

/**
 * Allocation-light audio DSP pipeline for 16 kHz mono 16-bit PCM:
 *  1. 1st-order ~100 Hz high-pass filter (removes DC offset, wind, AC/fan rumble).
 *  2. Zero-crossing rate (ZCR) + crest factor speech-band discrimination.
 *  3. Soft noise gate + adaptive gain normalization before WAV encoding.
 */
class VoiceDspProcessor {

    companion object {
        const val SAMPLE_RATE = 16000
        private const val HPF_ALPHA = 0.9615 // ~100 Hz cutoff at 16 kHz
        private const val MIN_ZCR = 0.008
        private const val MAX_ZCR = 0.78
        private const val MAX_IMPULSE_CREST = 10.5
        private const val MIN_UTTERANCE_PEAK = 700
        private const val TARGET_PEAK = 20000.0
        private const val MAX_GAIN = 3.0
    }

    private var prevIn = 0.0
    private var prevOut = 0.0

    fun resetFilter() {
        prevIn = 0.0
        prevOut = 0.0
    }

    /**
     * Filter one PCM frame in-place of a fresh ShortArray and extract speech-band metrics.
     */
    fun processFrame(input: ShortArray, count: Int): DspFrameMetrics {
        val out = ShortArray(count)
        var sumSq = 0.0
        var peak = 0
        var zeroCrossings = 0
        var prevSign = 0

        for (i in 0 until count) {
            val x = input[i].toDouble()
            val y = HPF_ALPHA * (prevOut + x - prevIn)
            prevIn = x
            prevOut = y

            val clamped = y.roundToInt().coerceIn(Short.MIN_VALUE.toInt(), Short.MAX_VALUE.toInt())
            val s = clamped.toShort()
            out[i] = s

            val absSample = abs(clamped)
            if (absSample > peak) peak = absSample
            sumSq += clamped.toDouble() * clamped.toDouble()

            val sign = if (clamped >= 0) 1 else -1
            if (i > 0 && sign != prevSign) {
                zeroCrossings++
            }
            prevSign = sign
        }

        val rms = sqrt(sumSq / maxOf(1, count))
        val zcr = zeroCrossings.toDouble() / maxOf(1, count - 1)
        val crest = peak.toDouble() / (rms + 1.0)
        val speechBand = zcr in MIN_ZCR..MAX_ZCR && crest <= MAX_IMPULSE_CREST

        return DspFrameMetrics(
            filtered = out,
            rms = rms,
            peak = peak,
            zcr = zcr,
            crestFactor = crest,
            isSpeechBand = speechBand,
        )
    }

    /**
     * Validate speech quality and encode soft-gated, gain-normalized PCM into a 16 kHz WAV clip.
     * Returns null if the captured buffer is mostly stationary noise or sub-threshold impulses.
     */
    fun encodeCleanedWav(
        frames: List<ShortArray>,
        voicedFrames: Int,
        noiseFloorRms: Double,
    ): ByteArray? {
        if (frames.isEmpty()) return null
        val voicedRatio = voicedFrames.toDouble() / frames.size
        if (voicedFrames < 6 || voicedRatio < 0.20) return null

        var maxPeak = 0
        for (f in frames) {
            for (s in f) {
                val a = abs(s.toInt())
                if (a > maxPeak) maxPeak = a
            }
        }
        if (maxPeak < MIN_UTTERANCE_PEAK) return null

        val gain = if (maxPeak in 1 until TARGET_PEAK.toInt()) {
            (TARGET_PEAK / maxPeak.toDouble()).coerceAtMost(MAX_GAIN)
        } else {
            1.0
        }
        val gateRms = maxOf(180.0, noiseFloorRms * 1.35)

        val totalSamples = frames.sumOf { it.size }
        val pcmBytes = totalSamples * 2
        val out = ByteArrayOutputStream(44 + pcmBytes)
        out.write(buildWavHeader(pcmBytes))

        val buf = ByteBuffer.allocate(2048).order(ByteOrder.LITTLE_ENDIAN)
        for (f in frames) {
            val frameRms = computeRms(f)
            val frameGain = if (frameRms < gateRms) gain * 0.35 else gain
            for (s in f) {
                if (buf.remaining() < 2) {
                    out.write(buf.array(), 0, buf.position())
                    buf.clear()
                }
                val scaled = (s.toDouble() * frameGain)
                    .roundToInt()
                    .coerceIn(Short.MIN_VALUE.toInt(), Short.MAX_VALUE.toInt())
                    .toShort()
                buf.putShort(scaled)
            }
        }
        if (buf.position() > 0) {
            out.write(buf.array(), 0, buf.position())
        }
        return out.toByteArray()
    }

    private fun computeRms(samples: ShortArray): Double {
        if (samples.isEmpty()) return 0.0
        var sum = 0.0
        for (s in samples) {
            val v = s.toDouble()
            sum += v * v
        }
        return sqrt(sum / samples.size)
    }

    private fun buildWavHeader(pcmBytes: Int): ByteArray =
        ByteBuffer.allocate(44).order(ByteOrder.LITTLE_ENDIAN).apply {
            put("RIFF".toByteArray(Charsets.US_ASCII))
            putInt(36 + pcmBytes)
            put("WAVE".toByteArray(Charsets.US_ASCII))
            put("fmt ".toByteArray(Charsets.US_ASCII))
            putInt(16)
            putShort(1)
            putShort(1)
            putInt(SAMPLE_RATE)
            putInt(SAMPLE_RATE * 2)
            putShort(2)
            putShort(16)
            put("data".toByteArray(Charsets.US_ASCII))
            putInt(pcmBytes)
        }.array()
}
