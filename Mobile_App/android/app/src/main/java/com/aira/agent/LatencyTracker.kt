package com.aira.agent

import org.json.JSONObject

data class TurnLatencySample(
    val asrMs: Long,
    val llmMs: Long,
    val ttsFirstAudioMs: Long,
    val actionMs: Long,
    val totalMs: Long,
    val provider: String,
    val escalated: Boolean,
)

/**
 * Production telemetry tracker (Phase 6): records end-to-end latencies across
 * ASR -> LLM/Local Gemma -> Streaming TTS -> UI Action without heap churn.
 */
object LatencyTracker {
    private const val MAX_SAMPLES = 20
    private val samples = ArrayDeque<TurnLatencySample>(MAX_SAMPLES + 1)

    @Synchronized
    fun record(sample: TurnLatencySample) {
        if (samples.size >= MAX_SAMPLES) {
            samples.removeFirst()
        }
        samples.addLast(sample)
    }

    @Synchronized
    fun toSummaryJson(): JSONObject {
        val count = samples.size
        val avgAsr = if (count > 0) samples.map { it.asrMs }.average().toLong() else 0L
        val avgLlm = if (count > 0) samples.map { it.llmMs }.average().toLong() else 0L
        val avgTts = if (count > 0) samples.map { it.ttsFirstAudioMs }.average().toLong() else 0L
        val avgAction = if (count > 0) samples.map { it.actionMs }.average().toLong() else 0L
        val avgTotal = if (count > 0) samples.map { it.totalMs }.average().toLong() else 0L
        val last = samples.lastOrNull()

        return JSONObject().apply {
            put("sampleCount", count)
            put("avgAsrMs", avgAsr)
            put("avgLlmMs", avgLlm)
            put("avgTtsFirstAudioMs", avgTts)
            put("avgActionMs", avgAction)
            put("avgTotalMs", avgTotal)
            put("lastProvider", last?.provider ?: "none")
            put("lastEscalated", last?.escalated ?: false)
        }
    }
}
