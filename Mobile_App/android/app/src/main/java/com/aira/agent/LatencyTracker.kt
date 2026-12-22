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
    val initMs: Long = 0L,
    val promptMs: Long = 0L,
    val ttftMs: Long = 0L,
    val parseMs: Long = 0L,
    val tokensPerSec: Double = 0.0,
    val usedMemMb: Long = 0L,
)

/**
 * Detailed production telemetry tracker recording per-stage latencies across:
 * Model Init -> Prompt Build -> TTFT -> Inference (tok/s) -> JSON Parse -> Action -> Total.
 */
object LatencyTracker {
    private const val MAX_SAMPLES = 20
    private val samples = ArrayDeque<TurnLatencySample>(MAX_SAMPLES + 1)

    @Volatile
    var lastModelInitMs: Long = 0L

    fun currentUsedMemoryMb(): Long {
        val rt = Runtime.getRuntime()
        return (rt.totalMemory() - rt.freeMemory()) / (1024L * 1024L)
    }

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
        val avgPrompt = if (count > 0) samples.map { it.promptMs }.average().toLong() else 0L
        val avgTtft = if (count > 0) samples.map { it.ttftMs }.average().toLong() else 0L
        val avgParse = if (count > 0) samples.map { it.parseMs }.average().toLong() else 0L
        val tpsSamples = samples.filter { it.tokensPerSec > 0.0 }
        val avgTps = if (tpsSamples.isNotEmpty()) tpsSamples.map { it.tokensPerSec }.average() else 0.0
        val last = samples.lastOrNull()

        return JSONObject().apply {
            put("sampleCount", count)
            put("avgAsrMs", avgAsr)
            put("avgLlmMs", avgLlm)
            put("avgTtsFirstAudioMs", avgTts)
            put("avgActionMs", avgAction)
            put("avgTotalMs", avgTotal)
            put("avgPromptMs", avgPrompt)
            put("avgTtftMs", avgTtft)
            put("avgParseMs", avgParse)
            put("avgTokensPerSec", avgTps)
            put("lastModelInitMs", lastModelInitMs)
            put("usedMemMb", currentUsedMemoryMb())
            put("lastProvider", last?.provider ?: "none")
            put("lastEscalated", last?.escalated ?: false)
        }
    }
}
