package com.aira.agent

import android.util.Log
import org.json.JSONArray
import org.json.JSONObject

/**
 * Opt-in local developer diagnostic logger with PII redaction and bounded ring buffer.
 * Disabled by default in production so personal messages, contacts, and emails are never
 * leaked into verbose logs.
 */
object DiagnosticLogger {
    private const val TAG = "AIRA_DIAG"
    private const val MAX_RECORDS = 30

    @Volatile
    var enabled: Boolean = false

    @Volatile
    var dryRunMode: Boolean = false

    private val records = ArrayDeque<PipelineDiagnosticRecord>(MAX_RECORDS + 1)

    private val EMAIL_REGEX = Regex("[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\\.[A-Za-z]{2,}")
    private val PHONE_REGEX = Regex("\\b\\+?\\d[\\d\\s-]{7,}\\d\\b")

    fun redact(input: String, maxLen: Int = 220): String {
        if (input.isBlank()) return ""
        return input
            .replace(EMAIL_REGEX, "<redacted-email>")
            .replace(PHONE_REGEX, "<redacted-phone>")
            .replace("\n", " ")
            .trim()
            .take(maxLen)
    }

    @Synchronized
    fun record(entry: PipelineDiagnosticRecord) {
        if (records.size >= MAX_RECORDS) {
            records.removeFirst()
        }
        records.addLast(entry)
        if (enabled) {
            Log.d(
                TAG,
                "[req=${entry.requestId}] engine=${entry.engineId} action=${entry.parsedAction} " +
                    "handler=${entry.selectedHandler} val=${entry.validationStatus} " +
                    "init=${entry.initMs}ms prompt=${entry.promptMs}ms ttft=${entry.ttftMs}ms " +
                    "inf=${entry.inferenceMs}ms tps=${"%.1f".format(entry.tokensPerSec)} " +
                    "parse=${entry.parseMs}ms act=${entry.actionMs}ms total=${entry.totalMs}ms " +
                    "mem=${entry.usedMemoryMb}MB status=${entry.finalStatus}" +
                    if (entry.errorDetail.isNotBlank()) " err=${entry.errorDetail}" else "",
            )
        }
    }

    fun logStage(requestId: String, stage: String, detail: String) {
        if (enabled) {
            Log.d(TAG, "[req=$requestId] $stage: ${redact(detail, 180)}")
        }
    }

    @Synchronized
    fun getRecordsJson(): JSONArray {
        val arr = JSONArray()
        for (r in records) {
            arr.put(
                JSONObject().apply {
                    put("requestId", r.requestId)
                    put("command", r.commandRedacted)
                    put("engineId", r.engineId)
                    put("modelInitialized", r.modelInitialized)
                    put("promptTokens", r.promptTokens)
                    put("rawOutput", r.rawOutputRedacted)
                    put("parsedAction", r.parsedAction)
                    put("validationStatus", r.validationStatus)
                    put("selectedHandler", r.selectedHandler)
                    put("initMs", r.initMs)
                    put("promptMs", r.promptMs)
                    put("ttftMs", r.ttftMs)
                    put("inferenceMs", r.inferenceMs)
                    put("parseMs", r.parseMs)
                    put("actionMs", r.actionMs)
                    put("totalMs", r.totalMs)
                    put("tokensPerSec", r.tokensPerSec)
                    put("usedMemoryMb", r.usedMemoryMb)
                    put("finalStatus", r.finalStatus)
                    put("errorDetail", r.errorDetail)
                    put("timestampMs", r.timestampMs)
                },
            )
        }
        return arr
    }

    @Synchronized
    fun clear() {
        records.clear()
    }
}

