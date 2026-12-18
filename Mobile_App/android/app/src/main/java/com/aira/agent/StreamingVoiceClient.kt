package com.aira.agent

import android.content.Context
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.Response
import okhttp3.WebSocket
import okhttp3.WebSocketListener
import okio.ByteString
import okio.ByteString.Companion.toByteString
import org.json.JSONObject
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger

/**
 * Full-duplex WebSocket streaming client (Phase 3):
 * Streams denoised 16 kHz PCM frames during speech, delivers live partial ASR transcripts,
 * and handles barge-in cancellation + exponential backoff reconnection (Phase 6).
 */
class StreamingVoiceClient(
    private val context: Context,
    private val onPartialTranscript: (String) -> Unit,
    private val onFinalTranscript: (String) -> Unit,
    private val onTtsClause: (String) -> Unit,
) {
    private val client = OkHttpClient.Builder()
        .connectTimeout(12, TimeUnit.SECONDS)
        .readTimeout(0, TimeUnit.MILLISECONDS)
        .pingInterval(25, TimeUnit.SECONDS)
        .build()

    @Volatile
    private var socket: WebSocket? = null

    @Volatile
    var isConnected: Boolean = false
        private set

    private val connecting = AtomicBoolean(false)
    private val reconnectAttempt = AtomicInteger(0)

    @Volatile
    private var lastReconnectMs = 0L

    fun connectIfNeeded() {
        if (isConnected || connecting.get()) return
        val token = AiraConfigStore.getAuthToken(context)
        val baseUrl = AiraConfigStore.getBackendUrl(context)
        if (token.isBlank() || baseUrl.isBlank()) return

        val now = System.currentTimeMillis()
        val backoffMs = (1000L shl minOf(reconnectAttempt.get(), 4)).coerceAtMost(16_000L)
        if (now - lastReconnectMs < backoffMs) return

        val wsBase = baseUrl
            .replaceFirst("https://", "wss://")
            .replaceFirst("http://", "ws://")
            .trimEnd('/')
        val wsUrl = "$wsBase/agent/ws/converse?token=$token"

        connecting.set(true)
        lastReconnectMs = now
        val req = Request.Builder().url(wsUrl).build()
        socket = client.newWebSocket(req, object : WebSocketListener() {
            override fun onOpen(webSocket: WebSocket, response: Response) {
                isConnected = true
                connecting.set(false)
                reconnectAttempt.set(0)
            }

            override fun onMessage(webSocket: WebSocket, text: String) {
                try {
                    val obj = JSONObject(text)
                    when (obj.optString("type")) {
                        "asr_partial" -> {
                            val partial = obj.optString("text", "").trim()
                            if (partial.isNotEmpty()) onPartialTranscript(partial)
                        }
                        "asr_final" -> {
                            val fin = obj.optString("text", "").trim()
                            if (fin.isNotEmpty()) onFinalTranscript(fin)
                        }
                        "tts_chunk" -> {
                            val clause = obj.optString("text", "").trim()
                            if (clause.isNotEmpty()) onTtsClause(clause)
                        }
                    }
                } catch (_: Exception) {
                }
            }

            override fun onClosed(webSocket: WebSocket, code: Int, reason: String) {
                isConnected = false
                connecting.set(false)
            }

            override fun onFailure(webSocket: WebSocket, t: Throwable, response: Response?) {
                isConnected = false
                connecting.set(false)
                reconnectAttempt.incrementAndGet()
            }
        })
    }

    fun sendAudioStart() {
        connectIfNeeded()
        socket?.send("""{"type":"audio_start"}""")
    }

    fun sendPcmFrame(pcmBytes: ByteArray) {
        if (!isConnected) return
        socket?.send(pcmBytes.toByteString(0, pcmBytes.size))
    }

    fun sendAudioEnd() {
        if (!isConnected) return
        socket?.send("""{"type":"audio_end"}""")
    }

    fun sendBargeIn() {
        if (!isConnected) return
        socket?.send("""{"type":"barge_in"}""")
    }

    fun disconnect() {
        isConnected = false
        connecting.set(false)
        try {
            socket?.close(1000, "Service stopped")
        } catch (_: Exception) {
        }
        socket = null
    }
}
