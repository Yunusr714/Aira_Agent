package com.aira.agent

import android.annotation.SuppressLint
import android.content.Context
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import android.media.audiofx.AcousticEchoCanceler
import android.media.audiofx.AutomaticGainControl
import android.media.audiofx.NoiseSuppressor
import android.util.Log
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.cancelAndJoin
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch

enum class CaptureMode {
    PAUSED,
    STANDBY_WAKE,
    ACTIVE_STREAM,
    BARGE_IN,
}

/**
 * 100% On-Device Silent Voice Capture Pipeline:
 *  - AudioRecord (16 kHz / 512 samples) + Hardware NS/AEC/AGC
 *  - Audx RNNoise + WebRTC VAD + Silero DNN VAD
 *  - Spontaneous Wake Detection: Porcupine (if keyed) + Offline Vosk Wake Grammar ("Hey AIRA")
 *  - Real-time Streaming Offline ASR with live partial transcripts & full-duplex Barge-In
 */
class SilentVoiceCapture(
    private val context: Context,
    private val scope: CoroutineScope,
    private val onTranscriptReady: suspend (text: String, wavFallback: ByteArray?) -> Unit,
    private val onWakeTriggered: () -> Unit = {},
    private val onPartialTranscript: (String) -> Unit = {},
    private val onBargeIn: () -> Unit = {},
    private val onAudioLevel: (Float) -> Unit = {},
    private val onError: (String) -> Unit = {},
) {
    companion object {
        private const val SAMPLE_RATE = AudioPipelineProcessor.SAMPLE_RATE
        private const val FRAME_SAMPLES = AudioPipelineProcessor.FRAME_SAMPLES // 512 (32 ms)
        private const val PRE_ROLL_FRAMES = 24 // ~768 ms pre-roll
        private const val ONSET_FRAMES = 3 // ~96 ms speech onset
        private const val BARGE_IN_ONSET_FRAMES = 7 // ~224 ms near-field speech for barge-in
        private const val END_SILENCE_FRAMES = 34 // ~1.09 s pause ends turn without cutting mid-command
        private const val MAX_RECORD_FRAMES = 360 // ~11.5 s max clip
        private const val MIN_CLIP_FRAMES = 8 // ~256 ms min clip
        private const val TAG = "AIRA_VOICE"
    }

    private val pipeline = AudioPipelineProcessor(context)
    private val wakeEngine = WakeWordEngine(context)
    private val localAsr = LocalVoiceAsr(context)
    private var recordJob: Job? = null

    @Volatile
    private var mode: CaptureMode = CaptureMode.STANDBY_WAKE

    @Volatile
    private var running: Boolean = false

    fun setMode(newMode: CaptureMode) {
        mode = newMode
        if (newMode == CaptureMode.STANDBY_WAKE) {
            localAsr.resetWake()
        } else if (newMode == CaptureMode.ACTIVE_STREAM) {
            localAsr.startCommand()
        }
    }

    fun reloadConfig() {
        wakeEngine.initialize()
        localAsr.initialize()
    }

    fun isLocalVoiceReady(): Boolean = localAsr.isReady || wakeEngine.porcupineActive

    @SuppressLint("MissingPermission")
    fun start() {
        if (running) return
        running = true
        recordJob = scope.launch(Dispatchers.IO) {
            val minBuf = AudioRecord.getMinBufferSize(
                SAMPLE_RATE,
                AudioFormat.CHANNEL_IN_MONO,
                AudioFormat.ENCODING_PCM_16BIT,
            )
            val bufferBytes = maxOf(minBuf, FRAME_SAMPLES * 2 * 4)

            val recorder = try {
                AudioRecord(
                    MediaRecorder.AudioSource.VOICE_RECOGNITION,
                    SAMPLE_RATE,
                    AudioFormat.CHANNEL_IN_MONO,
                    AudioFormat.ENCODING_PCM_16BIT,
                    bufferBytes,
                )
            } catch (e: Exception) {
                onError("Microphone unavailable: ${e.message}")
                running = false
                return@launch
            }

            if (recorder.state != AudioRecord.STATE_INITIALIZED) {
                recorder.release()
                onError("Could not initialize silent microphone capture.")
                running = false
                return@launch
            }

            val effects = attachHardwareAudioEffects(recorder.audioSessionId)
            val noiseEnv = AiraConfigStore.getNoiseEnvironment(context)
            pipeline.initialize(noiseEnv)
            wakeEngine.initialize()
            localAsr.initialize()

            val rawFrame = ShortArray(FRAME_SAMPLES)
            val preRoll = ArrayDeque<ShortArray>(PRE_ROLL_FRAMES + 1)
            val capturedFrames = ArrayList<ShortArray>()
            val recentVadWindow = ArrayDeque<Boolean>(24)

            var noiseFloor = 180.0
            var peakInWindow = 0.0
            var inSpeech = false
            var consecutiveSpeech = 0
            var consecutiveSilence = 0
            var voicedCount = 0
            var levelFrameTick = 0
            var wakeHangover = 0
            var readErrors = 0
            var activeRecorder = recorder

            val aggressiveRoom = noiseEnv in setOf("classroom", "canteen", "outdoor")
            val minWakeRms = when (noiseEnv) {
                "canteen", "outdoor" -> 420.0
                "classroom" -> 340.0
                else -> 200.0
            }
            val wakeSnrMult = if (aggressiveRoom) 2.1 else 1.55
            val minWakeVadHits = if (aggressiveRoom) 3 else 2

            fun resetUtteranceBuffers() {
                inSpeech = false
                consecutiveSpeech = 0
                consecutiveSilence = 0
                voicedCount = 0
                capturedFrames.clear()
            }

            try {
                activeRecorder.startRecording()
                while (isActive && running) {
                    val read = activeRecorder.read(rawFrame, 0, FRAME_SAMPLES)
                    if (read <= 0) {
                        readErrors++
                        if (readErrors >= 15) {
                            readErrors = 0
                            Log.w(TAG, "AudioRecord stalled ($read); recovering capture stream")
                            try {
                                activeRecorder.stop()
                                activeRecorder.release()
                            } catch (_: Exception) {
                            }
                            kotlinx.coroutines.delay(300L)
                            val reborn = AudioRecord(
                                MediaRecorder.AudioSource.VOICE_RECOGNITION,
                                SAMPLE_RATE,
                                AudioFormat.CHANNEL_IN_MONO,
                                AudioFormat.ENCODING_PCM_16BIT,
                                bufferBytes,
                            )
                            if (reborn.state == AudioRecord.STATE_INITIALIZED) {
                                activeRecorder = reborn
                                activeRecorder.startRecording()
                            }
                        }
                        continue
                    }
                    readErrors = 0

                    val currentMode = mode
                    if (currentMode == CaptureMode.PAUSED) {
                        resetUtteranceBuffers()
                        preRoll.clear()
                        continue
                    }

                    val frame = pipeline.processFrame(rawFrame, read, noiseEnv)
                    if (recentVadWindow.size >= 24) recentVadWindow.removeFirst()
                    recentVadWindow.addLast(frame.isVadSpeech)
                    if (frame.rms > peakInWindow) peakInWindow = frame.rms

                    levelFrameTick++
                    if (currentMode == CaptureMode.ACTIVE_STREAM && levelFrameTick % 2 == 0) {
                        val normLevel = ((frame.rms - noiseFloor * 0.85) / 2000.0)
                            .toFloat()
                            .coerceIn(0f, 1f)
                        onAudioLevel(normLevel)
                    }

                    // Spontaneous On-Device Wake Word (Porcupine OR Vosk Wake Grammar gated by Silero VAD & near-field SNR)
                    if (currentMode == CaptureMode.STANDBY_WAKE && !inSpeech) {
                        if (frame.isVadSpeech || frame.rms > maxOf(160.0, noiseFloor * 1.35)) {
                            wakeHangover = 8
                        } else if (wakeHangover > 0) {
                            wakeHangover--
                        }
                        val speechActivity = wakeHangover > 0
                        var triggered = false

                        if (speechActivity && wakeEngine.porcupineActive) {
                            if (wakeEngine.processPass1(frame.cleanedPcm)) {
                                val vadHits = recentVadWindow.count { it }
                                triggered = wakeEngine.verifyPass2(vadHits, recentVadWindow.size, peakInWindow, noiseFloor)
                            }
                        }

                        if (!triggered && localAsr.isReady && speechActivity) {
                            if (localAsr.feedWakeFrame(frame.cleanedPcm)) {
                                val vadHits = recentVadWindow.count { it }
                                val rmsGate = maxOf(minWakeRms, noiseFloor * wakeSnrMult)
                                triggered = vadHits >= minWakeVadHits && peakInWindow >= rmsGate
                                Log.i(
                                    TAG,
                                    "Wake match: triggered=$triggered vadHits=$vadHits/$minWakeVadHits peak=${peakInWindow.toInt()} gate=${rmsGate.toInt()} noise=${noiseFloor.toInt()}",
                                )
                            }
                        }

                        if (triggered) {
                            peakInWindow = 0.0
                            mode = CaptureMode.ACTIVE_STREAM
                            localAsr.startCommand()
                            onWakeTriggered()
                            inSpeech = true
                            // Give a brief grace window after wake trigger so "Hey AIRA ... <pause> <command>" isn't cut off
                            consecutiveSilence = -14
                            voicedCount = ONSET_FRAMES
                            capturedFrames.clear()
                            // Feed brief post-wake frames only (last 6 frames ~192 ms) so clipped continuation is caught
                            val tailStart = maxOf(0, preRoll.size - 6)
                            preRoll.drop(tailStart).forEach { pf ->
                                capturedFrames.add(pf)
                                localAsr.feedCommandFrame(pf)
                            }
                            preRoll.clear()
                            continue
                        }
                    }

                    if (!inSpeech) {
                        if (preRoll.size >= PRE_ROLL_FRAMES) {
                            preRoll.removeFirst()
                        }
                        preRoll.addLast(frame.cleanedPcm)

                        val isBargeIn = (currentMode == CaptureMode.BARGE_IN)
                        val triggerThreshold = if (isBargeIn) {
                            maxOf(1050.0, noiseFloor * 3.8)
                        } else if (aggressiveRoom) {
                            maxOf(300.0, noiseFloor * 2.1)
                        } else {
                            maxOf(200.0, noiseFloor * 1.6)
                        }
                        val neededOnset = if (isBargeIn) BARGE_IN_ONSET_FRAMES else ONSET_FRAMES

                        // When STANDBY_WAKE already has Vosk/Porcupine active, don't record non-wake speech segments
                        val listenForFullUtterance =
                            (currentMode == CaptureMode.ACTIVE_STREAM) ||
                                isBargeIn ||
                                (!localAsr.isReady && !wakeEngine.porcupineActive)

                        if (listenForFullUtterance && frame.isVadSpeech && frame.rms > triggerThreshold) {
                            consecutiveSpeech++
                            if (consecutiveSpeech >= neededOnset) {
                                if (isBargeIn) {
                                    mode = CaptureMode.ACTIVE_STREAM
                                    onBargeIn()
                                }
                                inSpeech = true
                                consecutiveSilence = 0
                                voicedCount = consecutiveSpeech
                                capturedFrames.clear()
                                localAsr.startCommand()
                                capturedFrames.addAll(preRoll)
                                for (pf in preRoll) {
                                    localAsr.feedCommandFrame(pf)
                                }
                                preRoll.clear()
                            }
                        } else {
                            consecutiveSpeech = 0
                            if (!isBargeIn) {
                                noiseFloor = (0.96 * noiseFloor + 0.04 * frame.rms).coerceIn(90.0, 950.0)
                                peakInWindow *= 0.92
                            }
                        }
                    } else {
                        capturedFrames.add(frame.cleanedPcm)
                        if (localAsr.isReady) {
                            val partial = localAsr.feedCommandFrame(frame.cleanedPcm)
                            if (partial != null && currentMode == CaptureMode.ACTIVE_STREAM) {
                                onPartialTranscript(partial)
                            }
                        }

                        val keepThreshold = maxOf(155.0, noiseFloor * 1.35)
                        if (frame.isVadSpeech && frame.rms >= keepThreshold) {
                            voicedCount++
                            consecutiveSilence = 0
                        } else if (!frame.isVadSpeech || frame.rms < keepThreshold) {
                            consecutiveSilence++
                        }

                        if (consecutiveSilence >= END_SILENCE_FRAMES ||
                            capturedFrames.size >= MAX_RECORD_FRAMES
                        ) {
                            val text = if (localAsr.isReady && capturedFrames.size >= MIN_CLIP_FRAMES) {
                                localAsr.finishCommand()
                            } else {
                                ""
                            }
                            val wav = if (text.isBlank() && capturedFrames.size >= MIN_CLIP_FRAMES) {
                                pipeline.encodeCleanedWav(capturedFrames, voicedCount, noiseFloor)
                            } else {
                                null
                            }
                            resetUtteranceBuffers()

                            if (text.isNotBlank() || wav != null) {
                                Log.i(TAG, "Captured transcript='${text.take(80)}' wav=${wav?.size ?: 0}")
                                onTranscriptReady(text, wav)
                            }
                        }
                    }
                }
            } catch (e: Exception) {
                if (running) {
                    onError("Voice capture error: ${e.message}")
                }
            } finally {
                wakeEngine.release()
                localAsr.release()
                pipeline.release()
                releaseHardwareAudioEffects(effects)
                try {
                    activeRecorder.stop()
                } catch (_: Exception) {
                }
                activeRecorder.release()
                running = false
            }
        }
    }

    fun stop() {
        running = false
        recordJob?.cancel()
        recordJob = null
    }

    suspend fun stopAndAwait() {
        running = false
        val job = recordJob
        recordJob = null
        if (job != null) {
            try {
                job.cancelAndJoin()
            } catch (_: Exception) {
            }
        }
    }

    private data class AudioEffectsBundle(
        val ns: NoiseSuppressor?,
        val aec: AcousticEchoCanceler?,
        val agc: AutomaticGainControl?,
    )

    private fun attachHardwareAudioEffects(sessionId: Int): AudioEffectsBundle {
        val ns = try {
            if (NoiseSuppressor.isAvailable()) {
                NoiseSuppressor.create(sessionId)?.apply { enabled = true }
            } else null
        } catch (_: Exception) { null }
        val aec = try {
            if (AcousticEchoCanceler.isAvailable()) {
                AcousticEchoCanceler.create(sessionId)?.apply { enabled = true }
            } else null
        } catch (_: Exception) { null }
        val agc: AutomaticGainControl? = null // VOICE_RECOGNITION source handles gain; HW AGC pumps background noise between words
        return AudioEffectsBundle(ns, aec, agc)
    }

    private fun releaseHardwareAudioEffects(bundle: AudioEffectsBundle) {
        try { bundle.ns?.release() } catch (_: Exception) {}
        try { bundle.aec?.release() } catch (_: Exception) {}
        try { bundle.agc?.release() } catch (_: Exception) {}
    }
}
