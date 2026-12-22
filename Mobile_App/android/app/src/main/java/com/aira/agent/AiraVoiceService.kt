package com.aira.agent

import android.app.AlarmManager
import android.app.KeyguardManager
import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.IBinder
import android.os.Looper
import android.os.PowerManager
import android.os.SystemClock
import android.speech.RecognitionListener
import android.speech.RecognizerIntent
import android.speech.SpeechRecognizer
import android.speech.tts.TextToSpeech
import android.speech.tts.UtteranceProgressListener
import androidx.core.app.NotificationCompat
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import org.json.JSONObject
import java.util.Locale
import java.util.concurrent.atomic.AtomicLong

enum class AssistantPhase(val wireState: String) {
    IDLE("idle"),
    LISTENING_WAKE("listening"),
    ACTIVE_LISTEN("awake"),
    THINKING("processing"),
    EXECUTING("executing"),
    SPEAKING("speaking"),
    AWAITING_CONFIRM("awaiting_confirmation"),
    ERROR("error"),
}

/**
 * 100% On-Device Silent Always-On Foreground Service:
 *  - Spontaneous Wake Word via Vosk Wake Grammar / Porcupine + Audx RNNoise + Silero VAD
 *  - Live partial transcripts on the glowing Bixby-style bottom capsule pill
 *  - Local Gemma 3 1B agentic planning & UI-Tree/Intent execution + streaming TTS + barge-in
 *  - Handles both continuous voice AND in-app Chat bar commands seamlessly
 */
class AiraVoiceService : Service(), TextToSpeech.OnInitListener {

    companion object {
        const val CHANNEL_ID = "aira_voice_assistant_channel"
        const val NOTIF_ID = 4101
        const val ACTION_START_VOICE = "com.aira.agent.ACTION_START_VOICE"
        const val ACTION_RUN_COMMAND = "com.aira.agent.ACTION_RUN_COMMAND"
        const val ACTION_CONFIRM = "com.aira.agent.ACTION_CONFIRM"
        const val ACTION_STOP_TASK = "com.aira.agent.ACTION_STOP_TASK"
        const val ACTION_RELOAD_PIPELINE = "com.aira.agent.ACTION_RELOAD_PIPELINE"
        const val ACTION_ASSIST_TRIGGER = "com.aira.agent.ACTION_ASSIST_TRIGGER"
        const val EXTRA_COMMAND = "extra_command"
        const val EXTRA_CONFIRMED = "extra_confirmed"
        const val EXTRA_SOURCE = "extra_source"
        const val SOURCE_CHAT = "chat"
        const val SOURCE_VOICE = "voice"

        private const val ACTIVE_WINDOW_MS = 8_000L
        private const val ECHO_TAIL_GUARD_MS = 220L
        private val SENTENCE_SPLIT_REGEX = Regex("(?<=[.!?])\\s+")

        @Volatile
        var isRunning: Boolean = false
            private set

        @Volatile
        var currentState: String = AssistantPhase.IDLE.wireState
            private set

        @Volatile
        var currentMessage: String = "AIRA is off."
            private set

        @Volatile
        var lastCommand: String = ""
            private set

        @Volatile
        var pendingConfirmationPrompt: String? = null
            private set

        var statusListener: ((Boolean, String, String, String, String?) -> Unit)? = null
        var chatListener: ((type: String, text: String, metaJson: String?) -> Unit)? = null

        private val WAKE_REGEX =
            Regex("\\b(?:hey|hi|ok|hello|high)\\s+(?:a+i+r+a+|i+r+a+|a+r+a+|e+r+a+|eye\\s+ra|eye\\s+rah)\\b[,:\\s]*(.*)")
        private val GOODBYE_REGEX =
            Regex("^(?:bye|goodbye|stop|cancel|never mind|nevermind|thank you|thanks|that's all|nothing).*")
        private val BARGE_IN_STOP_REGEX =
            Regex("^(?:stop|quiet|shut up|cancel|wait|hold on)$")
        private val FILLER_NOISE_WORDS = setOf(
            "the", "a", "an", "uh", "um", "oh", "hmm", "erm", "ah", "huh",
            "mmm", "you", "it", "is", "to", "in", "of", "and", "or", "so", "mm",
            "yeah", "yep", "uhh", "umm", "hm",
        )
        private val FILLER_PHRASES = setOf(
            "uh huh", "mm hmm", "you know", "i mean", "oh no", "the the",
        )
    }

    private val mainHandler = Handler(Looper.getMainLooper())
    private val serviceScope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
    private val utteranceSeq = AtomicLong(0L)

    @Volatile
    private var activeSource: String = SOURCE_VOICE

    private var tts: TextToSpeech? = null
    private var ttsReady = false
    private var voiceMissingWarned = false

    @Volatile
    private var phase: AssistantPhase = AssistantPhase.IDLE

    @Volatile
    private var activeConversationUntil = 0L

    @Volatile
    private var lastUtteranceId: String? = null

    @Volatile
    private var commandJob: Job? = null

    @Volatile
    private var nativeAsrActive = false

    private var nativeRecognizer: SpeechRecognizer? = null

    private lateinit var runner: AgentLoopRunner
    private lateinit var overlay: AiraOverlayManager
    private lateinit var voiceCapture: SilentVoiceCapture
    private var wakeLock: PowerManager.WakeLock? = null

    private val endConvoRunnable = Runnable {
        if (isRunning && commandJob?.isActive != true && phase != AssistantPhase.AWAITING_CONFIRM) {
            activeConversationUntil = 0L
            transitionPhase(
                AssistantPhase.LISTENING_WAKE,
                "Listening silently for \"Hey AIRA\"...",
                showOverlay = false,
            )
        }
    }

    override fun onCreate() {
        super.onCreate()
        isRunning = true
        createNotificationChannel()
        startForeground(NOTIF_ID, buildNotification("Listening silently for \"Hey AIRA\"..."))

        val pm = getSystemService(Context.POWER_SERVICE) as PowerManager
        wakeLock = pm.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "aira:VoiceWakeLock").apply {
            setReferenceCounted(false)
        }

        overlay = AiraOverlayManager(this)
        tts = TextToSpeech(this, this)

        // Pre-initialize local LLM engine once in the background so first command avoids cold weight loading
        serviceScope.launch(Dispatchers.IO) {
            if (LocalLlmRouter.isAnyModelReady(this@AiraVoiceService)) {
                LocalLlmRouter.warmUp(this@AiraVoiceService)
            }
        }

        runner = AgentLoopRunner(
            context = this,
            onSpeak = { text ->
                if (activeSource == SOURCE_VOICE) {
                    speakStreamingClauses(text)
                }
            },
            onStatusUpdate = { wireState, msg, confirmPrompt ->
                val nextPhase = when (wireState) {
                    "processing" -> AssistantPhase.THINKING
                    "executing" -> AssistantPhase.EXECUTING
                    "speaking" -> AssistantPhase.SPEAKING
                    "awaiting_confirmation" -> AssistantPhase.AWAITING_CONFIRM
                    "error" -> AssistantPhase.ERROR
                    else -> AssistantPhase.ACTIVE_LISTEN
                }
                val isVoice = (activeSource == SOURCE_VOICE)
                val autoHide = if (nextPhase == AssistantPhase.ERROR) 4500L else 0L
                transitionPhase(nextPhase, msg, confirmPrompt, showOverlay = isVoice, autoHideMs = autoHide)
            },
            onChatEvent = { type, text, meta ->
                if (activeSource == SOURCE_CHAT) {
                    chatListener?.invoke(type, text, meta?.toString())
                }
            },
        )

        voiceCapture = SilentVoiceCapture(
            context = this,
            scope = serviceScope,
            onTranscriptReady = { localText, wavFallback ->
                handleLocalCapturedSpeech(localText, wavFallback)
            },
            onWakeTriggered = { handleSpontaneousWake() },
            onPartialTranscript = { partial ->
                if (isRunning && phase == AssistantPhase.ACTIVE_LISTEN) {
                    overlay.show("awake", partial, 0L)
                }
            },
            onBargeIn = { handleBargeIn() },
            onAudioLevel = { level ->
                if (phase == AssistantPhase.ACTIVE_LISTEN || phase == AssistantPhase.AWAITING_CONFIRM) {
                    overlay.updateAudioLevel(level)
                }
            },
            onError = { errMsg ->
                transitionPhase(AssistantPhase.ERROR, errMsg, showOverlay = true, autoHideMs = 4000L)
            },
        )

        if (AiraConfigStore.isAssistantEnabled(this)) {
            transitionPhase(
                AssistantPhase.LISTENING_WAKE,
                "Listening silently for \"Hey AIRA\"...",
                showOverlay = false,
            )
            voiceCapture.start()
        } else {
            transitionPhase(
                AssistantPhase.IDLE,
                "AIRA Local Agent Ready",
                showOverlay = false,
            )
        }
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        when (intent?.action) {
            ACTION_START_VOICE, null -> {
                if (AiraConfigStore.isAssistantEnabled(this)) {
                    voiceCapture.start()
                    transitionPhase(
                        AssistantPhase.LISTENING_WAKE,
                        "Listening silently for \"Hey AIRA\"...",
                        showOverlay = false,
                    )
                }
            }
            ACTION_RUN_COMMAND -> {
                val cmd = intent.getStringExtra(EXTRA_COMMAND).orEmpty()
                val src = intent.getStringExtra(EXTRA_SOURCE) ?: SOURCE_CHAT
                if (cmd.isNotBlank()) {
                    dispatchCommand(cmd, 0L, src)
                }
            }
            ACTION_CONFIRM -> {
                val approved = intent.getBooleanExtra(EXTRA_CONFIRMED, false)
                transitionPhase(
                    AssistantPhase.EXECUTING,
                    if (approved) "Confirmed." else "Cancelled.",
                    showOverlay = (activeSource == SOURCE_VOICE),
                )
                runner.resolveConfirmation(approved)
            }
            ACTION_STOP_TASK -> stopActiveInteraction()
            ACTION_RELOAD_PIPELINE -> voiceCapture.reloadConfig()
            ACTION_ASSIST_TRIGGER -> {
                AiraConfigStore.setAssistantEnabled(this, true)
                handleSpontaneousWake()
            }
        }
        return START_STICKY
    }

    override fun onTaskRemoved(rootIntent: Intent?) {
        if (AiraConfigStore.isAssistantEnabled(this)) {
            val restartIntent = Intent(applicationContext, AiraVoiceService::class.java)
            val pending = PendingIntent.getService(
                applicationContext,
                4102,
                restartIntent,
                PendingIntent.FLAG_ONE_SHOT or PendingIntent.FLAG_IMMUTABLE,
            )
            val alarm = getSystemService(Context.ALARM_SERVICE) as AlarmManager
            alarm.set(
                AlarmManager.ELAPSED_REALTIME_WAKEUP,
                SystemClock.elapsedRealtime() + 600L,
                pending,
            )
        }
        super.onTaskRemoved(rootIntent)
    }

    override fun onDestroy() {
        isRunning = false
        lastUtteranceId = null
        commandJob?.cancel()
        mainHandler.removeCallbacksAndMessages(null)
        destroyNativeRecognizerOnMain()
        voiceCapture.stop()
        LocalLlmRouter.releaseAll()
        overlay.hide()
        tts?.stop()
        tts?.shutdown()
        if (wakeLock?.isHeld == true) {
            wakeLock?.release()
        }
        serviceScope.cancel()
        transitionPhase(AssistantPhase.IDLE, "AIRA is turned off.", showOverlay = false)
        super.onDestroy()
    }

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onInit(status: Int) {
        if (status == TextToSpeech.SUCCESS) {
            tts?.language = Locale.getDefault()
            ttsReady = true
            tts?.setOnUtteranceProgressListener(object : UtteranceProgressListener() {
                override fun onStart(utteranceId: String?) {
                    voiceCapture.setMode(CaptureMode.BARGE_IN)
                }

                override fun onDone(utteranceId: String?) {
                    handleUtteranceCompleted(utteranceId)
                }

                @Deprecated("Deprecated in Java")
                override fun onError(utteranceId: String?) {
                    handleUtteranceCompleted(utteranceId)
                }
            })
        }
    }

    private fun handleSpontaneousWake() {
        if (!isRunning) return
        wakeDeviceIfLocked()
        activeConversationUntil = SystemClock.elapsedRealtime() + ACTIVE_WINDOW_MS
        scheduleConversationTimeout()
        transitionPhase(AssistantPhase.ACTIVE_LISTEN, "Listening...", showOverlay = true)
        if (SpeechRecognizer.isRecognitionAvailable(this)) {
            startNativeSpeechCommand()
        }
    }

    private fun destroyNativeRecognizerOnMain() {
        nativeAsrActive = false
        val runnable = Runnable {
            try {
                nativeRecognizer?.cancel()
                nativeRecognizer?.destroy()
            } catch (_: Throwable) {
            }
            nativeRecognizer = null
        }
        if (Looper.myLooper() == Looper.getMainLooper()) {
            runnable.run()
        } else {
            mainHandler.post(runnable)
        }
    }

    private fun resumeWakeListener() {
        if (!isRunning) return
        if (AiraConfigStore.isAssistantEnabled(this)) {
            voiceCapture.setMode(CaptureMode.STANDBY_WAKE)
            voiceCapture.start()
            transitionPhase(
                AssistantPhase.LISTENING_WAKE,
                "Listening silently for \"Hey AIRA\"...",
                showOverlay = false,
            )
        } else {
            voiceCapture.setMode(CaptureMode.PAUSED)
            transitionPhase(
                AssistantPhase.IDLE,
                "AIRA Local Agent Ready",
                showOverlay = false,
            )
        }
    }

    private fun startNativeSpeechCommand() {
        if (!isRunning || nativeAsrActive) return
        nativeAsrActive = true
        serviceScope.launch {
            voiceCapture.stopAndAwait()
            if (!isRunning || !nativeAsrActive) return@launch
            mainHandler.post {
                if (!isRunning || !nativeAsrActive) return@post
                try {
                    nativeRecognizer?.destroy()
                    val rec = SpeechRecognizer.createSpeechRecognizer(this@AiraVoiceService)
                    nativeRecognizer = rec
                    rec.setRecognitionListener(object : RecognitionListener {
                        override fun onReadyForSpeech(params: Bundle?) {}
                        override fun onBeginningOfSpeech() {}
                        override fun onRmsChanged(rmsdB: Float) {
                            val norm = ((rmsdB + 2f) / 12f).coerceIn(0.05f, 1f)
                            if (phase == AssistantPhase.ACTIVE_LISTEN || phase == AssistantPhase.AWAITING_CONFIRM) {
                                overlay.updateAudioLevel(norm)
                            }
                        }
                        override fun onBufferReceived(buffer: ByteArray?) {}
                        override fun onEndOfSpeech() {}

                        override fun onPartialResults(partialResults: Bundle?) {
                            val partial = partialResults
                                ?.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION)
                                ?.firstOrNull()
                                ?.trim()
                                .orEmpty()
                            if (partial.isNotEmpty() && isRunning &&
                                (phase == AssistantPhase.ACTIVE_LISTEN || phase == AssistantPhase.AWAITING_CONFIRM)
                            ) {
                                overlay.show(phase.wireState, partial, 0L)
                            }
                        }

                        override fun onResults(results: Bundle?) {
                            val text = results
                                ?.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION)
                                ?.firstOrNull()
                                ?.trim()
                                .orEmpty()
                            destroyNativeRecognizerOnMain()
                            serviceScope.launch {
                                if (text.isNotBlank()) {
                                    handleLocalCapturedSpeech(text, null)
                                } else {
                                    resumeWakeListener()
                                }
                            }
                        }

                        override fun onError(error: Int) {
                            android.util.Log.w("AIRA_VOICE", "SpeechRecognizer error=$error")
                            destroyNativeRecognizerOnMain()
                            if (!isRunning) return
                            if (error == SpeechRecognizer.ERROR_NO_MATCH ||
                                error == SpeechRecognizer.ERROR_SPEECH_TIMEOUT
                            ) {
                                activeConversationUntil = 0L
                                resumeWakeListener()
                            } else {
                                // Fallback to Vosk active stream if SpeechRecognizer is unavailable
                                voiceCapture.setMode(CaptureMode.ACTIVE_STREAM)
                                voiceCapture.start()
                            }
                        }

                        override fun onEvent(eventType: Int, params: Bundle?) {}
                    })

                    val intent = Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH).apply {
                        putExtra(RecognizerIntent.EXTRA_LANGUAGE_MODEL, RecognizerIntent.LANGUAGE_MODEL_FREE_FORM)
                        putExtra(RecognizerIntent.EXTRA_PARTIAL_RESULTS, true)
                        putExtra(RecognizerIntent.EXTRA_MAX_RESULTS, 1)
                        putExtra(RecognizerIntent.EXTRA_LANGUAGE, Locale.getDefault().toLanguageTag())
                        putExtra(RecognizerIntent.EXTRA_SPEECH_INPUT_COMPLETE_SILENCE_LENGTH_MILLIS, 1500L)
                        putExtra(RecognizerIntent.EXTRA_SPEECH_INPUT_POSSIBLY_COMPLETE_SILENCE_LENGTH_MILLIS, 1200L)
                    }
                    rec.startListening(intent)
                } catch (t: Throwable) {
                    android.util.Log.w("AIRA_VOICE", "SpeechRecognizer start failed: ${t.message}")
                    destroyNativeRecognizerOnMain()
                    voiceCapture.setMode(CaptureMode.ACTIVE_STREAM)
                    voiceCapture.start()
                }
            }
        }
    }

    private fun wakeDeviceIfLocked() {
        val km = getSystemService(Context.KEYGUARD_SERVICE) as? KeyguardManager
        if (km?.isKeyguardLocked == true) {
            try {
                wakeLock?.acquire(15_000L)
            } catch (_: Exception) {
            }
        }
    }

    private fun handleUtteranceCompleted(utteranceId: String?) {
        if (utteranceId == null || utteranceId != lastUtteranceId) return
        lastUtteranceId = null

        mainHandler.postDelayed({
            if (!isRunning || lastUtteranceId != null) return@postDelayed
            if (phase == AssistantPhase.AWAITING_CONFIRM) {
                transitionPhase(
                    AssistantPhase.AWAITING_CONFIRM,
                    pendingConfirmationPrompt ?: "Say Yes or Cancel",
                    pendingConfirmationPrompt,
                    showOverlay = true,
                )
                if (SpeechRecognizer.isRecognitionAvailable(this)) {
                    startNativeSpeechCommand()
                } else {
                    voiceCapture.setMode(CaptureMode.ACTIVE_STREAM)
                    voiceCapture.start()
                }
            } else if (SystemClock.elapsedRealtime() < activeConversationUntil) {
                transitionPhase(AssistantPhase.ACTIVE_LISTEN, "Listening...", showOverlay = true)
                scheduleConversationTimeout()
                if (SpeechRecognizer.isRecognitionAvailable(this)) {
                    startNativeSpeechCommand()
                } else {
                    voiceCapture.setMode(CaptureMode.ACTIVE_STREAM)
                    voiceCapture.start()
                }
            } else if (commandJob?.isActive != true) {
                resumeWakeListener()
            }
        }, ECHO_TAIL_GUARD_MS)
    }

    private fun handleBargeIn() {
        if (!isRunning) return
        lastUtteranceId = null
        mainHandler.post {
            tts?.stop()
        }
        activeConversationUntil = SystemClock.elapsedRealtime() + ACTIVE_WINDOW_MS
        scheduleConversationTimeout()
        transitionPhase(AssistantPhase.ACTIVE_LISTEN, "Listening...", showOverlay = true)
    }

    private fun stopActiveInteraction() {
        lastUtteranceId = null
        activeConversationUntil = 0L
        mainHandler.removeCallbacks(endConvoRunnable)
        destroyNativeRecognizerOnMain()
        runner.cancelActiveTask()
        commandJob?.cancel()
        commandJob = null
        mainHandler.post {
            tts?.stop()
        }
        if (wakeLock?.isHeld == true) {
            try {
                wakeLock?.release()
            } catch (_: Exception) {
            }
        }
        resumeWakeListener()
    }

    private fun speakStreamingClauses(text: String) {
        if (text.isBlank()) return
        if (!ttsReady) {
            voiceCapture.setMode(
                if (SystemClock.elapsedRealtime() < activeConversationUntil) CaptureMode.ACTIVE_STREAM else CaptureMode.STANDBY_WAKE,
            )
            return
        }
        val clauses = SENTENCE_SPLIT_REGEX.split(text.trim()).map { it.trim() }.filter { it.isNotEmpty() }
        if (clauses.isEmpty()) return

        mainHandler.post {
            voiceCapture.setMode(CaptureMode.BARGE_IN)
            clauses.forEachIndexed { idx, clause ->
                val uid = "aira_${utteranceSeq.incrementAndGet()}"
                if (idx == clauses.lastIndex) {
                    lastUtteranceId = uid
                }
                val queueMode = if (idx == 0) TextToSpeech.QUEUE_FLUSH else TextToSpeech.QUEUE_ADD
                tts?.speak(clause, queueMode, null, uid)
            }
        }
    }

    private fun scheduleConversationTimeout() {
        mainHandler.removeCallbacks(endConvoRunnable)
        val remaining = (activeConversationUntil - SystemClock.elapsedRealtime()).coerceAtLeast(1000L)
        mainHandler.postDelayed(endConvoRunnable, remaining)
    }

    private fun handleLocalCapturedSpeech(localText: String, wavFallback: ByteArray?) {
        if (!isRunning || commandJob?.isActive == true) return
        val inActiveWindow = SystemClock.elapsedRealtime() < activeConversationUntil

        if (localText.isBlank()) {
            if (!voiceCapture.isLocalVoiceReady() && wavFallback != null && !voiceMissingWarned) {
                voiceMissingWarned = true
                val msg = "Download the Offline Voice Pack in Local AI Setup so I can hear Hey AIRA without cloud keys."
                transitionPhase(AssistantPhase.ERROR, msg, showOverlay = true, autoHideMs = 5000L)
                speakStreamingClauses(msg)
            } else if (inActiveWindow) {
                transitionPhase(AssistantPhase.ACTIVE_LISTEN, "Listening...", showOverlay = true)
            }
            return
        }
        voiceMissingWarned = false

        val cleanText = localText.trim()
        android.util.Log.i("AIRA_VOICE", "Speech captured: '$cleanText' inActiveWindow=$inActiveWindow phase=$phase")
        if (isNoiseArtifact(cleanText)) {
            if (inActiveWindow) {
                activeConversationUntil = 0L
                voiceCapture.setMode(CaptureMode.STANDBY_WAKE)
                transitionPhase(
                    AssistantPhase.LISTENING_WAKE,
                    "Listening silently for \"Hey AIRA\"...",
                    showOverlay = false,
                )
            }
            return
        }

        val lower = cleanText.lowercase(Locale.getDefault())

        // 1. Voice confirmation for sensitive actions
        if (phase == AssistantPhase.AWAITING_CONFIRM) {
            val yes = lower.contains("yes") || lower.contains("confirm") || lower.contains("proceed") || lower.contains("send")
            val no = lower.contains("no") || lower.contains("cancel") || lower.contains("stop")
            if (yes || no) {
                transitionPhase(AssistantPhase.EXECUTING, if (yes && !no) "Confirmed." else "Cancelled.", showOverlay = true)
                runner.resolveConfirmation(yes && !no)
            }
            return
        }

        // 2. Strip wake prefix if spoken inside stream
        val wakeMatch = WAKE_REGEX.find(lower)
        if (wakeMatch != null) {
            wakeDeviceIfLocked()
            val commandPart = wakeMatch.groupValues[1].trim()
            if (commandPart.isEmpty()) {
                activeConversationUntil = SystemClock.elapsedRealtime() + ACTIVE_WINDOW_MS
                transitionPhase(AssistantPhase.ACTIVE_LISTEN, "Listening...", showOverlay = true)
                speakStreamingClauses("Yes?")
            } else {
                transitionPhase(AssistantPhase.THINKING, commandPart, showOverlay = true)
                dispatchCommand(commandPart, 45L, SOURCE_VOICE)
            }
            return
        }

        // 3. Follow-up or direct active command inside conversation window
        if (inActiveWindow) {
            if (GOODBYE_REGEX.matches(lower) || BARGE_IN_STOP_REGEX.matches(lower)) {
                activeConversationUntil = 0L
                mainHandler.removeCallbacks(endConvoRunnable)
                val bye = if (lower.contains("thank")) "You're welcome!" else "Okay, anytime."
                transitionPhase(AssistantPhase.SPEAKING, bye, showOverlay = true, autoHideMs = 2200L)
                speakStreamingClauses(bye)
                return
            }
            transitionPhase(AssistantPhase.THINKING, cleanText, showOverlay = true)
            dispatchCommand(cleanText, 45L, SOURCE_VOICE)
        }
    }

    private fun isNoiseArtifact(text: String): Boolean {
        val trimmed = text.trim().lowercase(Locale.getDefault())
        if (trimmed.length < 3 || trimmed.count { it.isLetterOrDigit() } < 2) return true
        if (trimmed in FILLER_PHRASES) return true
        val words = trimmed.split(Regex("\\s+")).filter { it.isNotBlank() }
        if (words.size == 1 && words[0] in FILLER_NOISE_WORDS) return true
        if (words.all { it in FILLER_NOISE_WORDS }) return true
        return false
    }

    private fun dispatchCommand(command: String, asrLatencyMs: Long, source: String) {
        if (commandJob?.isActive == true) return
        activeSource = source
        lastCommand = command
        lastUtteranceId = null
        mainHandler.removeCallbacks(endConvoRunnable)
        voiceCapture.setMode(CaptureMode.PAUSED)
        try {
            wakeLock?.acquire(60_000L)
        } catch (_: Exception) {
        }

        commandJob = serviceScope.launch {
            var outcome = ExecutionOutcome("", false)
            try {
                outcome = kotlinx.coroutines.withTimeout(50_000L) {
                    runner.executeCommand(command, asrLatencyMs, source)
                }
            } catch (_: kotlinx.coroutines.TimeoutCancellationException) {
                runner.cancelActiveTask()
                val timedOut = "That took too long, so I'm ready for your next command."
                if (source == SOURCE_CHAT) {
                    chatListener?.invoke("error", timedOut, null)
                } else {
                    speakStreamingClauses(timedOut)
                }
            } catch (_: Throwable) {
                runner.cancelActiveTask()
            } finally {
                try {
                    if (wakeLock?.isHeld == true) wakeLock?.release()
                } catch (_: Exception) {
                }

                val isVoice = (source == SOURCE_VOICE)
                activeConversationUntil = if (isVoice && outcome.continueConversation) {
                    SystemClock.elapsedRealtime() + ACTIVE_WINDOW_MS
                } else {
                    0L
                }

                if (isActive && lastUtteranceId == null && phase != AssistantPhase.AWAITING_CONFIRM) {
                    if (isVoice && outcome.continueConversation) {
                        transitionPhase(AssistantPhase.ACTIVE_LISTEN, "Listening...", showOverlay = true)
                        scheduleConversationTimeout()
                        if (SpeechRecognizer.isRecognitionAvailable(this@AiraVoiceService)) {
                            startNativeSpeechCommand()
                        } else {
                            voiceCapture.setMode(CaptureMode.ACTIVE_STREAM)
                            voiceCapture.start()
                        }
                    } else {
                        resumeWakeListener()
                    }
                }
            }
        }
    }

    private fun transitionPhase(
        next: AssistantPhase,
        message: String,
        confirmPrompt: String? = null,
        showOverlay: Boolean = false,
        autoHideMs: Long = 0L,
    ) {
        phase = next
        when (next) {
            AssistantPhase.THINKING, AssistantPhase.EXECUTING -> voiceCapture.setMode(CaptureMode.PAUSED)
            AssistantPhase.ACTIVE_LISTEN, AssistantPhase.AWAITING_CONFIRM -> {
                if (lastUtteranceId == null) voiceCapture.setMode(CaptureMode.ACTIVE_STREAM)
            }
            AssistantPhase.LISTENING_WAKE -> {
                if (lastUtteranceId == null) voiceCapture.setMode(CaptureMode.STANDBY_WAKE)
            }
            else -> {}
        }
        if (phase == AssistantPhase.ACTIVE_LISTEN || phase == AssistantPhase.AWAITING_CONFIRM) {
            overlay.updateAudioLevel(0.18f)
        }
        updateStatus(next.wireState, message, confirmPrompt)
        if (showOverlay) {
            overlay.show(next.wireState, message, autoHideMs)
        } else {
            overlay.hide()
        }
    }

    private fun updateStatus(state: String, message: String, confirmPrompt: String?) {
        currentState = state
        currentMessage = message
        pendingConfirmationPrompt = confirmPrompt
        val nm = getSystemService(NotificationManager::class.java)
        nm?.notify(NOTIF_ID, buildNotification(message))
        statusListener?.invoke(isRunning, state, message, lastCommand, confirmPrompt)
    }

    private fun createNotificationChannel() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            val ch = NotificationChannel(
                CHANNEL_ID,
                "AIRA Voice Assistant",
                NotificationManager.IMPORTANCE_LOW,
            )
            getSystemService(NotificationManager::class.java)?.createNotificationChannel(ch)
        }
    }

    private fun buildNotification(text: String): Notification {
        val openIntent = Intent(this, MainActivity::class.java)
        val pending = PendingIntent.getActivity(
            this,
            0,
            openIntent,
            PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT,
        )
        return NotificationCompat.Builder(this, CHANNEL_ID)
            .setContentTitle("AIRA Active")
            .setContentText(text)
            .setSmallIcon(android.R.drawable.ic_btn_speak_now)
            .setContentIntent(pending)
            .setOngoing(true)
            .build()
    }
}
