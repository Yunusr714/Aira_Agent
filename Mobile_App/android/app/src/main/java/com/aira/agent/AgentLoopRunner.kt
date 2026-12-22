package com.aira.agent

import android.app.KeyguardManager
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.net.Uri
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.delay
import org.json.JSONArray
import org.json.JSONObject

data class ExecutionOutcome(
    val spokenResponse: String,
    val continueConversation: Boolean,
)

/**
 * 100% On-Device Local Agent Loop Runner:
 *  - Hybrid fast-path for instant device utility replies (time, date, battery, navigation)
 *  - Local Gemma 3 1B for conversational chat & multi-step UI Tree + Intent execution
 *  - Rolling 5-task episodic memory on-device (clears after 5 tasks, starts fresh on 6th)
 *  - Strict permitted-app allowlist across BOTH user and system APKs (Gmail, Camera, etc.)
 *  - Live AiraChatEvent emissions for Bixby/Skydive-style interactive chat & Confirm/Cancel cards
 */
class AgentLoopRunner(
    private val context: Context,
    private val onSpeak: (String) -> Unit,
    private val onStatusUpdate: (state: String, message: String, confirmationPrompt: String?) -> Unit,
    private val onChatEvent: (type: String, text: String, meta: JSONObject?) -> Unit = { _, _, _ -> },
) {
    private val conversationHistory = ArrayDeque<Pair<String, String>>(10)
    private val localTaskMemory = ArrayDeque<String>(6)

    @Volatile
    private var pendingConfirmation: CompletableDeferred<Boolean>? = null

    @Volatile
    private var activeRequest: RequestContext? = null

    @Volatile
    private var lastEmailDraft: EmailDraftContext? = null

    fun resolveConfirmation(approved: Boolean) {
        pendingConfirmation?.complete(approved)
        pendingConfirmation = null
    }

    fun cancelActiveTask() {
        activeRequest?.cancel()
        pendingConfirmation?.cancel()
        pendingConfirmation = null
    }

    suspend fun executeCommand(
        rawCommand: String,
        asrLatencyMs: Long = 0L,
        source: String = "voice",
    ): ExecutionOutcome {
        val turnStartMs = System.currentTimeMillis()
        val isChat = (source == "chat")
        val command = rawCommand.trim()
        if (command.isEmpty()) {
            return ExecutionOutcome("", false)
        }

        // Cancel any previous still-running request so old callbacks cannot contaminate this turn
        activeRequest?.cancel()
        val reqCtx = RequestContext(command = command, source = source, startedAtMs = turnStartMs)
        activeRequest = reqCtx

        fun emitChat(type: String, text: String, meta: JSONObject? = null) {
            if (isChat && !reqCtx.isCancelled()) onChatEvent(type, text, meta)
        }

        fun speakVoice(text: String) {
            if (!isChat && !reqCtx.isCancelled()) onSpeak(text)
        }

        fun updateStatus(phase: String, message: String, confirmPrompt: String? = null) {
            if (!reqCtx.isCancelled()) onStatusUpdate(phase, message, confirmPrompt)
        }

        emitChat("user", command)
        val isLocked = isDeviceLocked()

        // Step 1: Zero-latency local device utility fast-path (time, date, battery, nav, greetings)
        if (AiraConfigStore.isHybridMode(context)) {
            val local = LocalIntentEngine.tryHandle(
                context = context,
                rawCommand = command,
                allowLocalAppLaunch = !LocalLlmRouter.isAnyModelReady(context),
            )
            if (local.handled) {
                if (isLocked && local.launchedPackage.isNotBlank()) {
                    val lockMsg = "Your phone is locked. Please unlock it first so I can open that app safely."
                    updateStatus("speaking", lockMsg)
                    emitChat("assistant", lockMsg)
                    speakVoice(lockMsg)
                    return ExecutionOutcome(lockMsg, false)
                }
                recordTurn(command, local.spokenResponse)
                recordTaskMemory(command, local.spokenResponse)
                updateStatus("speaking", local.spokenResponse)
                emitChat("assistant", local.spokenResponse)
                speakVoice(local.spokenResponse)
                LatencyTracker.record(
                    TurnLatencySample(
                        asrMs = asrLatencyMs,
                        llmMs = 0L,
                        ttsFirstAudioMs = System.currentTimeMillis() - turnStartMs,
                        actionMs = 0L,
                        totalMs = System.currentTimeMillis() - turnStartMs,
                        provider = "local_fast_path",
                        escalated = false,
                        usedMemMb = LatencyTracker.currentUsedMemoryMb(),
                    ),
                )
                return ExecutionOutcome(local.spokenResponse, local.continueConversation)
            }
        }

        val installedSummary = buildPermittedAppsSnapshot()
        val allowedSet = AiraConfigStore.getPermittedPackages(context)

        // Step 2: Fast zero-overhead direct routing for explicit structured commands
        // (avoids wasting 10-20s on a Stage-1 intent LLM call when app/action/params are already explicit!)
        val directPlan = tryExtractExplicitPlan(command, lastEmailDraft)
        if (directPlan != null) {
            if (!LocalLlmRouter.isAnyModelReady(context) && directPlan.action == ActionId.DRAFT_EMAIL && directPlan.generateContent) {
                val emailOutcome = tryHandleEmailTask(
                    command = command,
                    isLocked = isLocked,
                    installedSummary = installedSummary,
                    allowedSet = allowedSet,
                    isChat = isChat,
                    asrLatencyMs = asrLatencyMs,
                    turnStartMs = turnStartMs,
                )
                if (emailOutcome != null) return emailOutcome
            }
            if (directPlan.action == ActionId.PREPARE_WHATSAPP_MESSAGE) {
                lastEmailDraft = null
            }
            val directOutcome = executeValidatedPlan(
                plan = directPlan,
                reqCtx = reqCtx,
                command = command,
                allowedSet = allowedSet,
                isLocked = isLocked,
                isChat = isChat,
                asrLatencyMs = asrLatencyMs,
                turnStartMs = turnStartMs,
                intentRaw = RawInferenceResult(text = "direct_route", engineId = "fast_router"),
                intentParseMs = 0L,
                intentValidationStatus = "direct_ok",
                emitChat = ::emitChat,
                speakVoice = ::speakVoice,
                updateStatus = ::updateStatus,
            )
            if (directOutcome != null) return directOutcome
        }

        if (!LocalLlmRouter.isAnyModelReady(context)) {
            val emailOutcome = tryHandleEmailTask(
                command = command,
                isLocked = isLocked,
                installedSummary = installedSummary,
                allowedSet = allowedSet,
                isChat = isChat,
                asrLatencyMs = asrLatencyMs,
                turnStartMs = turnStartMs,
            )
            if (emailOutcome != null) {
                return emailOutcome
            }
            val msg = "Download Gemma 3 1B or Qwen 3.5 2B in Setup to run full AI chat & multi-app automation."
            updateStatus("error", msg)
            emitChat("error", msg)
            speakVoice(msg)
            return ExecutionOutcome(msg, false)
        }

        // Step 3: Fast Universal App Launch & Shortcuts (YouTube play/search, Maps, any installed app) — 0 LLM calls!
        var effectiveCommand = command
        val appSetup = prepareTargetAppContext(
            command = command,
            isLocked = isLocked,
            allowedSet = allowedSet,
            isChat = isChat,
            asrLatencyMs = asrLatencyMs,
            turnStartMs = turnStartMs,
        )
        if (appSetup.outcome != null) {
            return appSetup.outcome
        }
        if (appSetup.remainingSubtask.isNotBlank()) {
            effectiveCommand = appSetup.remainingSubtask
        } else {
            // Step 4: General Questions / Conversational Explanations via clean plain-text local LLM Q&A
            if (isGeneralQuestion(command)) {
                updateStatus("processing", "Thinking locally...")
                val llmStartMs = System.currentTimeMillis()
                val needsCtx = hasContextReference(command)
                val answer = LocalLlmRouter.answerQuestionClean(
                    context = context,
                    question = command,
                    memorySummary = if (needsCtx) localTaskMemory.joinToString(" | ") else "",
                    chatSummary = if (needsCtx) formatRecentChat() else "",
                )
                val llmMs = System.currentTimeMillis() - llmStartMs
                recordTurn(command, answer)
                recordTaskMemory(command, answer)
                updateStatus("speaking", answer)
                emitChat("assistant", answer)
                speakVoice(answer)
                LatencyTracker.record(
                    TurnLatencySample(
                        asrMs = asrLatencyMs,
                        llmMs = llmMs,
                        ttsFirstAudioMs = System.currentTimeMillis() - turnStartMs,
                        actionMs = 0L,
                        totalMs = System.currentTimeMillis() - turnStartMs,
                        provider = LocalLlmRouter.activeModelId(context),
                        escalated = false,
                        usedMemMb = LatencyTracker.currentUsedMemoryMb(),
                    ),
                )
                return ExecutionOutcome(answer, true)
            }

            // Step 5: Ambiguous/unseen commands use compact Stage-1 LLM Intent Understanding -> ActionDispatcher
            updateStatus("processing", "Understanding your request...")
            val intentResult = IntentAndContentEngine.classifyIntent(
                context = context,
                reqCtx = reqCtx,
                previousEmail = lastEmailDraft,
            )
            if (reqCtx.isCancelled()) {
                return ExecutionOutcome("", false)
            }
            val plan = intentResult.plan
            if (plan != null) {
                val res = executeValidatedPlan(
                    plan = plan,
                    reqCtx = reqCtx,
                    command = command,
                    allowedSet = allowedSet,
                    isLocked = isLocked,
                    isChat = isChat,
                    asrLatencyMs = asrLatencyMs,
                    turnStartMs = turnStartMs,
                    intentRaw = intentResult.rawInference,
                    intentParseMs = intentResult.parseTimeMs,
                    intentValidationStatus = intentResult.validationStatus,
                    emitChat = ::emitChat,
                    speakVoice = ::speakVoice,
                    updateStatus = ::updateStatus,
                )
                if (res != null) return res
            } else {
                DiagnosticLogger.record(
                    PipelineDiagnosticRecord(
                        requestId = reqCtx.requestId,
                        commandRedacted = DiagnosticLogger.redact(command),
                        engineId = intentResult.rawInference.engineId,
                        modelInitialized = LocalLlmRouter.isActiveEngineInitialized(context),
                        promptTokens = intentResult.rawInference.promptTokens,
                        rawOutputRedacted = DiagnosticLogger.redact(intentResult.rawInference.text),
                        parsedAction = "NONE",
                        validationStatus = intentResult.validationStatus,
                        selectedHandler = "FallbackUiLoop",
                        initMs = intentResult.rawInference.initTimeMs,
                        promptMs = intentResult.rawInference.promptBuildMs,
                        ttftMs = intentResult.rawInference.ttftMs,
                        inferenceMs = intentResult.rawInference.inferenceTimeMs,
                        parseMs = intentResult.parseTimeMs,
                        actionMs = 0L,
                        totalMs = System.currentTimeMillis() - turnStartMs,
                        tokensPerSec = intentResult.rawInference.tokensPerSecond,
                        usedMemoryMb = LatencyTracker.currentUsedMemoryMb(),
                        finalStatus = "intent_validation_failed",
                        errorDetail = intentResult.errorDetail,
                    ),
                )
            }
        }

        val history = JSONArray()
        val permittedCsv = buildPermittedAppsCsv(installedSummary, effectiveCommand)
        var userConfirmed = false
        var stepIdx = 0
        var lastActionSignature = ""
        var repeatedCount = 0
        var prematureDoneRetries = 0
        var totalLlmMs = 0L
        var totalActionMs = 0L
        val needsContext = hasContextReference(effectiveCommand)

        while (AiraVoiceService.isRunning && stepIdx < 10) {
            stepIdx++
            val a11y = AiraAccessibilityService.instance
            val tree = a11y?.captureUiTree()
            val currentPkg = tree?.currentPackage.orEmpty()
            val nodesJson = tree?.nodesJson ?: JSONArray()
            val compactTree = tree?.compactInteractiveText?.ifBlank { tree.compactText }.orEmpty()

            // Deterministic fast-path for common in-app UI tasks (e.g. WhatsApp top/named chat, YouTube first video)
            if (a11y != null && nodesJson.length() > 0 && history.length() == 0) {
                val shortcutOutcome = tryDeterministicUiShortcut(
                    command = effectiveCommand,
                    currentPkg = currentPkg,
                    nodesJson = nodesJson,
                    a11y = a11y,
                    isChat = isChat,
                    asrLatencyMs = asrLatencyMs,
                    turnStartMs = turnStartMs,
                )
                if (shortcutOutcome != null) {
                    return shortcutOutcome
                }
            }

            onStatusUpdate(
                "processing",
                if (stepIdx == 1) "Thinking locally..." else "Inspecting screen...",
                null,
            )

            val llmStartMs = System.currentTimeMillis()
            val decision = LocalLlmRouter.planLocalStep(
                context = context,
                command = effectiveCommand,
                currentPkg = currentPkg,
                compactUiTree = compactTree,
                permittedAppsCsv = permittedCsv,
                historySummary = history.toString(),
                memorySummary = if (needsContext) localTaskMemory.joinToString(" | ") else "",
                chatSummary = if (needsContext) formatRecentChat() else "",
                confirmed = userConfirmed,
                stepIdx = stepIdx,
            )
            totalLlmMs += (System.currentTimeMillis() - llmStartMs)

            val action = decision.action
            val spoken = decision.spokenResponse
            val targetId = decision.targetId
            val textInput = decision.textInput
            val pkgName = resolveTargetPackage(
                rawPkg = decision.packageName,
                action = action,
                textInput = textInput,
                command = effectiveCommand,
                installedSummary = installedSummary,
                allowedSet = allowedSet,
            )
            val direction = decision.direction
            val submitInput = decision.submit
            val confirmPrompt = decision.confirmationPrompt.ifBlank { spoken }
            val continueConvo = decision.continueConversation

            // Strict local app allowlist guard after alias resolution
            if (action in setOf("open_app", "open_uri") && pkgName.isNotBlank()) {
                if (allowedSet.isNotEmpty() && pkgName !in allowedSet) {
                    val denied = "$pkgName is not permitted. Enable it in the Permissions screen."
                    onStatusUpdate("error", denied, null)
                    emitChat("error", denied)
                    speakVoice(denied)
                    return ExecutionOutcome(denied, false)
                }
            }

            // Lock-screen privacy guard
            if (isLocked && action in setOf("open_app", "open_uri", "tap", "type", "confirm_required")) {
                val lockMsg = "Your phone is locked. Unlock it first so I can control your apps safely."
                recordTurn(command, lockMsg)
                onStatusUpdate("speaking", lockMsg, null)
                emitChat("assistant", lockMsg)
                speakVoice(lockMsg)
                return ExecutionOutcome(lockMsg, false)
            }

            if (action == "confirm_required") {
                val prompt = confirmPrompt.ifBlank { "Should I proceed with $command?" }
                val meta = JSONObject().apply {
                    put("app", pkgName.ifBlank { currentPkg })
                    put("action", "confirm_required")
                    if (textInput.isNotBlank()) put("previewText", textInput)
                    put("command", command)
                }
                emitChat("confirm_card", prompt, meta)
                onStatusUpdate("awaiting_confirmation", prompt, prompt)
                speakVoice(prompt)

                val deferred = CompletableDeferred<Boolean>()
                pendingConfirmation = deferred
                val approved = try {
                    deferred.await()
                } catch (ce: CancellationException) {
                    pendingConfirmation = null
                    throw ce
                }
                if (!approved) {
                    val cancelled = "Okay, cancelled."
                    recordTurn(command, cancelled)
                    onStatusUpdate("speaking", cancelled, null)
                    emitChat("assistant", cancelled)
                    speakVoice(cancelled)
                    return ExecutionOutcome(cancelled, false)
                }
                userConfirmed = true
                continue
            }

            if (action == "done") {
                if (history.length() == 0 && prematureDoneRetries < 1 && isActionCommand(effectiveCommand) && nodesJson.length() > 0) {
                    prematureDoneRetries++
                    history.put(
                        JSONObject().apply {
                            put("step", stepIdx)
                            put("action", "ignored_premature_done")
                            put("result", "You have not tapped or typed anything yet. Pick a target_id from UI_TREE to complete: $effectiveCommand")
                        },
                    )
                    continue
                }
                val finalReply = spoken.ifBlank { "Done." }
                recordTurn(command, finalReply)
                recordTaskMemory(command, finalReply)
                onStatusUpdate("speaking", finalReply, null)
                emitChat("assistant", finalReply)
                speakVoice(finalReply)
                LatencyTracker.record(
                    TurnLatencySample(
                        asrMs = asrLatencyMs,
                        llmMs = totalLlmMs,
                        ttsFirstAudioMs = System.currentTimeMillis() - turnStartMs,
                        actionMs = totalActionMs,
                        totalMs = System.currentTimeMillis() - turnStartMs,
                        provider = "gemma_local",
                        escalated = false,
                    ),
                )
                return ExecutionOutcome(finalReply, continueConvo)
            }

            if (action == "fail") {
                val reply = spoken.ifBlank { "I could not complete that task." }
                recordTurn(command, reply)
                onStatusUpdate("error", reply, null)
                emitChat("error", reply)
                speakVoice(reply)
                return ExecutionOutcome(reply, false)
            }

            // Guard against infinite identical repeats
            val beforeScreenSig = computeScreenSignature(currentPkg, nodesJson)
            val signature = "$beforeScreenSig|$action|$targetId|$textInput|$pkgName"
            if (signature == lastActionSignature) {
                repeatedCount++
                if (repeatedCount >= 3) {
                    val stuckMsg = "The screen didn't respond to that step. Would you like me to try another action?"
                    recordTurn(command, stuckMsg)
                    onStatusUpdate("speaking", stuckMsg, null)
                    emitChat("assistant", stuckMsg)
                    speakVoice(stuckMsg)
                    return ExecutionOutcome(stuckMsg, true)
                }
            } else {
                lastActionSignature = signature
                repeatedCount = 0
            }

            if (a11y == null && action in setOf("tap", "type", "scroll", "back", "home")) {
                val msg = "Please enable AIRA Accessibility Service in Permissions to control apps."
                onStatusUpdate("error", msg, null)
                emitChat("error", msg)
                speakVoice(msg)
                return ExecutionOutcome(msg, false)
            }

            val stepLabel = spoken.ifBlank { "Running $action..." }
            onStatusUpdate("executing", stepLabel, null)
            emitChat("step", stepLabel, JSONObject().put("action", action))

            val actionStartMs = System.currentTimeMillis()
            val targetLabel = findNodeLabel(nodesJson, targetId)
            val alreadyInFg = (action == "open_app" && pkgName.isNotBlank() && pkgName == currentPkg)

            val executed = when (action) {
                "open_app" -> when {
                    alreadyInFg -> true
                    a11y != null -> a11y.launchApp(pkgName)
                    else -> AppIntentToolbox.launchPermittedApp(context, pkgName)
                }
                "open_uri" -> AppIntentToolbox.executeUri(context, textInput, pkgName)
                "tap" -> targetId != null && (a11y?.tapNode(targetId) ?: false)
                "type" -> a11y?.typeText(targetId, textInput, submitInput) ?: false
                "scroll" -> a11y?.scrollScreen(direction) ?: false
                "back" -> a11y?.navigateBack() ?: false
                "home" -> a11y?.navigateHome() ?: false
                else -> false
            }

            val screenChanged = if (executed && a11y != null) {
                waitForScreenChange(a11y, beforeScreenSig, action)
            } else {
                false
            }
            totalActionMs += (System.currentTimeMillis() - actionStartMs)

            val diffTag = if (screenChanged) "screen_changed" else "screen_unchanged"
            val resultDesc = when {
                alreadyInFg -> "already_open"
                executed && targetLabel.isNotBlank() -> "$action '$targetLabel' -> $diffTag"
                executed -> "$action -> $diffTag"
                else -> "failed ($action)"
            }

            history.put(
                JSONObject().apply {
                    put("step", stepIdx)
                    put("action", action)
                    if (targetId != null) put("target_id", targetId)
                    if (textInput.isNotBlank()) put("text_input", textInput)
                    if (pkgName.isNotBlank()) put("package_name", pkgName)
                    put("result", resultDesc)
                },
            )
        }

        val doneMsg = "Finished the steps on screen. Let me know what you'd like next."
        onStatusUpdate("speaking", doneMsg, null)
        if (isChat) onChatEvent("assistant", doneMsg, null) else onSpeak(doneMsg)
        return ExecutionOutcome(doneMsg, !isChat)
    }

    /**
     * Zero-latency structural parser for clearly explicit commands so simple actions
     * (email draft, WhatsApp send/tell with exact message, flashlight, alarm, email follow-up)
     * never wait 10-20s for a redundant Stage-1 intent LLM call.
     */
    private fun tryExtractExplicitPlan(
        command: String,
        previousEmail: EmailDraftContext?,
    ): CommandIntentPlan? {
        val norm = normalizeSpokenEmail(command.trim())
        val low = norm.lowercase()

        // 1. Explicit Email follow-up ("make it more professional", "rewrite that email")
        if (previousEmail != null && LlmOutputValidator.isEmailFollowUp(norm)) {
            return CommandIntentPlan(
                action = ActionId.DRAFT_EMAIL,
                recipient = previousEmail.recipient,
                purpose = previousEmail.purpose,
                generateContent = true,
            )
        }

        // 2. Explicit Flashlight command
        val flashMatch = Regex("\\b(turn\\s+on|switch\\s+on|enable|turn\\s+off|switch\\s+off|disable|toggle)\\s+(?:the\\s+)?(?:flashlight|torch)\\b", RegexOption.IGNORE_CASE).find(norm)
            ?: Regex("\\b(?:flashlight|torch)\\s+(on|off)\\b", RegexOption.IGNORE_CASE).find(norm)
        if (flashMatch != null) {
            val word = flashMatch.groupValues[1].lowercase()
            val state = when {
                word.contains("on") || word == "enable" -> "on"
                word.contains("off") || word == "disable" -> "off"
                else -> "toggle"
            }
            return CommandIntentPlan(action = ActionId.TOGGLE_FLASHLIGHT, state = state)
        }

        // 3. Explicit WhatsApp Message command ("send a whatsapp message to X saying Y", "tell X on whatsapp Y")
        if (low.contains("whatsapp") || low.contains("watsapp") || low.contains("whatsap")) {
            val waSendWithMsg = Regex(
                "(?:send|write|prepare|draft|text)\\s+(?:a\\s+)?(?:whatsapp\\s+)?(?:message\\s+)?(?:to\\s+)?([a-zA-Z0-9 ._'+-]+?)\\s+(?:on\\s+whatsapp\\s+)?(?:saying|that|with\\s+message|message)\\s+(.+)$",
                RegexOption.IGNORE_CASE,
            ).find(norm)
            if (waSendWithMsg != null) {
                val rec = waSendWithMsg.groupValues[1]
                    .replace(Regex("\\b(?:on\\s+whatsapp|whatsapp|please|a\\s+message)\\b", RegexOption.IGNORE_CASE), "")
                    .trim()
                val msg = waSendWithMsg.groupValues[2].trim()
                if (rec.isNotBlank() && msg.isNotBlank() && !low.contains("top chat") && !low.contains("first chat")) {
                    return CommandIntentPlan(
                        action = ActionId.PREPARE_WHATSAPP_MESSAGE,
                        recipient = rec,
                        message = msg,
                        generateContent = false,
                        wantsSend = true,
                    )
                }
            }

            val waTell = Regex(
                "tell\\s+([a-zA-Z0-9 ._'+-]+?)\\s+(?:on\\s+whatsapp\\s+)(?:that\\s+)?(.+)$",
                RegexOption.IGNORE_CASE,
            ).find(norm)
            if (waTell != null) {
                val rec = waTell.groupValues[1].trim()
                val msg = waTell.groupValues[2].trim()
                if (rec.isNotBlank() && msg.isNotBlank()) {
                    return CommandIntentPlan(
                        action = ActionId.PREPARE_WHATSAPP_MESSAGE,
                        recipient = rec,
                        message = msg,
                        generateContent = false,
                        wantsSend = true,
                    )
                }
            }

            val waGenerate = Regex(
                "(?:write|generate|draft|prepare)\\s+(?:a\\s+)?(.+?)\\s+(?:for|to)\\s+([a-zA-Z0-9 ._'+-]+?)\\s+(?:and\\s+(?:prepare|send)\\s+(?:it\\s+)?)?(?:on|in)\\s+whatsapp$",
                RegexOption.IGNORE_CASE,
            ).find(norm)
            if (waGenerate != null) {
                val purpose = waGenerate.groupValues[1].trim()
                val rec = waGenerate.groupValues[2].trim()
                if (rec.isNotBlank() && purpose.isNotBlank()) {
                    return CommandIntentPlan(
                        action = ActionId.PREPARE_WHATSAPP_MESSAGE,
                        recipient = rec,
                        purpose = purpose,
                        generateContent = true,
                    )
                }
            }
            return null
        }

        // 4. Explicit Email Draft / Send command (must NOT mention WhatsApp)
        val emailMatch = Regex("[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\\.[A-Za-z]{2,}").find(norm)
        val isEmailIntent = emailMatch != null ||
            ((low.contains("email") || low.contains("gmail")) &&
                (low.contains("draft") || low.contains("send") || low.contains("compose") || low.contains("write")))
        if (isEmailIntent) {
            val recipient = emailMatch?.value.orEmpty()
            val subjMatch = Regex("subject\\s+([^,;]+?)(?:\\s+(?:saying|body|message|content)\\s+|$)", RegexOption.IGNORE_CASE).find(norm)
            val wantsSend = low.contains("send") && !low.contains("draft only") && !low.startsWith("draft")
            return CommandIntentPlan(
                action = ActionId.DRAFT_EMAIL,
                recipient = recipient,
                subject = subjMatch?.groupValues?.get(1)?.trim().orEmpty(),
                purpose = norm,
                generateContent = true,
                wantsSend = wantsSend,
            )
        }

        return null
    }

    private suspend fun executeValidatedPlan(
        plan: CommandIntentPlan,
        reqCtx: RequestContext,
        command: String,
        allowedSet: Set<String>,
        isLocked: Boolean,
        isChat: Boolean,
        asrLatencyMs: Long,
        turnStartMs: Long,
        intentRaw: RawInferenceResult,
        intentParseMs: Long,
        intentValidationStatus: String,
        emitChat: (String, String, JSONObject?) -> Unit,
        speakVoice: (String) -> Unit,
        updateStatus: (String, String, String?) -> Unit,
    ): ExecutionOutcome? {
        var totalInitMs = intentRaw.initTimeMs
        var totalPromptMs = intentRaw.promptBuildMs
        val totalTtftMs = intentRaw.ttftMs
        var totalInfMs = intentRaw.inferenceTimeMs
        var totalParseMs = intentParseMs
        var totalOutTokens = intentRaw.approxOutputTokens

        var generatedEmail: GeneratedEmail? = null
        var resolvedWaMessage = plan.message
        var contentValidationStatus = "ok"

        // Stage 2: Dedicated content generation ONLY when required
        if (plan.action == ActionId.DRAFT_EMAIL) {
            if (plan.generateContent || plan.subject.isBlank() || plan.message.isBlank()) {
                if (!LocalLlmRouter.isAnyModelReady(context)) {
                    return null
                }
                updateStatus("processing", "Generating email content locally...", null)
                emitChat("step", "Generating email content locally...", null)
                val emailRes = IntentAndContentEngine.generateEmail(
                    context = context,
                    reqCtx = reqCtx,
                    recipient = ActionDispatcher.normalizeSpokenEmail(plan.recipient),
                    purpose = plan.purpose.ifBlank { command },
                    previousEmail = lastEmailDraft,
                )
                totalInitMs += emailRes.rawInference.initTimeMs
                totalPromptMs += emailRes.rawInference.promptBuildMs
                totalInfMs += emailRes.rawInference.inferenceTimeMs
                totalParseMs += emailRes.parseTimeMs
                totalOutTokens += emailRes.rawInference.approxOutputTokens
                contentValidationStatus = emailRes.validationStatus

                updateStatus("processing", "Validating generated email...", null)
                generatedEmail = emailRes.email
                if (generatedEmail != null) {
                    lastEmailDraft = EmailDraftContext(
                        recipient = ActionDispatcher.normalizeSpokenEmail(plan.recipient),
                        subject = generatedEmail.subject,
                        body = generatedEmail.body,
                        purpose = plan.purpose.ifBlank { command },
                    )
                }
            } else {
                val err = LlmOutputValidator.validateEmailDraft(plan.subject, plan.message, command)
                if (err == null) {
                    generatedEmail = GeneratedEmail(plan.subject, plan.message)
                    lastEmailDraft = EmailDraftContext(
                        recipient = ActionDispatcher.normalizeSpokenEmail(plan.recipient),
                        subject = plan.subject,
                        body = plan.message,
                        purpose = plan.purpose.ifBlank { command },
                    )
                } else {
                    contentValidationStatus = err
                }
            }
        } else if (plan.action == ActionId.PREPARE_WHATSAPP_MESSAGE) {
            lastEmailDraft = null
            if (plan.generateContent && plan.message.isBlank()) {
                if (!LocalLlmRouter.isAnyModelReady(context)) {
                    return ExecutionOutcome("Please download a local model in Setup to generate WhatsApp messages.", false)
                }
                updateStatus("processing", "Drafting WhatsApp message...", null)
                emitChat("step", "Drafting WhatsApp message...", null)
                val msgRes = IntentAndContentEngine.generateWhatsAppMessage(
                    context = context,
                    reqCtx = reqCtx,
                    recipient = plan.recipient,
                    purpose = plan.purpose.ifBlank { command },
                )
                totalInitMs += msgRes.rawInference.initTimeMs
                totalPromptMs += msgRes.rawInference.promptBuildMs
                totalInfMs += msgRes.rawInference.inferenceTimeMs
                totalParseMs += msgRes.parseTimeMs
                totalOutTokens += msgRes.rawInference.approxOutputTokens
                contentValidationStatus = msgRes.validationStatus
                resolvedWaMessage = msgRes.message.orEmpty()
            }
        } else if (!LlmOutputValidator.isEmailFollowUp(command)) {
            lastEmailDraft = null
        }

        if (reqCtx.isCancelled()) return ExecutionOutcome("", false)

        val handlerName = ActionDispatcher.handlerNameFor(plan.action)
        if (DiagnosticLogger.dryRunMode) {
            val tps = if (totalInfMs > 0) (totalOutTokens * 1000.0) / totalInfMs.toDouble() else 0.0
            DiagnosticLogger.record(
                PipelineDiagnosticRecord(
                    requestId = reqCtx.requestId,
                    commandRedacted = DiagnosticLogger.redact(command),
                    engineId = intentRaw.engineId,
                    modelInitialized = LocalLlmRouter.isActiveEngineInitialized(context),
                    promptTokens = intentRaw.promptTokens,
                    rawOutputRedacted = DiagnosticLogger.redact(intentRaw.text),
                    parsedAction = plan.action.name,
                    validationStatus = "$intentValidationStatus/$contentValidationStatus",
                    selectedHandler = handlerName,
                    initMs = totalInitMs,
                    promptMs = totalPromptMs,
                    ttftMs = totalTtftMs,
                    inferenceMs = totalInfMs,
                    parseMs = totalParseMs,
                    actionMs = 0L,
                    totalMs = System.currentTimeMillis() - turnStartMs,
                    tokensPerSec = tps,
                    usedMemoryMb = LatencyTracker.currentUsedMemoryMb(),
                    finalStatus = "dry_run",
                ),
            )
            val dryMsg = "Diagnostic dry-run: action=${plan.action.name}, handler=$handlerName, validation=$contentValidationStatus."
            updateStatus("speaking", dryMsg, null)
            emitChat("assistant", dryMsg, null)
            return ExecutionOutcome(dryMsg, true)
        }

        val actStart = System.currentTimeMillis()
        val dispatchRes = ActionDispatcher.dispatch(
            context = context,
            plan = plan,
            allowedSet = allowedSet,
            isLocked = isLocked,
            emailDraft = generatedEmail,
            resolvedMessage = resolvedWaMessage,
            onStatus = { phase, msg -> updateStatus(phase, msg, null) },
            onStep = { stepMsg -> emitChat("step", stepMsg, null) },
            onConfirm = { appLabel, prompt, preview ->
                val meta = JSONObject().apply {
                    put("app", appLabel)
                    put("action", "confirm_required")
                    if (preview.isNotBlank()) put("previewText", preview)
                    put("command", command)
                }
                emitChat("confirm_card", prompt, meta)
                updateStatus("awaiting_confirmation", prompt, prompt)
                speakVoice(prompt)
                val deferred = CompletableDeferred<Boolean>()
                pendingConfirmation = deferred
                try {
                    deferred.await()
                } catch (ce: CancellationException) {
                    pendingConfirmation = null
                    throw ce
                }
            },
        )
        val actionMs = System.currentTimeMillis() - actStart
        val tps = if (totalInfMs > 0) (totalOutTokens * 1000.0) / totalInfMs.toDouble() else 0.0

        DiagnosticLogger.record(
            PipelineDiagnosticRecord(
                requestId = reqCtx.requestId,
                commandRedacted = DiagnosticLogger.redact(command),
                engineId = intentRaw.engineId,
                modelInitialized = LocalLlmRouter.isActiveEngineInitialized(context),
                promptTokens = intentRaw.promptTokens,
                rawOutputRedacted = DiagnosticLogger.redact(intentRaw.text),
                parsedAction = plan.action.name,
                validationStatus = "$intentValidationStatus/$contentValidationStatus",
                selectedHandler = handlerName,
                initMs = totalInitMs,
                promptMs = totalPromptMs,
                ttftMs = totalTtftMs,
                inferenceMs = totalInfMs,
                parseMs = totalParseMs,
                actionMs = actionMs,
                totalMs = System.currentTimeMillis() - turnStartMs,
                tokensPerSec = tps,
                usedMemoryMb = LatencyTracker.currentUsedMemoryMb(),
                finalStatus = dispatchRes.statusDetail.ifBlank { if (dispatchRes.success) "ok" else "failed" },
                errorDetail = if (!dispatchRes.success) dispatchRes.statusDetail else "",
            ),
        )

        LatencyTracker.record(
            TurnLatencySample(
                asrMs = asrLatencyMs,
                llmMs = totalInfMs,
                ttsFirstAudioMs = System.currentTimeMillis() - turnStartMs,
                actionMs = actionMs,
                totalMs = System.currentTimeMillis() - turnStartMs,
                provider = intentRaw.engineId,
                escalated = false,
                initMs = totalInitMs,
                promptMs = totalPromptMs,
                ttftMs = totalTtftMs,
                parseMs = totalParseMs,
                tokensPerSec = tps,
                usedMemMb = LatencyTracker.currentUsedMemoryMb(),
            ),
        )

        if (!dispatchRes.needsFallbackUiLoop) {
            if (dispatchRes.success) {
                recordTurn(command, dispatchRes.spokenResponse)
                recordTaskMemory(command, dispatchRes.spokenResponse)
            }
            val finalPhase = if (dispatchRes.success) "speaking" else "error"
            val finalChatRole = if (dispatchRes.success) "assistant" else "error"
            updateStatus(finalPhase, dispatchRes.spokenResponse, null)
            emitChat(finalChatRole, dispatchRes.spokenResponse, null)
            speakVoice(dispatchRes.spokenResponse)
            return ExecutionOutcome(dispatchRes.spokenResponse, dispatchRes.continueConversation)
        }
        return null
    }

    /**
     * Resolves Gemma-hallucinated or human app aliases (e.g. "aira_agent", "Gmail", "Email")
     * to an actual permitted Android package so real permitted apps aren't falsely blocked.
     */
    private fun resolveTargetPackage(
        rawPkg: String,
        action: String,
        textInput: String,
        command: String,
        installedSummary: JSONArray,
        allowedSet: Set<String>,
    ): String {
        val cleaned = rawPkg.trim()
        val lower = cleaned.lowercase()
        val cmdLower = command.lowercase()

        if (cleaned.isNotBlank() && (allowedSet.isEmpty() || cleaned in allowedSet)) {
            if (lower != "aira_agent" && lower != "com.aira.agent" && lower != "aira") {
                return cleaned
            }
        }

        // Handle model confusing agent persona with target package name
        val isSelfOrGeneric = lower.isBlank() ||
            lower in setOf("aira_agent", "aira", "com.aira.agent", "assistant", "agent", "default", "app", "email", "mail")
        val uriLower = textInput.lowercase()

        if (uriLower.startsWith("mailto:") || lower == "gmail" || lower == "email" || lower == "mail" ||
            (isSelfOrGeneric && (cmdLower.contains("gmail") || cmdLower.contains("email") || cmdLower.contains("mail")))
        ) {
            return resolveEmailPackage(installedSummary, allowedSet).orEmpty()
        }

        if (uriLower.startsWith("aira://camera") || lower == "camera" ||
            (isSelfOrGeneric && (cmdLower.contains("camera") || cmdLower.contains("photo") || cmdLower.contains("selfie")))
        ) {
            return findPermittedByKeyword(installedSummary, allowedSet, listOf("camera")) ?: ""
        }

        if (cleaned.isNotBlank() && !isSelfOrGeneric) {
            val match = findPermittedByKeyword(installedSummary, allowedSet, listOf(lower))
            if (match != null) return match
        }

        if (isSelfOrGeneric && action == "open_uri") {
            return ""
        }
        return cleaned
    }

    private fun resolveEmailPackage(installedSummary: JSONArray, allowedSet: Set<String>): String? {
        val preferred = listOf(
            "com.google.android.gm",
            "com.samsung.android.email.provider",
            "com.microsoft.office.outlook",
            "com.yahoo.mobile.client.android.mail",
        )
        for (p in preferred) {
            if (allowedSet.isEmpty() || p in allowedSet) {
                for (i in 0 until installedSummary.length()) {
                    if (installedSummary.optJSONObject(i)?.optString("package_name") == p) return p
                }
                if (allowedSet.contains(p)) return p
            }
        }
        return findPermittedByKeyword(installedSummary, allowedSet, listOf("gmail", "email", "mail"))
    }

    private fun findPermittedByKeyword(
        installedSummary: JSONArray,
        allowedSet: Set<String>,
        keywords: List<String>,
    ): String? {
        for (i in 0 until installedSummary.length()) {
            val obj = installedSummary.optJSONObject(i) ?: continue
            val pkg = obj.optString("package_name")
            val name = obj.optString("app_name").lowercase()
            if (allowedSet.isNotEmpty() && pkg !in allowedSet) continue
            if (keywords.any { kw -> name == kw || name.contains(kw) || pkg.lowercase().contains(kw) }) {
                return pkg
            }
        }
        return null
    }

    /**
     * Deterministic Email Composer & Accessibility Auto-Sender:
     * Opens Gmail/Email with To/Subject/Body pre-filled via mailto:, asks confirmation if sending,
     * and clicks Gmail's actual Send button via Accessibility UI Tree.
     */
    private suspend fun tryHandleEmailTask(
        command: String,
        isLocked: Boolean,
        installedSummary: JSONArray,
        allowedSet: Set<String>,
        isChat: Boolean,
        asrLatencyMs: Long,
        turnStartMs: Long,
    ): ExecutionOutcome? {
        val normalizedCommand = normalizeSpokenEmail(command)
        val lower = normalizedCommand.lowercase()
        val emailMatch = Regex("[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\\.[A-Za-z]{2,}").find(normalizedCommand)
        val hasEmailIntent = emailMatch != null ||
            (lower.contains("email") || lower.contains("gmail")) &&
            (lower.contains("send") || lower.contains("draft") || lower.contains("compose") || lower.contains("write"))
        if (!hasEmailIntent || emailMatch == null) {
            return null
        }

        fun emitChat(type: String, text: String, meta: JSONObject? = null) {
            if (isChat) onChatEvent(type, text, meta)
        }

        fun speakVoice(text: String) {
            if (!isChat) onSpeak(text)
        }

        if (isLocked) {
            val lockMsg = "Your phone is locked. Please unlock it first to send emails."
            onStatusUpdate("speaking", lockMsg, null)
            emitChat("assistant", lockMsg)
            speakVoice(lockMsg)
            return ExecutionOutcome(lockMsg, false)
        }

        val mailPkg = resolveEmailPackage(installedSummary, allowedSet)
        if (allowedSet.isNotEmpty() && mailPkg == null) {
            val msg = "Gmail or Email is not permitted yet. Please allow Gmail in the Permissions screen."
            onStatusUpdate("error", msg, null)
            emitChat("error", msg)
            speakVoice(msg)
            return ExecutionOutcome(msg, false)
        }

        val recipient = emailMatch.value
        val subjectMatch = Regex("subject\\s+([^,;]+?)(?:\\s+(?:saying|say|body|message|content|text)\\s+|$)", RegexOption.IGNORE_CASE).find(normalizedCommand)
        val bodyMatch = Regex("(?:saying|say|body|message|content|telling\\s+him|telling\\s+her)\\s+(.+)$", RegexOption.IGNORE_CASE).find(normalizedCommand)
        val briefMatch = Regex("(?:about|regarding|for|asking|explaining)\\s+(.+)$", RegexOption.IGNORE_CASE).find(normalizedCommand)

        var subject = subjectMatch?.groupValues?.get(1)?.trim().orEmpty()
        var body = bodyMatch?.groupValues?.get(1)?.trim().orEmpty()
        val briefTopic = briefMatch?.groupValues?.get(1)?.trim().orEmpty()

        // Skydive expansion: when user gives brief info ("about sick leave tomorrow" or short topic),
        // expand into a complete, polite email via local Gemma 3 1B.
        val shouldExpand = LocalLlmRouter.isAnyModelReady(context) && (
            briefTopic.isNotBlank() ||
                (body.isBlank() && lower.contains("expand")) ||
                (body.isNotBlank() && body.split(" ").size <= 5 && subject.isBlank() && !lower.contains("exact"))
            )
        if (shouldExpand) {
            onStatusUpdate("processing", "Writing email for $recipient...", null)
            emitChat("step", "Expanding email content with local AI...")
            val expandPrompt = briefTopic.ifBlank { body.ifBlank { normalizedCommand } }
            val (expSubj, expBody) = LocalLlmRouter.expandBriefContent(
                context = context,
                channel = "email",
                briefCommand = expandPrompt,
                recipient = recipient,
            )
            if (subject.isBlank()) subject = expSubj
            body = expBody
        }
        if (subject.isBlank()) subject = "Hello"

        val mailUri = buildString {
            append("mailto:").append(recipient)
            append("?subject=").append(Uri.encode(subject))
            if (body.isNotBlank()) {
                append("&body=").append(Uri.encode(body))
            }
        }

        onStatusUpdate("executing", "Opening email composer for $recipient...", null)
        emitChat("step", "Opening email composer for $recipient...")
        val launched = AppIntentToolbox.executeUri(context, mailUri, mailPkg ?: "com.google.android.gm")
        if (!launched) {
            val err = "Could not open an email app for $recipient."
            onStatusUpdate("error", err, null)
            emitChat("error", err)
            speakVoice(err)
            return ExecutionOutcome(err, false)
        }

        val wantsSend = lower.contains("send") && !lower.contains("draft only")
        if (!wantsSend) {
            val drafted = "Drafted email to $recipient."
            recordTurn(command, drafted)
            onStatusUpdate("speaking", drafted, null)
            emitChat("assistant", drafted)
            speakVoice(drafted)
            return ExecutionOutcome(drafted, true)
        }

        delay(1250L)

        val confirmPrompt = if (body.isNotBlank()) {
            "Send email to $recipient?"
        } else {
            "Email compose is open for $recipient. Should I tap Send?"
        }
        val meta = JSONObject().apply {
            put("app", mailPkg ?: "Email")
            put("action", "confirm_required")
            put("previewText", "To: $recipient\nSubject: $subject" + if (body.isNotBlank()) "\n$body" else "")
            put("command", command)
        }
        emitChat("confirm_card", confirmPrompt, meta)
        onStatusUpdate("awaiting_confirmation", confirmPrompt, confirmPrompt)
        speakVoice(confirmPrompt)

        val deferred = CompletableDeferred<Boolean>()
        pendingConfirmation = deferred
        val approved = try {
            deferred.await()
        } catch (ce: CancellationException) {
            pendingConfirmation = null
            throw ce
        }
        if (!approved) {
            val cancelled = "Okay, I left the email as a draft."
            recordTurn(command, cancelled)
            onStatusUpdate("speaking", cancelled, null)
            emitChat("assistant", cancelled)
            speakVoice(cancelled)
            return ExecutionOutcome(cancelled, false)
        }

        val a11y = AiraAccessibilityService.instance
        if (a11y == null) {
            val msg = "Compose is open in Gmail. Enable AIRA Accessibility Service in Permissions so I can tap Send automatically."
            onStatusUpdate("error", msg, null)
            emitChat("error", msg)
            speakVoice(msg)
            return ExecutionOutcome(msg, false)
        }

        val targetMailPkg = mailPkg ?: "com.google.android.gm"
        // If user tapped Confirm inside AIRA Chat, bring Gmail Compose back to the foreground before scanning UI Tree
        var tree = a11y.captureUiTree()
        if (tree.currentPackage != targetMailPkg) {
            AppIntentToolbox.launchPermittedApp(context, targetMailPkg, allowedSet)
            delay(950L)
            tree = a11y.captureUiTree()
            if (tree.currentPackage != targetMailPkg) {
                AppIntentToolbox.executeUri(context, mailUri, targetMailPkg)
                delay(900L)
                tree = a11y.captureUiTree()
            }
        }

        var sendNodeId: Int? = null
        for (attempt in 0..1) {
            for (i in 0 until tree.nodesJson.length()) {
                val node = tree.nodesJson.optJSONObject(i) ?: continue
                val desc = node.optString("desc").trim().lowercase()
                val text = node.optString("text").trim().lowercase()
                val resId = node.optString("res_id").trim().lowercase()
                val clickable = node.optBoolean("clickable", false)
                val isSend = (resId.endsWith(":id/send") || resId == "send" ||
                    desc == "send" || text == "send" ||
                    (clickable && (desc.startsWith("send") || text.startsWith("send")) && !desc.contains("sender")))
                if (isSend) {
                    sendNodeId = node.optInt("id", -1).takeIf { it >= 0 }
                    if (sendNodeId != null) break
                }
            }
            if (sendNodeId != null) break
            delay(450L)
            tree = a11y.captureUiTree()
        }

        if (sendNodeId != null && a11y.tapNode(sendNodeId)) {
            delay(800L)
            val sentMsg = "Email sent to $recipient."
            recordTurn(command, sentMsg)
            recordTaskMemory(command, sentMsg)
            onStatusUpdate("speaking", sentMsg, null)
            emitChat("assistant", sentMsg)
            speakVoice(sentMsg)
            LatencyTracker.record(
                TurnLatencySample(
                    asrMs = asrLatencyMs,
                    llmMs = 0L,
                    ttsFirstAudioMs = System.currentTimeMillis() - turnStartMs,
                    actionMs = System.currentTimeMillis() - turnStartMs,
                    totalMs = System.currentTimeMillis() - turnStartMs,
                    provider = "email_intent_a11y",
                    escalated = false,
                ),
            )
            return ExecutionOutcome(sentMsg, true)
        }

        val fallbackMsg = "Email compose is open for $recipient, but I couldn't find the Send button on screen yet. You can tap Send or tell me what to adjust."
        onStatusUpdate("speaking", fallbackMsg, null)
        emitChat("assistant", fallbackMsg)
        speakVoice(fallbackMsg)
        return ExecutionOutcome(fallbackMsg, true)
    }

    private fun recordTaskMemory(command: String, summary: String) {
        if (localTaskMemory.size >= 5) {
            localTaskMemory.clear()
        }
        localTaskMemory.addLast("$command -> ${summary.take(60)}")
    }

    private fun formatRecentChat(): String {
        if (conversationHistory.isEmpty()) return ""
        return conversationHistory.toList().takeLast(4).joinToString(" | ") { (r, c) ->
            "$r:${c.take(50)}"
        }
    }

    private fun isDeviceLocked(): Boolean {
        val km = context.getSystemService(Context.KEYGUARD_SERVICE) as? KeyguardManager
        return km?.isKeyguardLocked == true
    }

    private fun buildPermittedAppsCsv(installed: JSONArray, command: String): String {
        val cmdLower = command.lowercase()
        val priorityKeywords = listOf(
            "gmail", "mail", "camera", "whatsapp", "youtube", "maps",
            "chrome", "clock", "alarm", "phone", "dialer", "message",
            "confirmtkt", "settings", "calendar", "contacts",
        )
        val ranked = ArrayList<Pair<Int, String>>(installed.length())
        for (i in 0 until installed.length()) {
            val obj = installed.optJSONObject(i) ?: continue
            val name = obj.optString("app_name")
            val pkg = obj.optString("package_name")
            if (name.isBlank() || pkg.isBlank()) continue
            val nameLow = name.lowercase()
            val pkgLow = pkg.lowercase()
            val score = when {
                cmdLower.contains(nameLow) -> 0
                priorityKeywords.any { kw -> cmdLower.contains(kw) && (nameLow.contains(kw) || pkgLow.contains(kw)) } -> 1
                priorityKeywords.any { kw -> nameLow.contains(kw) || pkgLow.contains(kw) } -> 2
                else -> 3
            }
            ranked.add(score to "$name:$pkg")
        }
        return ranked.sortedBy { it.first }.take(24).joinToString(", ") { it.second }
    }

    private fun computeScreenSignature(currentPkg: String, nodesJson: JSONArray): String {
        val sb = StringBuilder(currentPkg).append('|').append(nodesJson.length())
        val sampleLimit = minOf(nodesJson.length(), 10)
        for (i in 0 until sampleLimit) {
            val obj = nodesJson.optJSONObject(i) ?: continue
            val lbl = obj.optString("text").ifBlank { obj.optString("desc") }.ifBlank { obj.optString("res_id") }
            if (lbl.isNotBlank()) {
                sb.append('|').append(lbl.take(18))
            }
        }
        return sb.toString().hashCode().toString()
    }

    private suspend fun waitForScreenChange(
        a11y: AiraAccessibilityService,
        previousSig: String,
        action: String,
    ): Boolean {
        val initialMs = if (action in setOf("open_app", "open_uri", "scroll")) 350L else 240L
        val maxWaitMs = if (action in setOf("open_app", "open_uri")) 2200L else 1200L
        delay(initialMs)
        var elapsed = initialMs
        while (elapsed < maxWaitMs && AiraVoiceService.isRunning) {
            val tree = a11y.captureUiTree()
            val newSig = computeScreenSignature(tree.currentPackage, tree.nodesJson)
            if (newSig != previousSig) {
                delay(120L)
                return true
            }
            delay(240L)
            elapsed += 240L
        }
        return false
    }

    private fun findNodeLabel(nodesJson: JSONArray, targetId: Int?): String {
        if (targetId == null) return ""
        for (i in 0 until nodesJson.length()) {
            val obj = nodesJson.optJSONObject(i) ?: continue
            if (obj.optInt("id", -1) == targetId) {
                return obj.optString("text").ifBlank { obj.optString("desc") }.take(40)
            }
        }
        return ""
    }

    private fun recordTurn(userText: String, assistantText: String) {
        if (conversationHistory.size >= 8) {
            conversationHistory.removeFirst()
            conversationHistory.removeFirst()
        }
        conversationHistory.addLast("user" to userText)
        conversationHistory.addLast("assistant" to assistantText)
    }

    private fun buildPermittedAppsSnapshot(): JSONArray {
        val allowed = AiraConfigStore.getPermittedPackages(context)
        val pm = context.packageManager
        val arr = JSONArray()
        for (pkg in allowed) {
            val label = try {
                val info = pm.getApplicationInfo(pkg, PackageManager.GET_META_DATA)
                pm.getApplicationLabel(info).toString()
            } catch (_: Exception) {
                pkg
            }
            arr.put(
                JSONObject().apply {
                    put("package_name", pkg)
                    put("app_name", label)
                    put("allowed", true)
                    put("category", "general")
                },
            )
        }
        return arr
    }

    private fun isGeneralQuestion(command: String): Boolean {
        val low = command.trim().lowercase()
        val appActionKeywords = listOf(
            "open ", "launch ", "start ", "tap ", "click ", "press ", "scroll ",
            "type ", "send ", "draft ", "compose ", "play ", "watch ", "listen ",
            "search ", "find ", "select ", "gmail", "email", "whatsapp",
            "youtube", "camera", "maps", "alarm", "timer", "phone", "call ", "screen",
            "battery", "time", "date", "message ", "confirmtkt", "this ", "chat",
        )
        if (appActionKeywords.any { low.contains(it) }) {
            return false
        }
        val questionStarters = listOf(
            "what is ", "what's ", "what are ", "who is ", "who's ", "who are ",
            "why is ", "why do ", "why does ", "why did ", "how does ", "how do ",
            "how is ", "how can ", "how to ", "when did ", "when was ", "where is ",
            "explain ", "tell me about ", "define ", "difference between ",
            "give me ", "can you explain",
        )
        return low.endsWith("?") || questionStarters.any { low.startsWith(it) }
    }

    private fun hasContextReference(command: String): Boolean {
        val low = command.trim().lowercase()
        return Regex("\\b(it|that|there|again|same|them|him|her|previous|last)\\b").containsMatchIn(low)
    }

    private fun isActionCommand(command: String): Boolean {
        val low = command.trim().lowercase()
        return Regex("\\b(open|play|tap|click|press|select|type|search|send|scroll|reply|watch|listen|call|message|dial)\\b")
            .containsMatchIn(low)
    }

    private suspend fun tryDeterministicUiShortcut(
        command: String,
        currentPkg: String,
        nodesJson: JSONArray,
        a11y: AiraAccessibilityService,
        isChat: Boolean,
        asrLatencyMs: Long,
        turnStartMs: Long,
    ): ExecutionOutcome? {
        fun emitChat(type: String, text: String, meta: JSONObject? = null) {
            if (isChat) onChatEvent(type, text, meta)
        }

        fun speakVoice(text: String) {
            if (!isChat) onSpeak(text)
        }

        val low = command.trim().lowercase()

        // 1. WhatsApp: "open top chat" / "open first chat" / "open chat with <name>"
        if (currentPkg == "com.whatsapp" || currentPkg == "com.whatsapp.w4b") {
            val wantsTopChat = Regex("\\b(?:top|first|latest|recent)\\s+(?:chat|conversation|message)\\b").containsMatchIn(low)
            val namedChatMatch = Regex("(?:open|tap|click|select)\\s+(?:the\\s+)?(?:chat|conversation)\\s+(?:with\\s+)?([a-z0-9 ._'-]+)$").find(low)
            val targetContact = if (!wantsTopChat) namedChatMatch?.groupValues?.get(1)?.trim().orEmpty() else ""

            if (wantsTopChat || targetContact.isNotBlank()) {
                var bestId: Int? = null
                var bestLabel = ""
                var fallbackRowId: Int? = null
                var fallbackRowLabel = ""

                for (i in 0 until nodesJson.length()) {
                    val obj = nodesJson.optJSONObject(i) ?: continue
                    if (!obj.optBoolean("clickable", false)) continue
                    val resId = obj.optString("res_id").lowercase()
                    val text = obj.optString("text").trim()
                    val desc = obj.optString("desc").trim()
                    val label = text.ifBlank { desc }
                    val bounds = obj.optJSONObject("bounds")
                    val top = bounds?.optInt("top", 0) ?: 0
                    val bottom = bounds?.optInt("bottom", 0) ?: 0

                    // Skip top app bar, tabs, search bar, and bottom navigation / FAB
                    val isChatRowRes = resId.contains("contact_row_container") ||
                        resId.contains("conversations_row") ||
                        resId.contains("row_chat")
                    val isLikelyListRow = top >= 320 && bottom > top && (bottom - top) >= 90 && label.isNotBlank() &&
                        !label.equals("Archived", ignoreCase = true) &&
                        !label.equals("All", ignoreCase = true) &&
                        !label.equals("Unread", ignoreCase = true) &&
                        !label.equals("Favorites", ignoreCase = true) &&
                        !label.equals("Groups", ignoreCase = true) &&
                        !resId.contains("fab") && !resId.contains("tab") && !resId.contains("search")

                    if (isChatRowRes || isLikelyListRow) {
                        val id = obj.optInt("id", -1)
                        if (id < 0) continue
                        if (fallbackRowId == null) {
                            fallbackRowId = id
                            fallbackRowLabel = label
                        }
                        if (targetContact.isNotBlank() && label.lowercase().contains(targetContact)) {
                            bestId = id
                            bestLabel = label
                            break
                        }
                        if (wantsTopChat) {
                            bestId = id
                            bestLabel = label
                            break
                        }
                    }
                }

                val tapId = bestId ?: if (wantsTopChat) fallbackRowId else null
                val tapLabel = if (bestId != null) bestLabel else fallbackRowLabel
                if (tapId != null && a11y.tapNode(tapId)) {
                    delay(650L)
                    val shortName = tapLabel.split(" ").take(2).joinToString(" ").ifBlank { "top chat" }
                    val reply = "Opened $shortName in WhatsApp."
                    recordTurn(command, reply)
                    recordTaskMemory(command, reply)
                    onStatusUpdate("speaking", reply, null)
                    emitChat("assistant", reply)
                    speakVoice(reply)
                    LatencyTracker.record(
                        TurnLatencySample(
                            asrMs = asrLatencyMs,
                            llmMs = 0L,
                            ttsFirstAudioMs = System.currentTimeMillis() - turnStartMs,
                            actionMs = System.currentTimeMillis() - turnStartMs,
                            totalMs = System.currentTimeMillis() - turnStartMs,
                            provider = "whatsapp_ui_shortcut",
                            escalated = false,
                        ),
                    )
                    return ExecutionOutcome(reply, true)
                }
            }
        }

        // 2. YouTube: "play/open first video/result"
        if (currentPkg == "com.google.android.youtube" &&
            Regex("\\b(?:play|open|tap|click)\\s+(?:the\\s+)?(?:first|top)\\s+(?:video|song|result)\\b").containsMatchIn(low)
        ) {
            if (tapFirstYouTubeVideo(a11y, nodesJson)) {
                val reply = "Playing the top video on YouTube."
                recordTurn(command, reply)
                recordTaskMemory(command, reply)
                onStatusUpdate("speaking", reply, null)
                emitChat("assistant", reply)
                speakVoice(reply)
                return ExecutionOutcome(reply, true)
            }
        }

        return null
    }

    private suspend fun tapFirstYouTubeVideo(
        a11y: AiraAccessibilityService,
        initialNodes: JSONArray,
    ): Boolean {
        var nodes = initialNodes
        for (attempt in 0..2) {
            for (i in 0 until nodes.length()) {
                val obj = nodes.optJSONObject(i) ?: continue
                if (!obj.optBoolean("clickable", false)) continue
                val text = obj.optString("text").trim()
                val desc = obj.optString("desc").trim()
                val resId = obj.optString("res_id").lowercase()
                val label = (text.ifBlank { desc }).lowercase()
                val bounds = obj.optJSONObject("bounds")
                val top = bounds?.optInt("top", 0) ?: 0
                val bottom = bounds?.optInt("bottom", 0) ?: 0

                // Skip top toolbar, search bar, filter chips, Shorts shelf buttons, and bottom nav
                if (top < 320 || (bottom - top) < 120) continue
                if (resId.contains("search") || resId.contains("chip") || resId.contains("tab") ||
                    resId.contains("menu") || resId.contains("voice") || resId.contains("filter")
                ) continue
                if (label.isBlank() || label in setOf("all", "shorts", "videos", "unwatched", "watched", "recently uploaded", "live", "home", "subscriptions", "you")) {
                    continue
                }
                val id = obj.optInt("id", -1)
                if (id >= 0 && a11y.tapNode(id)) {
                    delay(700L)
                    return true
                }
            }
            if (attempt < 2) {
                delay(650L)
                nodes = a11y.captureUiTree().nodesJson
            }
        }
        return false
    }

    private data class TargetAppPrep(
        val outcome: ExecutionOutcome? = null,
        val remainingSubtask: String = "",
    )

    private data class InstalledLauncherApp(
        val packageName: String,
        val label: String,
    )

    /**
     * Deterministically fuzzy-matches & launches any installed/permitted app before invoking Gemma,
     * fixing typos like "confrimticket" -> ConfirmTkt and eliminating slow LLM open_app guesswork.
     */
    private suspend fun prepareTargetAppContext(
        command: String,
        isLocked: Boolean,
        allowedSet: Set<String>,
        isChat: Boolean,
        asrLatencyMs: Long,
        turnStartMs: Long,
    ): TargetAppPrep {
        fun emitChat(type: String, text: String, meta: JSONObject? = null) {
            if (isChat) onChatEvent(type, text, meta)
        }

        fun speakVoice(text: String) {
            if (!isChat) onSpeak(text)
        }

        val low = command.trim().lowercase()

        // Fast YouTube intent ("open youtube and play/search ...", "play <song> on youtube")
        val ytPlayOrSearch = Regex(
            "^(?:open\\s+youtube\\s+(?:and\\s+)?(play|watch|listen(?:\\s+to)?|search(?:\\s+for)?)\\s+(.+)|play\\s+(.+?)\\s+on\\s+youtube|search\\s+youtube\\s+for\\s+(.+))$",
            RegexOption.IGNORE_CASE,
        ).find(command.trim())
        if (ytPlayOrSearch != null && low.contains("youtube")) {
            val ytPkg = "com.google.android.youtube"
            if (allowedSet.isNotEmpty() && ytPkg !in allowedSet) {
                val msg = "YouTube is not permitted. Enable YouTube in the Permissions screen."
                onStatusUpdate("error", msg, null); emitChat("error", msg); speakVoice(msg)
                return TargetAppPrep(outcome = ExecutionOutcome(msg, false))
            }
            if (isLocked) {
                val msg = "Please unlock your phone first so I can open YouTube."
                onStatusUpdate("speaking", msg, null); emitChat("assistant", msg); speakVoice(msg)
                return TargetAppPrep(outcome = ExecutionOutcome(msg, false))
            }
            val verb = ytPlayOrSearch.groupValues[1].lowercase()
            val query = ytPlayOrSearch.groupValues[2].ifBlank {
                ytPlayOrSearch.groupValues[3]
            }.ifBlank {
                ytPlayOrSearch.groupValues[4]
            }.trim()
            val wantsPlay = verb.startsWith("play") || verb.startsWith("watch") || verb.startsWith("listen") ||
                ytPlayOrSearch.groupValues[3].isNotBlank()

            val ytUri = "https://www.youtube.com/results?search_query=${Uri.encode(query)}"
            emitChat("step", if (wantsPlay) "Searching YouTube to play \"$query\"..." else "Opening YouTube for \"$query\"...")
            if (AppIntentToolbox.executeUri(context, ytUri, ytPkg)) {
                if (!wantsPlay) {
                    val reply = "Opened YouTube results for $query."
                    recordTurn(command, reply)
                    onStatusUpdate("speaking", reply, null); emitChat("assistant", reply); speakVoice(reply)
                    return TargetAppPrep(outcome = ExecutionOutcome(reply, true))
                }
                val a11y = AiraAccessibilityService.instance
                if (a11y != null) {
                    delay(1700L)
                    val ytTree = a11y.captureUiTree()
                    if (tapFirstYouTubeVideo(a11y, ytTree.nodesJson)) {
                        val reply = "Playing $query on YouTube."
                        recordTurn(command, reply)
                        recordTaskMemory(command, reply)
                        onStatusUpdate("speaking", reply, null); emitChat("assistant", reply); speakVoice(reply)
                        return TargetAppPrep(outcome = ExecutionOutcome(reply, true))
                    }
                    // Fallback to UI-Tree agent loop inside YouTube if deterministic video card tap missed
                    return TargetAppPrep(remainingSubtask = "tap and play the first video result for $query")
                }
                val reply = "Opened YouTube search for $query. Enable Accessibility Service so I can tap play automatically."
                recordTurn(command, reply)
                onStatusUpdate("speaking", reply, null); emitChat("assistant", reply); speakVoice(reply)
                return TargetAppPrep(outcome = ExecutionOutcome(reply, true))
            }
        }

        // Fast Google Maps intent
        val mapsMatch = Regex("^(?:open\\s+(?:google\\s+)?maps\\s+(?:and\\s+)?(?:find|search|navigate\\s+to|directions\\s+to)\\s+|navigate\\s+to\\s+)(.+)$", RegexOption.IGNORE_CASE).find(command.trim())
        if (mapsMatch != null) {
            val mapsPkg = "com.google.android.apps.maps"
            if (allowedSet.isEmpty() || mapsPkg in allowedSet) {
                val dest = mapsMatch.groupValues[1].trim()
                val uri = if (low.contains("navigate") || low.contains("directions")) "google.navigation:q=${Uri.encode(dest)}" else "geo:0,0?q=${Uri.encode(dest)}"
                emitChat("step", "Opening Maps for $dest...")
                if (AppIntentToolbox.executeUri(context, uri, mapsPkg)) {
                    val reply = "Showing $dest in Google Maps."
                    recordTurn(command, reply)
                    onStatusUpdate("speaking", reply, null); emitChat("assistant", reply); speakVoice(reply)
                    return TargetAppPrep(outcome = ExecutionOutcome(reply, true))
                }
            }
        }

        // Generic "open/launch/start <app> [and <subtask>]" fuzzy launcher
        val openPattern = Regex("^(?:open|launch|start)\\s+(.+?)(?:\\s+(?:and|then|to|for)\\s+(.+))?$", RegexOption.IGNORE_CASE)
        val match = openPattern.find(command.trim()) ?: return TargetAppPrep()
        val rawTarget = match.groupValues[1]
            .replace(Regex("\\b(?:app|application|the|my|please)\\b", RegexOption.IGNORE_CASE), " ")
            .replace(Regex("\\s+"), " ")
            .trim()
        val subtask = match.groupValues[2].trim()
        if (rawTarget.isBlank()) return TargetAppPrep()

        val allApps = queryAllLauncherApps()
        val matched = fuzzyMatchInstalledApp(rawTarget, allApps) ?: return TargetAppPrep()

        if (allowedSet.isNotEmpty() && matched.packageName !in allowedSet) {
            val denied = "${matched.label} is not permitted. Enable it in the Permissions screen."
            onStatusUpdate("error", denied, null); emitChat("error", denied); speakVoice(denied)
            return TargetAppPrep(outcome = ExecutionOutcome(denied, false))
        }
        if (isLocked) {
            val lockMsg = "Your phone is locked. Please unlock it first to open ${matched.label}."
            onStatusUpdate("speaking", lockMsg, null); emitChat("assistant", lockMsg); speakVoice(lockMsg)
            return TargetAppPrep(outcome = ExecutionOutcome(lockMsg, false))
        }

        onStatusUpdate("executing", "Opening ${matched.label}...", null)
        emitChat("step", "Opening ${matched.label}...")
        val launched = AppIntentToolbox.launchPermittedApp(context, matched.packageName, allowedSet)
        if (!launched) {
            val err = "Could not launch ${matched.label}."
            onStatusUpdate("error", err, null); emitChat("error", err); speakVoice(err)
            return TargetAppPrep(outcome = ExecutionOutcome(err, false))
        }

        if (subtask.isBlank()) {
            val done = "Opened ${matched.label}."
            recordTurn(command, done)
            recordTaskMemory(command, done)
            onStatusUpdate("speaking", done, null); emitChat("assistant", done); speakVoice(done)
            LatencyTracker.record(
                TurnLatencySample(
                    asrMs = asrLatencyMs,
                    llmMs = 0L,
                    ttsFirstAudioMs = System.currentTimeMillis() - turnStartMs,
                    actionMs = System.currentTimeMillis() - turnStartMs,
                    totalMs = System.currentTimeMillis() - turnStartMs,
                    provider = "universal_app_launcher",
                    escalated = false,
                ),
            )
            return TargetAppPrep(outcome = ExecutionOutcome(done, true))
        }

        // Wait for the launched app's UI Tree to render so Gemma starts directly inside that app!
        delay(1250L)
        return TargetAppPrep(remainingSubtask = subtask)
    }

    private fun queryAllLauncherApps(): List<InstalledLauncherApp> {
        val pm = context.packageManager
        val q = Intent(Intent.ACTION_MAIN, null).apply { addCategory(Intent.CATEGORY_LAUNCHER) }
        val infos = if (android.os.Build.VERSION.SDK_INT >= android.os.Build.VERSION_CODES.TIRAMISU) {
            pm.queryIntentActivities(q, PackageManager.ResolveInfoFlags.of(0L))
        } else {
            @Suppress("DEPRECATION")
            pm.queryIntentActivities(q, 0)
        }
        val list = ArrayList<InstalledLauncherApp>(infos.size)
        val seen = HashSet<String>()
        for (ri in infos) {
            val pkg = ri.activityInfo?.packageName ?: continue
            if (pkg == context.packageName || !seen.add(pkg)) continue
            val label = ri.loadLabel(pm).toString().trim()
            if (label.isNotEmpty()) list.add(InstalledLauncherApp(pkg, label))
        }
        return list
    }

    private fun fuzzyMatchInstalledApp(query: String, apps: List<InstalledLauncherApp>): InstalledLauncherApp? {
        val qNorm = query.lowercase().replace(Regex("[^a-z0-9]"), "")
        if (qNorm.length < 2) return null

        // Common spoken aliases / typos
        val qAliased = when {
            qNorm.contains("confrim") || qNorm.contains("confirmticket") || qNorm.contains("confirmtkt") -> "confirmtkt"
            qNorm.contains("whereismytrain") -> "whereismytrain"
            qNorm == "watsapp" || qNorm == "whatsap" -> "whatsapp"
            qNorm == "gmal" || qNorm == "mail" -> "gmail"
            else -> qNorm
        }

        var best: InstalledLauncherApp? = null
        var bestScore = 0.0
        for (app in apps) {
            val labelNorm = app.label.lowercase().replace(Regex("[^a-z0-9]"), "")
            if (labelNorm == qAliased || labelNorm == qNorm) return app
            val score = when {
                labelNorm.contains(qAliased) || qAliased.contains(labelNorm) -> {
                    0.88 - (kotlin.math.abs(labelNorm.length - qAliased.length) * 0.01)
                }
                else -> {
                    val dist = levenshtein(qAliased, labelNorm)
                    val maxLen = maxOf(qAliased.length, labelNorm.length)
                    1.0 - (dist.toDouble() / maxLen.toDouble())
                }
            }
            if (score > bestScore) {
                bestScore = score
                best = app
            }
        }
        return if (bestScore >= 0.56) best else null
    }

    private fun levenshtein(a: String, b: String): Int {
        val dp = IntArray(b.length + 1) { it }
        for (i in 1..a.length) {
            var prev = i - 1
            dp[0] = i
            for (j in 1..b.length) {
                val cur = dp[j]
                dp[j] = if (a[i - 1] == b[j - 1]) prev else 1 + minOf(dp[j], dp[j - 1], prev)
                prev = cur
            }
        }
        return dp[b.length]
    }

    private fun normalizeSpokenEmail(input: String): String {
        // Convert spoken email phrases like "alex at gmail dot com" -> "alex@gmail.com"
        return input.replace(
            Regex(
                "\\b([a-zA-Z0-9._-]+)\\s+at\\s+(gmail|yahoo|outlook|hotmail|icloud|protonmail|proton)\\s+dot\\s+(com|in|org|net|edu|co\\.in)\\b",
                RegexOption.IGNORE_CASE,
            ),
        ) { mr ->
            "${mr.groupValues[1].lowercase()}@${mr.groupValues[2].lowercase()}.${mr.groupValues[3].lowercase()}"
        }
    }
}
