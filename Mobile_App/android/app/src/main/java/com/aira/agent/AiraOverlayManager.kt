package com.aira.agent

import android.animation.ValueAnimator
import android.content.Context
import android.content.Intent
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.LinearGradient
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.PixelFormat
import android.graphics.RectF
import android.graphics.Shader
import android.graphics.SweepGradient
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.os.Build
import android.os.Handler
import android.os.Looper
import android.provider.Settings
import android.util.DisplayMetrics
import android.util.TypedValue
import android.view.Gravity
import android.view.View
import android.view.WindowManager
import android.view.animation.LinearInterpolator
import android.widget.LinearLayout
import android.widget.TextView
import kotlin.math.sin

/**
 * Bixby / Siri-inspired Glowing Bottom Capsule Pill & Ambient Display Shimmer:
 *  - Compact dark frosted glass capsule anchored near the bottom navigation edge
 *  - Glowing animated multi-hue halo rim (blue / violet / cyan) around the capsule
 *  - Left glowing AIRA orb, center live partial/status text, right colorful voice bars
 *  - Subtle full-screen bezel shimmer + inline Cancel | Confirm snippet actions when needed
 */
class AiraOverlayManager(private val context: Context) {

    private val windowManager = context.getSystemService(Context.WINDOW_SERVICE) as WindowManager
    private val mainHandler = Handler(Looper.getMainLooper())

    private var edgeGlowView: SiriEdgeGlowView? = null
    private var isEdgeAdded = false

    private var rootView: LinearLayout? = null
    private var capsuleBg: GlowingCapsuleDrawable? = null
    private var messageLabel: TextView? = null
    private var waveformView: VoiceWaveformView? = null

    private var actionsRow: LinearLayout? = null
    private var confirmBtn: TextView? = null
    private var cancelBtn: TextView? = null

    private var currentState: String = "idle"
    private var isCardAdded = false
    private var glowAnimator: ValueAnimator? = null
    private var glowPhase = 0f

    private val autoHideRunnable = Runnable { hide() }

    fun show(state: String, message: String, autoHideMs: Long = 0L) {
        if (!Settings.canDrawOverlays(context)) return

        mainHandler.post {
            mainHandler.removeCallbacks(autoHideRunnable)
            currentState = state
            ensureViews()
            updateVisuals(state, message)
            startOrStopAnimation(state)

            val overlayType = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
                WindowManager.LayoutParams.TYPE_APPLICATION_OVERLAY
            } else {
                @Suppress("DEPRECATION")
                WindowManager.LayoutParams.TYPE_PHONE
            }

            if (!isEdgeAdded && edgeGlowView != null) {
                val (realW, realH) = getPhysicalDisplaySize()
                val edgeParams = WindowManager.LayoutParams(
                    realW,
                    realH,
                    overlayType,
                    WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE or
                        WindowManager.LayoutParams.FLAG_NOT_TOUCHABLE or
                        WindowManager.LayoutParams.FLAG_LAYOUT_IN_SCREEN or
                        WindowManager.LayoutParams.FLAG_LAYOUT_NO_LIMITS,
                    PixelFormat.TRANSLUCENT,
                ).apply {
                    gravity = Gravity.TOP or Gravity.START
                    x = 0
                    y = 0
                    if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
                        fitInsetsTypes = 0
                        layoutInDisplayCutoutMode =
                            WindowManager.LayoutParams.LAYOUT_IN_DISPLAY_CUTOUT_MODE_ALWAYS
                    } else if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
                        layoutInDisplayCutoutMode =
                            WindowManager.LayoutParams.LAYOUT_IN_DISPLAY_CUTOUT_MODE_SHORT_EDGES
                    }
                }
                try {
                    windowManager.addView(edgeGlowView, edgeParams)
                    isEdgeAdded = true
                } catch (_: Exception) {
                    isEdgeAdded = false
                }
            }

            if (!isCardAdded && rootView != null) {
                val cardParams = WindowManager.LayoutParams(
                    WindowManager.LayoutParams.MATCH_PARENT,
                    WindowManager.LayoutParams.WRAP_CONTENT,
                    overlayType,
                    WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE or
                        WindowManager.LayoutParams.FLAG_LAYOUT_IN_SCREEN,
                    PixelFormat.TRANSLUCENT,
                ).apply {
                    gravity = Gravity.BOTTOM or Gravity.CENTER_HORIZONTAL
                    y = dp(18)
                }

                try {
                    windowManager.addView(rootView, cardParams)
                    isCardAdded = true
                } catch (_: Exception) {
                    isCardAdded = false
                }
            }

            if (autoHideMs > 0L) {
                mainHandler.postDelayed(autoHideRunnable, autoHideMs)
            }
        }
    }

    fun updateAudioLevel(level: Float) {
        if (!isCardAdded && !isEdgeAdded) return
        mainHandler.post {
            waveformView?.setLiveAmplitude(level)
            edgeGlowView?.setLiveAmplitude(level)
        }
    }

    fun hide() {
        mainHandler.post {
            mainHandler.removeCallbacks(autoHideRunnable)
            glowAnimator?.cancel()
            glowAnimator = null
            if (isCardAdded && rootView != null) {
                try {
                    windowManager.removeView(rootView)
                } catch (_: Exception) {
                }
                isCardAdded = false
            }
            if (isEdgeAdded && edgeGlowView != null) {
                try {
                    windowManager.removeView(edgeGlowView)
                } catch (_: Exception) {
                }
                isEdgeAdded = false
            }
        }
    }

    private fun ensureViews() {
        if (edgeGlowView == null) {
            edgeGlowView = SiriEdgeGlowView(context).apply {
                importantForAccessibility = View.IMPORTANT_FOR_ACCESSIBILITY_NO
            }
        }
        if (rootView != null) return

        val container = LinearLayout(context).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(16), dp(6), dp(16), dp(6))
            importantForAccessibility = View.IMPORTANT_FOR_ACCESSIBILITY_NO_HIDE_DESCENDANTS
        }

        val glowDrawable = GlowingCapsuleDrawable(
            cornerRadiusPx = dp(28).toFloat(),
            strokeWidthPx = dp(1.6f).toFloat(),
        )

        val pill = LinearLayout(context).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(14), dp(8), dp(14), dp(11))
            background = glowDrawable
            elevation = dp(12).toFloat()
        }

        // Tiny subtle top pill handle
        val handleWrap = LinearLayout(context).apply {
            gravity = Gravity.CENTER_HORIZONTAL
            setPadding(0, 0, 0, dp(6))
        }
        val handle = View(context).apply {
            layoutParams = LinearLayout.LayoutParams(dp(30), dp(3))
            background = GradientDrawable().apply {
                shape = GradientDrawable.RECTANGLE
                cornerRadius = dp(2).toFloat()
                setColor(Color.parseColor("#475569"))
            }
        }
        handleWrap.addView(handle)

        val mainRow = LinearLayout(context).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }

        val orbBtn = TextView(context).apply {
            text = "A"
            gravity = Gravity.CENTER
            setTextColor(Color.parseColor("#FFFFFF"))
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 13f)
            setTypeface(null, Typeface.BOLD)
            val sz = dp(30)
            layoutParams = LinearLayout.LayoutParams(sz, sz).apply {
                marginEnd = dp(11)
            }
            background = GradientDrawable(
                GradientDrawable.Orientation.TL_BR,
                intArrayOf(Color.parseColor("#2563EB"), Color.parseColor("#7C3AED")),
            ).apply {
                shape = GradientDrawable.OVAL
            }
            setOnClickListener {
                sendServiceAction(AiraVoiceService.ACTION_STOP_TASK)
            }
        }

        val msg = TextView(context).apply {
            text = "Listening..."
            setTextColor(Color.parseColor("#F1F5F9"))
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 14.5f)
            maxLines = 2
            layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f).apply {
                marginEnd = dp(10)
            }
        }

        val wave = VoiceWaveformView(context).apply {
            layoutParams = LinearLayout.LayoutParams(dp(34), dp(22))
        }

        val actions = LinearLayout(context).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.END
            setPadding(0, dp(10), 0, dp(2))
            visibility = View.GONE
        }

        val btnCancel = buildGlassPillButton("Cancel", "#1FFFFFFF", "#CBD5E1") {
            sendServiceAction(AiraVoiceService.ACTION_CONFIRM, confirmed = false)
        }
        val btnConfirm = buildGlassPillButton("Confirm", "#CC2563EB", "#FFFFFF") {
            sendServiceAction(AiraVoiceService.ACTION_CONFIRM, confirmed = true)
        }

        actions.addView(btnCancel)
        actions.addView(btnConfirm)

        mainRow.addView(orbBtn)
        mainRow.addView(msg)
        mainRow.addView(wave)
        pill.addView(handleWrap)
        pill.addView(mainRow)
        pill.addView(actions)
        container.addView(pill)

        rootView = container
        capsuleBg = glowDrawable
        messageLabel = msg
        waveformView = wave
        actionsRow = actions
        confirmBtn = btnConfirm
        cancelBtn = btnCancel
    }

    private fun buildGlassPillButton(
        label: String,
        fillHex: String,
        textHex: String,
        onClick: () -> Unit,
    ): TextView = TextView(context).apply {
        text = label
        setTextColor(Color.parseColor(textHex))
        setTextSize(TypedValue.COMPLEX_UNIT_SP, 12.5f)
        setTypeface(null, Typeface.BOLD)
        setPadding(dp(16), dp(7), dp(16), dp(7))
        background = GradientDrawable().apply {
            shape = GradientDrawable.RECTANGLE
            cornerRadius = dp(18).toFloat()
            setColor(Color.parseColor(fillHex))
        }
        layoutParams = LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.WRAP_CONTENT,
            LinearLayout.LayoutParams.WRAP_CONTENT,
        ).apply {
            marginStart = dp(8)
        }
        setOnClickListener { onClick() }
    }

    private fun sendServiceAction(actionName: String, confirmed: Boolean? = null) {
        val intent = Intent(context, AiraVoiceService::class.java).apply {
            action = actionName
            if (confirmed != null) {
                putExtra(AiraVoiceService.EXTRA_CONFIRMED, confirmed)
            }
        }
        try {
            context.startService(intent)
        } catch (_: Exception) {
        }
    }

    private fun updateVisuals(state: String, message: String) {
        val accentColor = when (state) {
            "listening", "awake" -> Color.parseColor("#60A5FA")
            "processing", "executing" -> Color.parseColor("#38BDF8")
            "speaking" -> Color.parseColor("#34D399")
            "awaiting_confirmation" -> Color.parseColor("#FBBF24")
            "error" -> Color.parseColor("#F87171")
            else -> Color.parseColor("#94A3B8")
        }

        capsuleBg?.setStateColor(state, accentColor)
        edgeGlowView?.setVisualState(state, accentColor)
        messageLabel?.text = message
        waveformView?.setVisualMode(state, accentColor)

        val showConfirm = (state == "awaiting_confirmation")
        confirmBtn?.visibility = if (showConfirm) View.VISIBLE else View.GONE
        cancelBtn?.visibility = if (showConfirm) View.VISIBLE else View.GONE
        actionsRow?.visibility = if (showConfirm) View.VISIBLE else View.GONE
    }

    private fun startOrStopAnimation(state: String) {
        val active = state in setOf("awake", "processing", "executing", "speaking", "awaiting_confirmation")
        if (!active) {
            glowAnimator?.cancel()
            glowAnimator = null
            return
        }
        if (glowAnimator?.isRunning == true) return

        glowAnimator = ValueAnimator.ofFloat(0f, (Math.PI * 2.0).toFloat()).apply {
            duration = 2000L
            repeatCount = ValueAnimator.INFINITE
            interpolator = LinearInterpolator()
            addUpdateListener { anim ->
                glowPhase = anim.animatedValue as Float
                waveformView?.advancePhase(glowPhase)
                edgeGlowView?.advancePhase(glowPhase)
                capsuleBg?.advancePhase(glowPhase)
            }
            start()
        }
    }

    private fun getPhysicalDisplaySize(): Pair<Int, Int> {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
            val bounds = windowManager.maximumWindowMetrics.bounds
            if (!bounds.isEmpty) {
                return bounds.width() to bounds.height()
            }
        }
        val metrics = DisplayMetrics()
        @Suppress("DEPRECATION")
        windowManager.defaultDisplay.getRealMetrics(metrics)
        return metrics.widthPixels to metrics.heightPixels
    }

    private fun dp(value: Int): Int = dp(value.toFloat())

    private fun dp(value: Float): Int =
        TypedValue.applyDimension(
            TypedValue.COMPLEX_UNIT_DIP,
            value,
            context.resources.displayMetrics,
        ).toInt()

    /**
     * Sleek Bixby-style translucent dark-glass capsule with an animated glowing gradient aura rim.
     */
    private class GlowingCapsuleDrawable(
        private val cornerRadiusPx: Float,
        private val strokeWidthPx: Float,
    ) : GradientDrawable() {
        private var phase = 0f
        private var stateKey = "awake"
        private var singleAccent = Color.parseColor("#60A5FA")
        private var cachedW = -1
        private var cachedH = -1
        private var cachedState = ""
        private var sweep: SweepGradient? = null

        private val sweepMatrix = Matrix()
        private val fillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.parseColor("#E30B101C")
        }
        private val haloPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.STROKE
        }
        private val rimPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.STROKE
            strokeWidth = strokeWidthPx
        }
        private val rect = RectF()

        fun setStateColor(state: String, accent: Int) {
            stateKey = state
            singleAccent = accent
            invalidateSelf()
        }

        fun advancePhase(newPhase: Float) {
            phase = newPhase
            invalidateSelf()
        }

        override fun draw(canvas: Canvas) {
            val b = bounds
            if (b.isEmpty) return

            val pad = strokeWidthPx * 2.5f
            rect.set(b.left + pad, b.top + pad, b.right - pad, b.bottom - pad)

            val bucket = when (stateKey) {
                "error", "awaiting_confirmation", "speaking" -> stateKey
                else -> "glow"
            }
            if (sweep == null || cachedW != b.width() || cachedH != b.height() || cachedState != bucket) {
                val colors = when (bucket) {
                    "error" -> intArrayOf(
                        Color.parseColor("#EF4444"),
                        Color.parseColor("#F97316"),
                        Color.parseColor("#EF4444"),
                    )
                    "awaiting_confirmation" -> intArrayOf(
                        Color.parseColor("#F59E0B"),
                        Color.parseColor("#3B82F6"),
                        Color.parseColor("#F59E0B"),
                    )
                    "speaking" -> intArrayOf(
                        Color.parseColor("#10B981"),
                        Color.parseColor("#38BDF8"),
                        Color.parseColor("#3B82F6"),
                        Color.parseColor("#10B981"),
                    )
                    else -> intArrayOf(
                        Color.parseColor("#3B82F6"),
                        Color.parseColor("#A855F7"),
                        Color.parseColor("#06B6D4"),
                        Color.parseColor("#6366F1"),
                        Color.parseColor("#3B82F6"),
                    )
                }
                sweep = SweepGradient(b.exactCenterX(), b.exactCenterY(), colors, null)
                cachedW = b.width()
                cachedH = b.height()
                cachedState = bucket
            }

            val gradient = sweep ?: return
            sweepMatrix.setRotate(phase * (180f / Math.PI.toFloat()), b.exactCenterX(), b.exactCenterY())
            gradient.setLocalMatrix(sweepMatrix)

            // Outer soft translucent glow halo around the capsule
            haloPaint.shader = gradient
            haloPaint.strokeWidth = strokeWidthPx * 4.2f
            haloPaint.alpha = 52
            canvas.drawRoundRect(rect, cornerRadiusPx, cornerRadiusPx, haloPaint)

            // Frosted dark glass interior
            canvas.drawRoundRect(rect, cornerRadiusPx, cornerRadiusPx, fillPaint)

            // Crisp luminous rim
            rimPaint.shader = gradient
            rimPaint.alpha = 185
            canvas.drawRoundRect(rect, cornerRadiusPx, cornerRadiusPx, rimPaint)
        }
    }

    /**
     * Subtle low-opacity edge shimmer along physical mobile screen boundaries.
     */
    private class SiriEdgeGlowView(context: Context) : View(context) {
        private val glowPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.STROKE
        }
        private val edgeHighlightPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.STROKE
        }
        private val rect = RectF()
        private val sweepMatrix = Matrix()

        private var accentColor = Color.parseColor("#3B82F6")
        private var currentState = "awake"
        private var phase = 0f
        private var smoothAmp = 0.25f
        private var cachedSweep: SweepGradient? = null
        private var cachedStateKey = ""
        private var cachedW = -1f
        private var cachedH = -1f

        private val cornerPx = dpVal(32f)
        private val edgeThicknessPx = dpVal(14f)

        fun setVisualState(state: String, accent: Int) {
            currentState = state
            accentColor = accent
            invalidate()
        }

        fun setLiveAmplitude(level: Float) {
            smoothAmp = smoothAmp * 0.6f + level.coerceIn(0f, 1f) * 0.4f
            invalidate()
        }

        fun advancePhase(newPhase: Float) {
            phase = newPhase
            invalidate()
        }

        override fun onDraw(canvas: Canvas) {
            super.onDraw(canvas)
            val w = width.toFloat()
            val h = height.toFloat()
            if (w <= 0f || h <= 0f) return

            val stateBucket = when (currentState) {
                "error", "awaiting_confirmation", "speaking" -> currentState
                else -> "default"
            }
            if (cachedSweep == null || cachedStateKey != stateBucket || cachedW != w || cachedH != h) {
                val primaryColors = when (stateBucket) {
                    "error" -> intArrayOf(
                        Color.parseColor("#EF4444"),
                        Color.parseColor("#F97316"),
                        Color.parseColor("#EF4444"),
                    )
                    "awaiting_confirmation" -> intArrayOf(
                        Color.parseColor("#F59E0B"),
                        Color.parseColor("#3B82F6"),
                        Color.parseColor("#F59E0B"),
                    )
                    "speaking" -> intArrayOf(
                        Color.parseColor("#10B981"),
                        Color.parseColor("#38BDF8"),
                        Color.parseColor("#2563EB"),
                        Color.parseColor("#10B981"),
                    )
                    else -> intArrayOf(
                        Color.parseColor("#2563EB"),
                        Color.parseColor("#8B5CF6"),
                        Color.parseColor("#06B6D4"),
                        Color.parseColor("#3B82F6"),
                        Color.parseColor("#2563EB"),
                    )
                }
                cachedSweep = SweepGradient(w * 0.5f, h * 0.5f, primaryColors, null)
                cachedStateKey = stateBucket
                cachedW = w
                cachedH = h
            }

            val sweep = cachedSweep ?: return
            val pulse = 1f + 0.18f * smoothAmp + 0.06f * sin(phase.toDouble()).toFloat()
            val deg = phase * (180f / Math.PI.toFloat())
            sweepMatrix.setRotate(deg, w * 0.5f, h * 0.5f)
            sweep.setLocalMatrix(sweepMatrix)

            val rings = 6
            val maxBloom = edgeThicknessPx * pulse
            glowPaint.shader = sweep
            for (i in rings downTo 1) {
                val frac = i.toFloat() / rings
                val inset = frac * maxBloom * 0.42f
                rect.set(inset, inset, w - inset, h - inset)
                glowPaint.strokeWidth = maxBloom * (0.14f + 0.65f * frac)
                glowPaint.alpha = ((1f - frac * 0.88f) * 20f).toInt().coerceIn(2, 24)
                val r = (cornerPx - inset * 0.35f).coerceAtLeast(10f)
                canvas.drawRoundRect(rect, r, r, glowPaint)
            }

            val rimInset = dpVal(1f)
            rect.set(rimInset, rimInset, w - rimInset, h - rimInset)
            edgeHighlightPaint.shader = sweep
            edgeHighlightPaint.strokeWidth = dpVal(1.8f)
            edgeHighlightPaint.alpha = 85
            canvas.drawRoundRect(rect, cornerPx, cornerPx, edgeHighlightPaint)
        }

        private fun dpVal(dp: Float): Float =
            TypedValue.applyDimension(
                TypedValue.COMPLEX_UNIT_DIP,
                dp,
                context.resources.displayMetrics,
            )
    }

    /**
     * Compact 4-bar colorful equalizer waveform matching the bottom Bixby capsule indicator.
     */
    private class VoiceWaveformView(context: Context) : View(context) {
        private val barColors = intArrayOf(
            Color.parseColor("#38BDF8"),
            Color.parseColor("#3B82F6"),
            Color.parseColor("#8B5CF6"),
            Color.parseColor("#A855F7"),
        )
        private val paint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.FILL
        }
        private val barRect = RectF()
        private var targetAmp = 0.22f
        private var smoothAmp = 0.22f
        private var phase = 0f
        private var mode = "idle"
        private var overrideColor: Int? = null

        fun setVisualMode(state: String, color: Int) {
            mode = state
            overrideColor = if (state == "error" || state == "awaiting_confirmation") color else null
            if (state !in setOf("awake", "awaiting_confirmation")) {
                targetAmp = if (state == "error") 0.1f else 0.5f
            }
            invalidate()
        }

        fun setLiveAmplitude(level: Float) {
            targetAmp = level.coerceIn(0.14f, 1f)
            smoothAmp = smoothAmp * 0.4f + targetAmp * 0.6f
            invalidate()
        }

        fun advancePhase(newPhase: Float) {
            phase = newPhase
            if (mode in setOf("processing", "executing", "speaking")) {
                smoothAmp = 0.35f + 0.35f * ((sin(phase.toDouble()) + 1.0) * 0.5).toFloat()
            } else if (mode in setOf("awake", "awaiting_confirmation")) {
                smoothAmp = smoothAmp * 0.72f + targetAmp * 0.28f
            }
            invalidate()
        }

        override fun onDraw(canvas: Canvas) {
            super.onDraw(canvas)
            val bars = 4
            val w = width.toFloat()
            val h = height.toFloat()
            if (w <= 0f || h <= 0f) return

            val barW = w / (bars * 2.1f)
            val gap = barW * 0.9f
            val startX = (w - (bars * barW + (bars - 1) * gap)) * 0.5f
            val centerY = h * 0.5f

            for (i in 0 until bars) {
                paint.color = overrideColor ?: barColors[i % barColors.size]
                val shapeWeight = if (i == 1 || i == 2) 1.0f else 0.68f
                val ripple = 0.65f + 0.35f * sin((phase + i * 1.1f).toDouble()).toFloat()
                val normH = (0.22f + 0.78f * smoothAmp * shapeWeight * ripple).coerceIn(0.20f, 1f)
                val barH = h * normH
                val left = startX + i * (barW + gap)
                barRect.set(left, centerY - barH * 0.5f, left + barW, centerY + barH * 0.5f)
                canvas.drawRoundRect(barRect, barW * 0.5f, barW * 0.5f, paint)
            }
        }
    }
}
