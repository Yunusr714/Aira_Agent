package com.aira.agent

import android.Manifest
import android.app.Activity
import android.content.Intent
import android.content.pm.PackageManager
import android.os.Build
import android.os.Bundle
import androidx.core.content.ContextCompat

/**
 * Handles Android's system-wide ASSIST intent (long-press side/power button or home/corner swipe)
 * when AIRA is selected as the Default Digital Assistant App.
 * Triggers AiraVoiceService into active listening over the current screen without obscuring it.
 */
class AiraAssistActivity : Activity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        val micGranted = ContextCompat.checkSelfPermission(
            this,
            Manifest.permission.RECORD_AUDIO,
        ) == PackageManager.PERMISSION_GRANTED

        if (!micGranted) {
            startActivity(
                Intent(this, MainActivity::class.java).apply {
                    addFlags(Intent.FLAG_ACTIVITY_NEW_TASK or Intent.FLAG_ACTIVITY_SINGLE_TOP)
                },
            )
            finish()
            return
        }

        val svcIntent = Intent(this, AiraVoiceService::class.java).apply {
            action = AiraVoiceService.ACTION_ASSIST_TRIGGER
        }
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            startForegroundService(svcIntent)
        } else {
            startService(svcIntent)
        }
        finish()
    }
}

