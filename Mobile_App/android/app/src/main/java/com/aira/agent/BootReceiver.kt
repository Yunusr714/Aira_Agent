package com.aira.agent

import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.os.Build

/**
 * Restarts AiraVoiceService on boot when the user left AIRA enabled.
 */
class BootReceiver : BroadcastReceiver() {
    override fun onReceive(context: Context, intent: Intent) {
        if (intent.action == Intent.ACTION_BOOT_COMPLETED &&
            AiraConfigStore.isAssistantEnabled(context)
        ) {
            val svcIntent = Intent(context, AiraVoiceService::class.java)
            try {
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
                    context.startForegroundService(svcIntent)
                } else {
                    context.startService(svcIntent)
                }
            } catch (_: SecurityException) {
                // Android 14+ restricts starting microphone foreground services directly from boot
            }
        }
    }
}
