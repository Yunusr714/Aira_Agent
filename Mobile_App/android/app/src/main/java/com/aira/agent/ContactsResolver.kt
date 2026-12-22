package com.aira.agent

import android.Manifest
import android.content.Context
import android.content.pm.PackageManager
import android.provider.ContactsContract
import androidx.core.content.ContextCompat

data class ResolvedContact(
    val displayName: String,
    val phoneNumber: String,
)

sealed class ContactLookupResult {
    data class Found(val contact: ResolvedContact) : ContactLookupResult()
    data class Ambiguous(val matches: List<ResolvedContact>) : ContactLookupResult()
    data class NotFound(val query: String) : ContactLookupResult()
    data class MissingPhoneNumber(val displayName: String) : ContactLookupResult()
    object PermissionDenied : ContactLookupResult()
}

/**
 * Resolves contact display names to phone numbers using supported Android ContactsContract APIs
 * with strict runtime permission checks and explicit ambiguity/missing-number handling.
 */
object ContactsResolver {

    fun hasReadContactsPermission(context: Context): Boolean =
        ContextCompat.checkSelfPermission(
            context,
            Manifest.permission.READ_CONTACTS,
        ) == PackageManager.PERMISSION_GRANTED

    fun resolveByName(context: Context, rawQuery: String): ContactLookupResult {
        val query = rawQuery.trim()
        if (query.isBlank()) return ContactLookupResult.NotFound(rawQuery)

        // Direct phone number input bypasses contact lookup
        val digitsOnly = query.replace(Regex("[^+0-9]"), "")
        if (digitsOnly.length >= 7 && query.all { it.isDigit() || it in "+-() " }) {
            return ContactLookupResult.Found(ResolvedContact(query, digitsOnly))
        }

        if (!hasReadContactsPermission(context)) {
            return ContactLookupResult.PermissionDenied
        }

        val queryLower = query.lowercase()
        val exactWithPhone = ArrayList<ResolvedContact>()
        val partialWithPhone = ArrayList<ResolvedContact>()
        val matchedWithoutPhone = HashSet<String>()
        val seenKeys = HashSet<String>()

        val projection = arrayOf(
            ContactsContract.CommonDataKinds.Phone.DISPLAY_NAME,
            ContactsContract.CommonDataKinds.Phone.NUMBER,
        )
        val selection = "LOWER(${ContactsContract.CommonDataKinds.Phone.DISPLAY_NAME}) LIKE ?"
        val args = arrayOf("%$queryLower%")

        try {
            context.contentResolver.query(
                ContactsContract.CommonDataKinds.Phone.CONTENT_URI,
                projection,
                selection,
                args,
                "${ContactsContract.CommonDataKinds.Phone.DISPLAY_NAME} ASC",
            )?.use { cursor ->
                val nameIdx = cursor.getColumnIndex(ContactsContract.CommonDataKinds.Phone.DISPLAY_NAME)
                val numIdx = cursor.getColumnIndex(ContactsContract.CommonDataKinds.Phone.NUMBER)
                while (cursor.moveToNext()) {
                    val name = if (nameIdx >= 0) cursor.getString(nameIdx).orEmpty().trim() else ""
                    val rawNum = if (numIdx >= 0) cursor.getString(numIdx).orEmpty().trim() else ""
                    val cleanNum = rawNum.replace(Regex("[^+0-9]"), "")
                    if (name.isBlank()) continue
                    if (cleanNum.length < 7) {
                        matchedWithoutPhone.add(name)
                        continue
                    }
                    val dedupKey = "${name.lowercase()}|${cleanNum.takeLast(10)}"
                    if (!seenKeys.add(dedupKey)) continue
                    val entry = ResolvedContact(name, cleanNum)
                    if (name.equals(query, ignoreCase = true)) {
                        exactWithPhone.add(entry)
                    } else {
                        partialWithPhone.add(entry)
                    }
                }
            }
        } catch (_: SecurityException) {
            return ContactLookupResult.PermissionDenied
        } catch (_: Exception) {
            return ContactLookupResult.NotFound(query)
        }

        if (exactWithPhone.size == 1) return ContactLookupResult.Found(exactWithPhone[0])
        if (exactWithPhone.size > 1) return ContactLookupResult.Ambiguous(exactWithPhone.take(5))
        if (partialWithPhone.size == 1) return ContactLookupResult.Found(partialWithPhone[0])
        if (partialWithPhone.size > 1) return ContactLookupResult.Ambiguous(partialWithPhone.take(5))
        if (matchedWithoutPhone.isNotEmpty()) {
            return ContactLookupResult.MissingPhoneNumber(matchedWithoutPhone.first())
        }
        return ContactLookupResult.NotFound(query)
    }

    /**
     * Converts a phone number to international digits-only format for WhatsApp `wa.me` / `api.whatsapp.com` links.
     * Preserves explicit country code when `+` is present; assumes no stripping needed for >=11 digits.
     */
    fun normalizeForWhatsApp(rawNumber: String): String =
        rawNumber.replace(Regex("[^0-9]"), "")
}

