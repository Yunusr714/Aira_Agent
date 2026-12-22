package com.aira.agent

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class AiraPipelineUnitTest {

    @Test
    fun rejectsEmailPromptLeakageAndAnglePlaceholders() {
        val leaked = """{"subject": "<short subject>", "body": "<3 concise sentences> Never use bracket placeholders like [Your Name]."}"""
        val (email, status) = LlmOutputValidator.parseAndValidateEmail(leaked, "Draft an email requesting sick leave")
        assertNull(email)
        assertTrue("Expected leakage error, got: $status", status.contains("prompt_leakage"))
    }

    @Test
    fun rejectsSquareBracketPlaceholderInEmailBody() {
        val leaked = """{"subject": "Sick Leave Request", "body": "Dear Sir/Madam,\n\nI am unwell today and need sick leave.\n\nRegards,\n[Your Name]"}"""
        val (email, status) = LlmOutputValidator.parseAndValidateEmail(leaked, "Draft an email requesting sick leave")
        assertNull(email)
        assertEquals("prompt_leakage_in_body", status)
    }

    @Test
    fun parsesValidEmailJsonWithEscapedNewlines() {
        val raw = """```json
{"subject": "Sick Leave Request", "body": "Dear Sir/Madam,\n\nI am feeling unwell and would like to request sick leave. I kindly request your approval for my leave.\n\nThank you for your understanding."}
```"""
        val (email, status) = LlmOutputValidator.parseAndValidateEmail(raw, "Draft an email to king@gmail.com requesting for a sick leave")
        assertEquals("ok", status)
        assertNotNull(email)
        assertEquals("Sick Leave Request", email!!.subject)
        assertTrue(email.body.contains("Dear Sir/Madam,\n\nI am feeling unwell"))
    }

    @Test
    fun rejectsRepetitiveProcessingLoop() {
        val repetitive = "Based on your request, I am currently processing the command. Based on your request, I am currently processing the command. Based on your request, I am currently processing the command."
        assertTrue(LlmOutputValidator.hasRepetitionLoop(repetitive))
        assertTrue(LlmOutputValidator.hasPromptLeakage(repetitive))
    }

    @Test
    fun detectsUnpunctuatedNgramLoop() {
        val loop = "the quick brown fox jumps the quick brown fox jumps the quick brown fox jumps"
        assertTrue(LlmOutputValidator.hasRepetitionLoop(loop))
    }

    @Test
    fun detectsSingleCharLoop() {
        assertTrue(LlmOutputValidator.hasRepetitionLoop("helloooooooooooo"))
    }

    @Test
    fun parsesWhatsAppIntentPreservingExactMessage() {
        val raw = """{"action":"PREPARE_WHATSAPP_MESSAGE","parameters":{"recipient":"Abdul Yunus","message":"hii","generate_content":false}}"""
        val plan = LlmOutputValidator.parseIntentJson(raw)
        assertNotNull(plan)
        assertEquals(ActionId.PREPARE_WHATSAPP_MESSAGE, plan!!.action)
        assertEquals("Abdul Yunus", plan.recipient)
        assertEquals("hii", plan.message)
        assertFalse(plan.generateContent)
        assertNull(LlmOutputValidator.checkAppConsistency("Send a WhatsApp message to Abdul Yunus saying hii", plan))
    }

    @Test
    fun parsesDraftEmailIntent() {
        val raw = """{"action":"DRAFT_EMAIL","parameters":{"recipient":"king@gmail.com","purpose":"Request sick leave","generate_content":true}}"""
        val plan = LlmOutputValidator.parseIntentJson(raw)
        assertNotNull(plan)
        assertEquals(ActionId.DRAFT_EMAIL, plan!!.action)
        assertEquals("king@gmail.com", plan.recipient)
        assertEquals("Request sick leave", plan.purpose)
        assertTrue(plan.generateContent)
        assertNull(LlmOutputValidator.checkAppConsistency("Draft an email to king@gmail.com requesting for a sick leave", plan))
    }

    @Test
    fun blocksWhatsAppToEmailMismatch() {
        val wrongPlan = CommandIntentPlan(action = ActionId.DRAFT_EMAIL, recipient = "Abdul Yunus")
        val err = LlmOutputValidator.checkAppConsistency("Send a WhatsApp message to Abdul Yunus saying hii", wrongPlan)
        assertNotNull(err)
        assertEquals("mismatch_expected_whatsapp_got_email", err)
    }

    @Test
    fun blocksEmailToWhatsAppMismatch() {
        val wrongPlan = CommandIntentPlan(action = ActionId.PREPARE_WHATSAPP_MESSAGE, recipient = "king@gmail.com")
        val err = LlmOutputValidator.checkAppConsistency("Draft an email to king@gmail.com requesting sick leave", wrongPlan)
        assertNotNull(err)
        assertEquals("mismatch_expected_email_got_whatsapp", err)
    }

    @Test
    fun isolatesContextForFollowUpsVsUnrelatedCommands() {
        assertTrue(LlmOutputValidator.isEmailFollowUp("Make it more professional"))
        assertTrue(LlmOutputValidator.isEmailFollowUp("Rewrite that email to be shorter"))
        assertFalse(LlmOutputValidator.isEmailFollowUp("Send a WhatsApp message to Abdul Yunus saying hii"))
        assertFalse(LlmOutputValidator.isEmailFollowUp("Open YouTube"))
        assertFalse(LlmOutputValidator.isEmailFollowUp("Turn on the flashlight"))
        assertFalse(LlmOutputValidator.isEmailFollowUp("Set an alarm for 7 am"))
    }

    @Test
    fun rejectsStrSchemaTokenLeak() {
        assertTrue(LlmOutputValidator.hasPromptLeakage("str"))
        assertTrue(LlmOutputValidator.hasPromptLeakage("text_input: str|null"))
        val (msg, status) = LlmOutputValidator.validateMessageText("str")
        assertNull(msg)
        assertEquals("prompt_leakage_in_message", status)
    }

    @Test
    fun redactsEmailsAndPhonesInDiagnostics() {
        val raw = "Draft email to king@gmail.com and call +91 9876543210"
        val redacted = DiagnosticLogger.redact(raw)
        assertFalse(redacted.contains("king@gmail.com"))
        assertFalse(redacted.contains("9876543210"))
        assertTrue(redacted.contains("<redacted-email>"))
        assertTrue(redacted.contains("<redacted-phone>"))
    }

    @Test
    fun handlesMalformedJsonGracefully() {
        assertNull(LlmOutputValidator.parseIntentJson("{action: broken"))
        val (email, status) = LlmOutputValidator.parseAndValidateEmail("{subject: broken", "Draft email")
        assertNull(email)
        assertEquals("no_structured_email", status)
    }
}

