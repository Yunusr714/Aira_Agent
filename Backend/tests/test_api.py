"""Unit and integration tests for AIRA FastAPI backend."""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

# Ensure Backend/ is importable and run against in-memory MongoDB store for isolated tests
BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

os.environ["USE_INMEMORY_DB"] = "true"
os.environ["ALLOW_DEV_GOOGLE_AUTH"] = "true"

from fastapi.testclient import TestClient  # noqa: E402

from app.main import create_app  # noqa: E402
from app.models.schemas import UiBounds, UiTreeNode  # noqa: E402
from app.services.ui_tree import format_ui_tree_for_llm  # noqa: E402


class TestAiraBackend(unittest.TestCase):
    """End-to-end API tests covering auth, permissions, Groq key storage, and UI Tree agent."""

    def setUp(self) -> None:
        self.app = create_app()
        self._cm = TestClient(self.app)
        self.client = self._cm.__enter__()

    def tearDown(self) -> None:
        self._cm.__exit__(None, None, None)

    def _auth_headers(self, email: str = "krishna.user@gmail.com") -> dict[str, str]:
        resp = self.client.post(
            "/auth/google",
            json={"email": email, "name": "Krishna"},
        )
        self.assertEqual(resp.status_code, 200, resp.text)
        token = resp.json()["access_token"]
        return {"Authorization": f"Bearer {token}"}

    def test_health(self) -> None:
        resp = self.client.get("/health")
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["status"], "ok")
        self.assertEqual(body["db_mode"], "inmemory")

    def test_google_signup_and_groq_key_storage(self) -> None:
        headers = self._auth_headers("aira.tester@gmail.com")

        me = self.client.get("/auth/me", headers=headers)
        self.assertEqual(me.status_code, 200)
        self.assertFalse(me.json()["has_groq_key"])

        save_key = self.client.put(
            "/user/groq-key",
            headers=headers,
            json={"api_key": "gsk_super_secret_test_key_1234", "model": "openai/gpt-oss-20b"},
        )
        self.assertEqual(save_key.status_code, 200, save_key.text)
        profile = save_key.json()
        self.assertTrue(profile["has_groq_key"])
        self.assertEqual(profile["groq_key_masked"], "gsk_...1234")
        self.assertEqual(profile["groq_model"], "openai/gpt-oss-20b")

    def test_permissions_and_fast_path(self) -> None:
        headers = self._auth_headers()
        perms = self.client.put(
            "/permissions/apps",
            headers=headers,
            json={
                "apps": [
                    {
                        "package_name": "com.whatsapp",
                        "app_name": "WhatsApp",
                        "allowed": True,
                        "category": "messaging",
                    },
                    {
                        "package_name": "net.one97.paytm",
                        "app_name": "Paytm",
                        "allowed": False,
                        "category": "finance",
                    },
                ]
            },
        )
        self.assertEqual(perms.status_code, 200)
        self.assertEqual(perms.json()["allowed_packages"], ["com.whatsapp"])

        # Time fast-path works even without a Grok key
        time_resp = self.client.post(
            "/agent/step",
            headers=headers,
            json={
                "task_id": "t-time",
                "command": "Hey AIRA, what's the time?",
                "device_time_iso": "2026-12-12T14:35:00+05:30",
            },
        )
        self.assertEqual(time_resp.status_code, 200)
        self.assertEqual(time_resp.json()["action"], "done")
        self.assertEqual(time_resp.json()["source"], "local_fast_path")
        self.assertIn("2:35 PM", time_resp.json()["spoken_response"])

        # Permitted app fast-path
        open_ok = self.client.post(
            "/agent/step",
            headers=headers,
            json={"task_id": "t-open-wa", "command": "Open WhatsApp"},
        )
        self.assertEqual(open_ok.status_code, 200)
        self.assertEqual(open_ok.json()["action"], "open_app")
        self.assertEqual(open_ok.json()["package_name"], "com.whatsapp")

        # Blocked app fast-path
        open_blocked = self.client.post(
            "/agent/step",
            headers=headers,
            json={"task_id": "t-open-paytm", "command": "Open Paytm"},
        )
        self.assertEqual(open_blocked.status_code, 200)
        self.assertEqual(open_blocked.json()["action"], "fail")
        self.assertEqual(open_blocked.json()["verification_status"], "blocked")

    def test_ui_tree_formatter_filters_noise(self) -> None:
        nodes = [
            UiTreeNode(id=0, cls="FrameLayout", pkg="com.whatsapp"),
            UiTreeNode(
                id=1,
                cls="ImageButton",
                desc="Send",
                res_id="send",
                pkg="com.whatsapp",
                clickable=True,
                bounds=UiBounds(left=900, top=1800, right=1050, bottom=1950),
            ),
        ]
        rendered = format_ui_tree_for_llm(nodes)
        self.assertNotIn("[0]", rendered)
        self.assertNotIn("bounds", rendered)
        self.assertIn('[1] ImgBtn d="Send" (tap)', rendered)

    def test_groq_ui_tree_step_and_confirmation_guard(self) -> None:
        headers = self._auth_headers()
        self.client.put(
            "/user/groq-key",
            headers=headers,
            json={"api_key": "gsk_test_key_9999"},
        )
        self.client.put(
            "/permissions/apps",
            headers=headers,
            json={
                "apps": [
                    {
                        "package_name": "com.whatsapp",
                        "app_name": "WhatsApp",
                        "allowed": True,
                    }
                ]
            },
        )

        mock_llm_response = (
            '{"action":"tap","target_id":5,"spoken_response":"Sending message now.",'
            '"reasoning":"Tap send button","requires_confirmation":false,'
            '"verification_status":"in_progress"}'
        )

        ui_tree = [
            {
                "id": 5,
                "cls": "ImageButton",
                "desc": "Send",
                "res_id": "send",
                "pkg": "com.whatsapp",
                "clickable": True,
            }
        ]

        with patch("app.services.groq_agent._call_groq_chat", new=AsyncMock(return_value=mock_llm_response)):
            # First call without confirmation must trigger safety guard confirmation gate
            step1 = self.client.post(
                "/agent/step",
                headers=headers,
                json={
                    "task_id": "t-wa-send",
                    "command": "Send hello to Krishna on WhatsApp",
                    "current_package": "com.whatsapp",
                    "ui_tree": ui_tree,
                    "confirmed": False,
                },
            )
            self.assertEqual(step1.status_code, 200)
            self.assertEqual(step1.json()["action"], "confirm_required")
            self.assertTrue(step1.json()["requires_confirmation"])

            # After confirmation, tap proceeds
            step2 = self.client.post(
                "/agent/step",
                headers=headers,
                json={
                    "task_id": "t-wa-send",
                    "command": "Send hello to Krishna on WhatsApp",
                    "current_package": "com.whatsapp",
                    "ui_tree": ui_tree,
                    "confirmed": True,
                },
            )
            self.assertEqual(step2.status_code, 200)
            self.assertEqual(step2.json()["action"], "tap")
            self.assertEqual(step2.json()["target_id"], 5)

        # Verify endpoint
        verify_mock = (
            '{"completed":true,"confidence":0.96,'
            '"explanation":"Message bubble visible in chat.",'
            '"spoken_summary":"Message sent to Krishna."}'
        )
        with patch("app.services.groq_agent._call_groq_chat", new=AsyncMock(return_value=verify_mock)):
            ver = self.client.post(
                "/agent/verify",
                headers=headers,
                json={
                    "task_id": "t-wa-send",
                    "command": "Send hello to Krishna on WhatsApp",
                    "expected_outcome": "Message appears in WhatsApp chat",
                    "current_package": "com.whatsapp",
                    "ui_tree": ui_tree,
                },
            )
            self.assertEqual(ver.status_code, 200)
            self.assertTrue(ver.json()["completed"])
            self.assertGreater(ver.json()["confidence"], 0.9)

    def test_voice_transcribe_and_conversational_followup(self) -> None:
        headers = self._auth_headers()
        self.client.put(
            "/user/groq-key",
            headers=headers,
            json={"api_key": "gsk_test_key_9999"},
        )

        with patch(
            "app.routers.agent.transcribe_audio_with_groq",
            new=AsyncMock(return_value="Hey AIRA, how are you?"),
        ):
            tr = self.client.post(
                "/agent/transcribe",
                headers=headers,
                files={"file": ("speech.wav", b"RIFF0000WAVEfmt ", "audio/wav")},
            )
            self.assertEqual(tr.status_code, 200, tr.text)
            self.assertEqual(tr.json()["text"], "Hey AIRA, how are you?")

        chat_mock = (
            '{"action":"done","spoken_response":"I am doing great! How can I help you today?",'
            '"reasoning":"Conversational greeting","continue_conversation":true,'
            '"verification_status":"verified"}'
        )
        with patch("app.services.groq_agent._call_groq_chat", new=AsyncMock(return_value=chat_mock)):
            step = self.client.post(
                "/agent/step",
                headers=headers,
                json={
                    "task_id": "t-chat",
                    "command": "how are you",
                    "conversation_history": [{"role": "user", "content": "Hey AIRA"}],
                },
            )
            self.assertEqual(step.status_code, 200)
            self.assertEqual(step.json()["action"], "done")
            self.assertTrue(step.json()["continue_conversation"])
            self.assertIn("How can I help", step.json()["spoken_response"])

    def test_tolerant_llm_json_normalization(self) -> None:
        headers = self._auth_headers()
        self.client.put(
            "/user/groq-key",
            headers=headers,
            json={"api_key": "gsk_test_key_9999"},
        )
        # Simulate gpt-oss-20b returning nulls, action synonyms, string target_id, etc.
        quirky_llm = (
            '{"action":"click","target_id":"[12]","text_input":null,"package_name":null,'
            '"direction":"none","submit":null,"spoken_response":"Tapping search.",'
            '"reasoning":null,"requires_confirmation":null,"confirmation_prompt":null,'
            '"continue_conversation":null,"verification_status":"completed"}'
        )
        with patch("app.services.groq_agent._call_groq_chat", new=AsyncMock(return_value=quirky_llm)):
            resp = self.client.post(
                "/agent/step",
                headers=headers,
                json={
                    "task_id": "t-quirk",
                    "command": "Search in YouTube",
                    "ui_tree": [{"id": 12, "cls": "EditText", "text": "Search", "clickable": True}],
                },
            )
            self.assertEqual(resp.status_code, 200)
            body = resp.json()
            self.assertEqual(body["action"], "tap")
            self.assertEqual(body["target_id"], 12)
            self.assertIsNone(body["direction"])
            self.assertEqual(body["confirmation_prompt"], "")
            self.assertEqual(body["verification_status"], "verified")

    def test_gemini_provider_key_agent_and_audio(self) -> None:
        headers = self._auth_headers("gemini.user@gmail.com")
        save = self.client.put(
            "/user/llm-key",
            headers=headers,
            json={
                "provider": "gemini",
                "api_key": "AIzaSyTestGeminiKey1234",
                "model": "gemini-flash-latest",
            },
        )
        self.assertEqual(save.status_code, 200, save.text)
        profile = save.json()
        self.assertEqual(profile["llm_provider"], "gemini")
        self.assertTrue(profile["has_gemini_key"])
        self.assertEqual(profile["gemini_key_masked"], "AIza...1234")
        self.assertEqual(profile["gemini_model"], "gemini-flash-latest")

        with patch(
            "app.routers.agent.transcribe_audio_with_gemini",
            new=AsyncMock(return_value="Hey AIRA, tell me a fact"),
        ):
            tr = self.client.post(
                "/agent/transcribe",
                headers=headers,
                files={"file": ("speech.wav", b"RIFF0000WAVEfmt ", "audio/wav")},
            )
            self.assertEqual(tr.status_code, 200)
            self.assertEqual(tr.json()["text"], "Hey AIRA, tell me a fact")

        gemini_reply = (
            '{"action":"done","spoken_response":"Octopuses have three hearts.",'
            '"continue_conversation":true,"verification_status":"verified"}'
        )
        with patch("app.services.groq_agent._call_gemini_chat", new=AsyncMock(return_value=gemini_reply)):
            step = self.client.post(
                "/agent/step",
                headers=headers,
                json={"task_id": "t-gem", "command": "tell me a fact"},
            )
            self.assertEqual(step.status_code, 200)
            self.assertEqual(step.json()["source"], "gemini_cloud")
            self.assertTrue(step.json()["continue_conversation"])
            self.assertIn("Octopuses", step.json()["spoken_response"])

    def test_kaggle_qwen_provider(self) -> None:
        headers = self._auth_headers("kaggle.user@gmail.com")
        save = self.client.put(
            "/user/llm-key",
            headers=headers,
            json={
                "provider": "kaggle",
                "base_url": "https://a40f-35-253-7-7.ngrok-free.app/v1",
                "model": "qwen2.5:7b",
            },
        )
        self.assertEqual(save.status_code, 200, save.text)
        profile = save.json()
        self.assertEqual(profile["llm_provider"], "kaggle")
        self.assertTrue(profile["has_kaggle_url"])
        self.assertEqual(profile["kaggle_model"], "qwen2.5:7b")

        qwen_reply = (
            '{"action":"done","spoken_response":"Kaggle Qwen is ready to help.",'
            '"continue_conversation":true,"verification_status":"verified"}'
        )
        with patch("app.services.groq_agent._call_kaggle_chat", new=AsyncMock(return_value=qwen_reply)):
            step = self.client.post(
                "/agent/step",
                headers=headers,
                json={"task_id": "t-kag", "command": "hello qwen"},
            )
            self.assertEqual(step.status_code, 200)
            self.assertEqual(step.json()["source"], "kaggle_cloud")
            self.assertIn("Kaggle Qwen", step.json()["spoken_response"])

    def test_five_task_rolling_memory_clears_on_sixth(self) -> None:
        headers = self._auth_headers("memory-user@example.com")
        for idx in range(1, 6):
            res = self.client.post(
                "/agent/memory",
                headers=headers,
                json={
                    "command": f"task {idx}",
                    "summary": f"Completed task {idx}",
                    "app_package": "com.example.app",
                },
            )
            self.assertEqual(res.status_code, 200)
            self.assertEqual(len(res.json()), idx)

        mem5 = self.client.get("/agent/memory", headers=headers)
        self.assertEqual(mem5.status_code, 200)
        self.assertEqual(len(mem5.json()), 5)

        sixth = self.client.post(
            "/agent/memory",
            headers=headers,
            json={
                "command": "task 6",
                "summary": "Completed task 6",
                "app_package": "com.example.app",
            },
        )
        self.assertEqual(sixth.status_code, 200)
        self.assertEqual(len(sixth.json()), 1)
        self.assertEqual(sixth.json()[0]["command"], "task 6")

        cleared = self.client.delete("/agent/memory", headers=headers)
        self.assertEqual(cleared.status_code, 200)
        self.assertEqual(cleared.json()["status"], "cleared")
        mem_after = self.client.get("/agent/memory", headers=headers)
        self.assertEqual(mem_after.status_code, 200)
        self.assertEqual(len(mem_after.json()), 0)

    def test_switch_from_kaggle_to_saved_gemini_does_not_hit_kaggle(self) -> None:
        headers = self._auth_headers("switch-user@example.com")
        # 1. Save a Gemini key first (even if client sends legacy gemini-2.5-flash, it auto-upgrades)
        self.assertEqual(
            self.client.put(
                "/user/llm-key",
                headers=headers,
                json={"provider": "gemini", "api_key": "AIzaSySwitchTest1234", "model": "gemini-2.5-flash"},
            ).json()["gemini_model"],
            "gemini-flash-latest",
        )
        # 2. Switch to an offline Kaggle URL
        self.assertEqual(
            self.client.put(
                "/user/llm-key",
                headers=headers,
                json={"provider": "kaggle", "base_url": "https://dead-ngrok.example/v1", "model": "qwen2.5:7b"},
            ).status_code,
            200,
        )
        # 3. Switch back to Gemini without re-sending api_key (reuses saved key & updates model)
        reactivated = self.client.put(
            "/user/llm-key",
            headers=headers,
            json={"provider": "gemini", "model": "gemini-flash-lite-latest"},
        )
        self.assertEqual(reactivated.status_code, 200, reactivated.text)
        self.assertEqual(reactivated.json()["llm_provider"], "gemini")
        self.assertEqual(reactivated.json()["gemini_model"], "gemini-flash-lite-latest")

        # 4. Run /agent/step and ensure Kaggle is NEVER called
        gemini_reply = (
            '{"action":"done","spoken_response":"Using Gemini Flash Latest only.",'
            '"continue_conversation":true,"verification_status":"verified"}'
        )
        kaggle_mock = AsyncMock(side_effect=RuntimeError("Kaggle ngrok tunnel is offline"))
        with (
            patch("app.services.groq_agent._call_kaggle_chat", new=kaggle_mock),
            patch("app.services.groq_agent._call_gemini_chat", new=AsyncMock(return_value=gemini_reply)) as gem_mock,
        ):
            step = self.client.post(
                "/agent/step",
                headers=headers,
                json={"task_id": "t-switch", "command": "tell me a joke"},
            )
            self.assertEqual(step.status_code, 200, step.text)
            self.assertEqual(step.json()["source"], "gemini_cloud")
            kaggle_mock.assert_not_awaited()
            gem_mock.assert_awaited_once()
            self.assertEqual(gem_mock.call_args.kwargs["model"], "gemini-flash-lite-latest")

    def test_deprecated_gemini_env_default_upgrades_safely(self) -> None:
        from app.config import Settings
        from app.services.groq_agent import resolve_gemini_model

        stale_settings = Settings(gemini_default_model="gemini-2.5-flash")
        self.assertEqual(resolve_gemini_model("gemini-2.5-flash", stale_settings), "gemini-flash-latest")
        self.assertEqual(resolve_gemini_model("", stale_settings), "gemini-flash-latest")

    def test_open_uri_intent_toolbox_and_onscreen_awareness(self) -> None:
        headers = self._auth_headers("phase2-user@example.com")
        self.assertEqual(
            self.client.put(
                "/user/llm-key",
                headers=headers,
                json={"provider": "gemini", "api_key": "AIzaSyPhase2Test1234", "model": "gemini-flash-latest"},
            ).status_code,
            200,
        )
        self.assertEqual(
            self.client.put(
                "/permissions/apps",
                headers=headers,
                json={
                    "apps": [
                        {"package_name": "com.google.android.apps.maps", "app_name": "Maps", "allowed": True},
                        {"package_name": "com.whatsapp", "app_name": "WhatsApp", "allowed": True},
                    ]
                },
            ).status_code,
            200,
        )

        maps_uri = (
            '{"action":"open_uri","package_name":"com.google.android.apps.maps",'
            '"text_input":"geo:0,0?q=restaurants near me",'
            '"spoken_response":"Searching nearby restaurants on Maps.","verification_status":"in_progress"}'
        )
        with patch("app.services.groq_agent._call_gemini_chat", new=AsyncMock(return_value=maps_uri)):
            step = self.client.post(
                "/agent/step",
                headers=headers,
                json={"task_id": "t-p2-maps", "command": "find a restaurant on Google Maps"},
            )
            self.assertEqual(step.status_code, 200, step.text)
            self.assertEqual(step.json()["action"], "open_uri")
            self.assertEqual(step.json()["text_input"], "geo:0,0?q=restaurants near me")

        tel_uri = (
            '{"action":"open_uri","text_input":"tel:+919876543210",'
            '"spoken_response":"Dialing Krishna.","verification_status":"in_progress"}'
        )
        with patch("app.services.groq_agent._call_gemini_chat", new=AsyncMock(return_value=tel_uri)):
            guarded = self.client.post(
                "/agent/step",
                headers=headers,
                json={"task_id": "t-p2-tel", "command": "call +919876543210", "confirmed": False},
            )
            self.assertEqual(guarded.status_code, 200)
            self.assertEqual(guarded.json()["action"], "confirm_required")
            self.assertTrue(guarded.json()["requires_confirmation"])

        # Already inside WhatsApp -> "Open WhatsApp" skips open_app fast-path and grounds in live UI Tree
        onscreen_reply = (
            '{"action":"done","spoken_response":"WhatsApp is open with chats from Krishna. Who should I message?",'
            '"continue_conversation":true,"verification_status":"verified"}'
        )
        with patch("app.services.groq_agent._call_gemini_chat", new=AsyncMock(return_value=onscreen_reply)):
            step_fg = self.client.post(
                "/agent/step",
                headers=headers,
                json={
                    "task_id": "t-p2-fg",
                    "command": "Open WhatsApp",
                    "current_package": "com.whatsapp",
                    "ui_tree": [{"id": 1, "cls": "TextView", "text": "Krishna", "clickable": True}],
                },
            )
            self.assertEqual(step_fg.status_code, 200)
            self.assertEqual(step_fg.json()["action"], "done")
            self.assertTrue(step_fg.json()["continue_conversation"])
            self.assertIn("Krishna", step_fg.json()["spoken_response"])

    def test_gemma_local_provider_and_cloud_escalation(self) -> None:
        headers = self._auth_headers("gemma-local@example.com")
        # Save a Groq cloud fallback key first, then activate gemma_local
        self.assertEqual(
            self.client.put(
                "/user/llm-key",
                headers=headers,
                json={"provider": "groq", "api_key": "gsk_cloud_fallback_1234", "model": "openai/gpt-oss-20b"},
            ).status_code,
            200,
        )
        local_save = self.client.put(
            "/user/llm-key",
            headers=headers,
            json={"provider": "gemma_local", "model": "gemma-3-1b-it"},
        )
        self.assertEqual(local_save.status_code, 200, local_save.text)
        self.assertEqual(local_save.json()["llm_provider"], "gemma_local")
        self.assertEqual(local_save.json()["local_gemma_model"], "gemma-3-1b-it")

        prefs = self.client.put(
            "/user/preferences",
            headers=headers,
            json={"noise_environment": "canteen"},
        )
        self.assertEqual(prefs.status_code, 200)
        self.assertEqual(prefs.json()["noise_environment"], "canteen")

        # When device escalates to /agent/step under gemma_local, backend falls back to Groq cloud key
        escalated_reply = (
            '{"action":"done","spoken_response":"Handled via cloud escalation.",'
            '"continue_conversation":true,"verification_status":"verified"}'
        )
        with patch("app.services.groq_agent._call_groq_chat", new=AsyncMock(return_value=escalated_reply)):
            step = self.client.post(
                "/agent/step",
                headers=headers,
                json={"task_id": "t-gemma-esc", "command": "book a train ticket for tomorrow"},
            )
            self.assertEqual(step.status_code, 200, step.text)
            self.assertEqual(step.json()["source"], "groq_cloud")
            self.assertIn("cloud escalation", step.json()["spoken_response"])

    def test_websocket_streaming_converse_and_barge_in(self) -> None:
        auth = self.client.post(
            "/auth/google",
            json={"email": "ws-user@example.com", "name": "WS"},
        )
        self.assertEqual(auth.status_code, 200)
        token = auth.json()["access_token"]
        headers = {"Authorization": f"Bearer {token}"}
        self.client.put(
            "/user/llm-key",
            headers=headers,
            json={"provider": "groq", "api_key": "gsk_ws_test_1234", "model": "openai/gpt-oss-20b"},
        )

        llm_reply = (
            '{"action":"done","spoken_response":"First sentence. Second sentence!",'
            '"continue_conversation":true,"verification_status":"verified"}'
        )
        with (
            patch("app.routers.stream.transcribe_audio_with_groq", new=AsyncMock(return_value="tell me something")),
            patch("app.services.groq_agent._call_groq_chat", new=AsyncMock(return_value=llm_reply)),
        ):
            with self.client.websocket_connect(f"/agent/ws/converse?token={token}") as ws:
                ws.send_json({"type": "audio_start"})
                ws.send_bytes(b"\x01\x00" * 2400)
                ws.send_json({"type": "audio_end", "plan": True, "task_id": "t-ws-1"})

                final_evt = ws.receive_json()
                self.assertEqual(final_evt["type"], "asr_final")
                self.assertEqual(final_evt["text"], "tell me something")

                c1 = ws.receive_json()
                c2 = ws.receive_json()
                self.assertEqual(c1, {"type": "tts_chunk", "text": "First sentence."})
                self.assertEqual(c2, {"type": "tts_chunk", "text": "Second sentence!"})

                act = ws.receive_json()
                self.assertEqual(act["type"], "action")
                self.assertEqual(act["payload"]["action"], "done")

                ws.send_json({"type": "barge_in"})
                ack = ws.receive_json()
                self.assertEqual(ack["type"], "barge_in_ack")


if __name__ == "__main__":
    unittest.main()
