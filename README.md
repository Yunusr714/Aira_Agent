aaa# AIRA – Hybrid Voice-Controlled AI Mobile Agent

**Tagline:** *Your Phone. Your Voice. Your AI.*

## Architecture Overview

- **`Backend/` (FastAPI + MongoDB + Groq UI-Tree Agent)**
  - **Auth (`/auth/google`, `/auth/me`)**: Google email / ID-token sign-up & sign-in stored in MongoDB (`users` collection) with JWT sessions.
  - **Config & Env** (`Backend/app/config.py`, `Backend/.env`): Uses Groq (`https://api.groq.com/openai/v1`) with `openai/gpt-oss-20b`.
  - **User Settings (`/user/groq-key`, `/user/preferences`)**: Encrypts and stores the user's Groq API key (`cryptography.fernet`) plus personalization preferences in MongoDB.
  - **App Permissions (`/permissions/apps`)**: Persists the user's per-app agent allowlist in MongoDB (`permissions` collection).
  - **Hybrid UI-Tree Agent (`/agent/step`, `/agent/verify`, `/agent/history`)**:
    1. **On-device / Fast-Path** handles simple commands (time, date, navigation, single permitted app opens) immediately without cloud latency.
    2. **Groq UI-Tree Planner** analyzes the compact Android Accessibility UI Tree (no screenshots needed), enforces the permitted-apps allowlist, gates sensitive actions (send message, payments, bookings) behind explicit user confirmation, and logs task history to MongoDB.

- **`Mobile_App/` (React Native + Native Android Kotlin Engine)**
  - **Google Sign-In Screen** (`src/screens/AuthScreen.tsx`)
  - **Screen 1 — Assistant (`src/screens/AssistantScreen.tsx`)**: Big On/Off toggle that starts/stops the Android `AiraVoiceService` foreground service so `"Hey AIRA"` works even when the app is closed.
  - **Screen 2 — Permissions (`src/screens/PermissionsScreen.tsx`)**: Accessibility & Overlay toggles + searchable list of all installed Android apps to grant/revoke AIRA agent access.
  - **Screen 3 — Settings (`src/screens/SettingsScreen.tsx`)**: Groq API key input (with Show/Hide and Verify & Save), Groq model selector, Hybrid AI toggle, personalization preferences, and Backend URL.
  - **Kotlin Native Engine (`android/app/src/main/java/com/aira/agent/`)**:
    - `AiraVoiceService.kt`: Foreground service (`START_STICKY`) with continuous `"Hey AIRA"` speech recognition + `TextToSpeech` + voice confirmation.
    - `AiraAccessibilityService.kt` + `UiTreeExtractor.kt`: Extracts compact live UI Trees and executes `tap`, `type`, `scroll`, `back`, `home`, `open_app` strictly on permitted packages.
    - `LocalIntentEngine.kt`: On-device instant fast-path (time, date, battery, home/back, permitted app launch).
    - `AgentLoopRunner.kt`: Multi-step Observe -> Reason -> Guard -> Act -> Verify loop.

## Running the Backend

1. Ensure MongoDB is running locally on `mongodb://localhost:27017` (or update `Backend/.env`).
2. Activate the virtual environment and start FastAPI:
   ```powershell
   cd Backend
   .\.venv\Scripts\uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
   ```
3. Run backend tests:
   ```powershell
   Backend\.venv\Scripts\pytest.exe Backend\tests -v
   ```

## Running the Mobile App (Android)

1. Install JavaScript dependencies inside `Mobile_App/`:
   ```powershell
   cd Mobile_App
   npm install
   ```
2. Start Metro and run on an Android emulator or USB-connected device:
   ```powershell
   npx react-native run-android
   ```
   - On Android Emulator, the default backend URL `http://10.0.2.2:8000` points to your host machine's port `8000`.
   - On a physical phone over Wi-Fi, set the Backend URL in the Auth or Settings screen to `http://<your-pc-lan-ip>:8000`.
3. In **Screen 2 (Permissions)**, enable **Accessibility UI-Tree Service** and toggle on the apps you want AIRA to control.
4. In **Screen 3 (Settings)**, paste your **Groq API key** (`gsk_...`) and tap **Save Key** or **Verify & Save**.
5. In **Screen 1 (Assistant)**, tap the **ON** button and say `"Hey AIRA, what's the time?"` or `"Hey AIRA, open WhatsApp and send a message to Krishna"`.
