"""Pydantic request and response schemas for AIRA API."""

from datetime import datetime
from typing import Any, Literal, Optional
from pydantic import BaseModel, Field


# ---------- Auth ----------
class GoogleAuthRequest(BaseModel):
    """Sign up or sign in using a Google ID token or verified Google email."""

    id_token: Optional[str] = Field(
        default=None,
        description="Google Sign-In ID token obtained on Android.",
    )
    email: Optional[str] = Field(
        default=None,
        description="Google email address (used in dev mode when ALLOW_DEV_GOOGLE_AUTH=true).",
    )
    name: Optional[str] = Field(default=None, description="Display name.")
    picture: Optional[str] = Field(default=None, description="Avatar URL.")


LlmProvider = Literal["groq", "gemini", "kaggle", "gemma_local"]


class UserProfile(BaseModel):
    """Authenticated user profile stored in MongoDB."""

    user_id: str
    email: str
    name: str = ""
    picture: str = ""
    llm_provider: LlmProvider = "groq"
    has_groq_key: bool = False
    groq_key_masked: str = ""
    groq_model: str = "openai/gpt-oss-20b"
    has_gemini_key: bool = False
    gemini_key_masked: str = ""
    gemini_model: str = "gemini-flash-latest"
    has_kaggle_url: bool = False
    kaggle_base_url: str = ""
    kaggle_model: str = "qwen2.5:7b"
    local_gemma_model: str = "gemma-3-1b-it"
    noise_environment: str = "balanced"
    hybrid_mode: bool = True
    assistant_enabled: bool = False
    created_at: datetime
    updated_at: datetime


class AuthResponse(BaseModel):
    """Response returned after Google sign-up/sign-in."""

    access_token: str
    token_type: str = "bearer"
    user: UserProfile


# ---------- User Settings & Groq Key ----------
class LlmKeyUpdateRequest(BaseModel):
    """Save or update an LLM provider API key or endpoint (Groq, Gemini, or Kaggle)."""

    provider: LlmProvider = "groq"
    api_key: Optional[str] = Field(
        default=None,
        description="Provider API key (required for Groq/Gemini; optional for Kaggle).",
    )
    base_url: Optional[str] = Field(
        default=None,
        description="OpenAI-compatible base URL (used for Kaggle Ollama/vLLM endpoint).",
    )
    model: Optional[str] = Field(default=None, description="Preferred model for this provider.")
    verify_with_provider: bool = Field(
        default=False,
        description="If true, tests the key/endpoint against the provider before saving.",
    )


class LlmKeyVerifyResponse(BaseModel):
    """Result of verifying an LLM API key."""

    provider: LlmProvider
    valid: bool
    message: str
    model: str


class GroqKeyUpdateRequest(BaseModel):
    """Save or update the user's Groq API key and model."""

    api_key: str = Field(..., min_length=8, description="Groq API key (gsk_...).")
    model: Optional[str] = Field(default=None, description="Preferred Groq model.")
    verify_with_groq: bool = Field(
        default=False,
        description="If true, tests the key against Groq before saving.",
    )


class GroqKeyVerifyResponse(BaseModel):
    """Result of verifying a Groq API key."""

    valid: bool
    message: str
    model: str


class PreferencesUpdateRequest(BaseModel):
    """User personalization and hybrid AI preferences."""

    hybrid_mode: Optional[bool] = None
    assistant_enabled: Optional[bool] = None
    llm_provider: Optional[LlmProvider] = None
    groq_model: Optional[str] = None
    gemini_model: Optional[str] = None
    kaggle_base_url: Optional[str] = None
    kaggle_model: Optional[str] = None
    local_gemma_model: Optional[str] = None
    noise_environment: Optional[str] = None
    wake_word: Optional[str] = None
    voice_feedback: Optional[bool] = None
    confirm_sensitive_actions: Optional[bool] = None
    favorite_youtube_video: Optional[str] = None
    preferred_messaging_app: Optional[str] = None
    custom_shortcuts: Optional[dict[str, str]] = None


class UserPreferences(BaseModel):
    """Stored personalization profile."""

    hybrid_mode: bool = True
    assistant_enabled: bool = False
    llm_provider: LlmProvider = "groq"
    groq_model: str = "openai/gpt-oss-20b"
    gemini_model: str = "gemini-flash-latest"
    kaggle_base_url: str = ""
    kaggle_model: str = "qwen2.5:7b"
    local_gemma_model: str = "gemma-3-1b-it"
    noise_environment: str = "balanced"
    wake_word: str = "Hey AIRA"
    voice_feedback: bool = True
    confirm_sensitive_actions: bool = True
    favorite_youtube_video: str = ""
    preferred_messaging_app: str = "com.whatsapp"
    custom_shortcuts: dict[str, str] = Field(default_factory=dict)


# ---------- App Permissions ----------
class PermittedAppItem(BaseModel):
    """Single Android app entry permitted/configured by the user."""

    package_name: str = Field(..., min_length=1)
    app_name: str = Field(..., min_length=1)
    allowed: bool = True
    category: str = "general"


class AppPermissionsUpdateRequest(BaseModel):
    """Sync the full list of user-approved Android apps."""

    apps: list[PermittedAppItem]


class AppPermissionsResponse(BaseModel):
    """Current app permissions stored in MongoDB."""

    apps: list[PermittedAppItem]
    allowed_packages: list[str]
    updated_at: Optional[datetime] = None


# ---------- UI Tree & Agent ----------
class UiBounds(BaseModel):
    """Screen coordinates of a UI node."""

    left: int
    top: int
    right: int
    bottom: int


class UiTreeNode(BaseModel):
    """Compact accessibility node extracted from Android's UI Tree."""

    id: int = Field(..., description="Deterministic index assigned for this turn.")
    cls: str = Field(default="", description="Short Android class name (e.g. Button, EditText).")
    text: str = Field(default="", description="Visible text.")
    desc: str = Field(default="", description="contentDescription / accessibility label.")
    res_id: str = Field(default="", description="Short resource ID (without package prefix).")
    pkg: str = Field(default="", description="Owning package name.")
    clickable: bool = False
    editable: bool = False
    scrollable: bool = False
    checked: Optional[bool] = None
    focused: bool = False
    bounds: Optional[UiBounds] = None


class StepHistoryItem(BaseModel):
    """Previous step executed during the current voice task."""

    step: int
    action: str
    target_id: Optional[int] = None
    text_input: Optional[str] = None
    package_name: Optional[str] = None
    result: str = "executed"


ActionType = Literal[
    "tap",
    "type",
    "scroll",
    "open_app",
    "open_uri",
    "back",
    "home",
    "wait",
    "speak",
    "confirm_required",
    "done",
    "fail",
]


class ConversationTurn(BaseModel):
    """Recent 2-way voice turn for conversational context."""

    role: Literal["user", "assistant"]
    content: str


class AgentStepRequest(BaseModel):
    """Request sent by the Android Kotlin engine with the current UI Tree."""

    task_id: str = Field(..., description="Unique ID for the current voice command session.")
    command: str = Field(..., min_length=1, description="Transcribed user voice command.")
    current_package: str = Field(default="", description="Foreground app package name.")
    ui_tree: list[UiTreeNode] = Field(
        default_factory=list,
        description="Flattened interactive UI Tree from Android AccessibilityService.",
    )
    history: list[StepHistoryItem] = Field(default_factory=list)
    conversation_history: list[ConversationTurn] = Field(default_factory=list)
    installed_apps: list[PermittedAppItem] = Field(
        default_factory=list,
        description="Optional snapshot of permitted apps to resolve app names to packages.",
    )
    confirmed: bool = Field(
        default=False,
        description="True when the user explicitly confirmed a pending sensitive action.",
    )
    device_time_iso: Optional[str] = None


class AgentAction(BaseModel):
    """Structured action returned to Kotlin for execution."""

    action: ActionType
    target_id: Optional[int] = None
    text_input: Optional[str] = None
    package_name: Optional[str] = None
    direction: Optional[Literal["up", "down", "left", "right"]] = None
    submit: bool = False
    spoken_response: str = ""
    reasoning: str = ""
    requires_confirmation: bool = False
    confirmation_prompt: str = ""
    continue_conversation: bool = False
    verification_status: Literal["in_progress", "verified", "needs_retry", "blocked", "failed"] = (
        "in_progress"
    )
    source: Literal[
        "local_fast_path",
        "groq_cloud",
        "gemini_cloud",
        "kaggle_cloud",
        "safety_guard",
    ] = "groq_cloud"


class TranscribeResponse(BaseModel):
    """Speech-to-text transcription returned by Groq Whisper."""

    text: str


class TaskMemoryEntry(BaseModel):
    """Compact episodic summary of a completed task (max 5 per rolling window)."""

    command: str
    summary: str
    app: str = ""
    at: str = ""


class TaskMemoryRecordRequest(BaseModel):
    """Store a completed on-device/fast-path task summary in rolling memory."""

    command: str
    summary: str
    app_package: str = ""


class AgentVerifyRequest(BaseModel):
    """Explicit post-action verification check against the updated UI Tree."""

    task_id: str
    command: str
    expected_outcome: str
    current_package: str = ""
    ui_tree: list[UiTreeNode] = Field(default_factory=list)


class AgentVerifyResponse(BaseModel):
    """Result of observing the UI Tree to confirm task completion."""

    completed: bool
    confidence: float = Field(ge=0.0, le=1.0)
    explanation: str
    spoken_summary: str


class TaskLogEntry(BaseModel):
    """Persisted voice task execution log in MongoDB."""

    task_id: str
    command: str
    status: str
    steps_count: int
    spoken_response: str
    source: str
    created_at: datetime
