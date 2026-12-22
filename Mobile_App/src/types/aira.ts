export type LlmProvider = 'gemma_local' | 'kaggle';
export type LocalModelId = 'gemma_3_1b' | 'qwen_3_5_2b' | 'kaggle_gpu';

export interface KaggleConfigStatus {
  ready: boolean;
  baseUrl: string;
  model: string;
  activeModel?: string;
}

export interface KaggleTestResult {
  ok: boolean;
  message: string;
  availableModels: string[];
}

export type AssistantWireState =
  | 'idle'
  | 'listening'
  | 'awake'
  | 'processing'
  | 'executing'
  | 'speaking'
  | 'awaiting_confirmation'
  | 'error';

export type NoiseEnvironment = 'balanced' | 'classroom' | 'canteen' | 'outdoor';

export interface InstalledAppItem {
  package_name: string;
  app_name: string;
  allowed: boolean;
  is_system?: boolean;
  category?: string;
  icon_uri?: string | null;
}

export interface UserProfile {
  id: string;
  email: string;
  name?: string;
  picture?: string;
  llm_provider: LlmProvider | string;
  has_groq_key: boolean;
  groq_key_masked: string;
  groq_model: string;
  has_gemini_key: boolean;
  gemini_key_masked: string;
  gemini_model: string;
  has_kaggle_url: boolean;
  kaggle_base_url: string;
  kaggle_model: string;
  permitted_apps: InstalledAppItem[];
  hybrid_mode: boolean;
  require_sensitive_confirmation: boolean;
  wake_word_enabled: boolean;
}

export interface AuthResponse {
  access_token: string;
  token_type: string;
  user: UserProfile;
}

export interface UserPreferences {
  hybrid_mode: boolean;
  require_sensitive_confirmation: boolean;
  wake_word_enabled: boolean;
  llm_provider: LlmProvider | string;
  groq_model: string;
  gemini_model: string;
  kaggle_base_url: string;
  kaggle_model: string;
}

export interface TaskLogEntry {
  id: string;
  command: string;
  intent?: string;
  reply?: string;
  status: string;
  source?: string;
  steps?: number;
  created_at: string;
}

export interface AssistantStatus {
  running: boolean;
  state: AssistantWireState;
  message: string;
  lastCommand: string;
  pendingConfirmationPrompt?: string | null;
}

export interface LocalModelStatus {
  ready: boolean;
  sizeMb: number;
  path: string;
  defaultUrl?: string;
  deleted?: boolean;
}

export interface DownloadProgress {
  percent: number;
  downloadedMb: number;
  totalMb: number;
}

export interface BenchmarkMetrics {
  sampleCount: number;
  avgAsrMs: number;
  avgLlmMs: number;
  avgTtsFirstAudioMs: number;
  avgActionMs: number;
  avgTotalMs: number;
  lastProvider: string;
  lastEscalated: boolean;
  noiseEnvironment: NoiseEnvironment | string;
  hasPicovoiceKey: boolean;
  gemmaReady: boolean;
  qwenReady?: boolean;
  kaggleReady?: boolean;
  kaggleBaseUrl?: string;
  kaggleModel?: string;
  activeLocalModel?: LocalModelId | string;
  voskReady: boolean;
}

export type ChatEventType = 'user' | 'assistant' | 'step' | 'confirm_card' | 'error';

export interface ChatEvent {
  type: ChatEventType;
  text: string;
  metaJson?: string | null;
  timestamp: number;
}

export interface ChatConfirmDraft {
  to?: string;
  subject?: string;
  body?: string;
  app?: string;
  action?: string;
  previewText?: string;
  command?: string;
  resolved?: 'confirmed' | 'cancelled';
}

export interface ChatMessage {
  id: string;
  role: 'user' | 'assistant' | 'step' | 'confirm_card' | 'error';
  text: string;
  timestamp: number;
  draft?: ChatConfirmDraft;
}
