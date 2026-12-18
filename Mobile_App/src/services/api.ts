import {
  AuthResponse,
  InstalledAppItem,
  LlmProvider,
  TaskLogEntry,
  UserPreferences,
  UserProfile,
} from '../types/aira';

// 10.0.2.2 reaches host localhost from Android Emulator; override in Settings for physical device.
export const DEFAULT_BACKEND_URL = 'http://10.0.2.2:8000';

class AiraApiClient {
  private baseUrl: string = DEFAULT_BACKEND_URL;
  private token: string | null = null;

  setConfig(baseUrl: string, token: string | null) {
    this.baseUrl = baseUrl.replace(/\/+$/, '');
    this.token = token;
  }

  getBaseUrl(): string {
    return this.baseUrl;
  }

  private async request<T>(path: string, options: RequestInit = {}): Promise<T> {
    const headers: Record<string, string> = {
      'Content-Type': 'application/json',
      ...(options.headers as Record<string, string> | undefined),
    };
    if (this.token) {
      headers.Authorization = `Bearer ${this.token}`;
    }

    const res = await fetch(`${this.baseUrl}${path}`, {
      ...options,
      headers,
    });

    if (!res.ok) {
      let detail = `HTTP ${res.status}`;
      try {
        const body = await res.json();
        if (body?.detail) {
          detail = typeof body.detail === 'string' ? body.detail : JSON.stringify(body.detail);
        }
      } catch {
        // ignore parse failure
      }
      throw new Error(detail);
    }

    return (await res.json()) as T;
  }

  async googleSignIn(params: {
    id_token?: string;
    email?: string;
    name?: string;
    picture?: string;
  }): Promise<AuthResponse> {
    return this.request<AuthResponse>('/auth/google', {
      method: 'POST',
      body: JSON.stringify(params),
    });
  }

  async getMe(): Promise<UserProfile> {
    return this.request<UserProfile>('/auth/me');
  }

  async saveLlmKey(params: {
    provider: LlmProvider;
    api_key?: string;
    base_url?: string;
    model: string;
    verify_with_provider?: boolean;
  }): Promise<UserProfile> {
    return this.request<UserProfile>('/user/llm-key', {
      method: 'PUT',
      body: JSON.stringify(params),
    });
  }

  async saveGroqKey(params: {
    api_key: string;
    model: string;
    verify_with_groq?: boolean;
  }): Promise<UserProfile> {
    return this.request<UserProfile>('/user/groq-key', {
      method: 'PUT',
      body: JSON.stringify(params),
    });
  }

  async verifyGroqKey(params?: {
    api_key?: string;
    model?: string;
  }): Promise<{valid: boolean; message: string; model: string}> {
    return this.request('/user/groq-key/verify', {
      method: 'POST',
      body: params ? JSON.stringify(params) : undefined,
    });
  }

  async getPreferences(): Promise<UserPreferences> {
    return this.request<UserPreferences>('/user/preferences');
  }

  async updatePreferences(partial: Partial<UserPreferences>): Promise<UserPreferences> {
    return this.request<UserPreferences>('/user/preferences', {
      method: 'PUT',
      body: JSON.stringify(partial),
    });
  }

  async getAppPermissions(): Promise<{
    apps: InstalledAppItem[];
    allowed_packages: string[];
  }> {
    return this.request('/permissions/apps');
  }

  async updateAppPermissions(apps: InstalledAppItem[]): Promise<{
    apps: InstalledAppItem[];
    allowed_packages: string[];
  }> {
    const payload = apps.map(a => ({
      package_name: a.package_name,
      app_name: a.app_name,
      allowed: a.allowed,
      category: a.category || 'general',
    }));
    return this.request('/permissions/apps', {
      method: 'PUT',
      body: JSON.stringify({apps: payload}),
    });
  }

  async getTaskHistory(limit = 20): Promise<TaskLogEntry[]> {
    return this.request<TaskLogEntry[]>(`/agent/history?limit=${limit}`);
  }
}

export const airaApi = new AiraApiClient();
