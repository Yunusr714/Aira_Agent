import {
  NativeEventEmitter,
  NativeModules,
  PermissionsAndroid,
  Platform,
} from 'react-native';
import {
  AssistantStatus,
  BenchmarkMetrics,
  ChatEvent,
  DownloadProgress,
  InstalledAppItem,
  KaggleConfigStatus,
  KaggleTestResult,
  LocalModelStatus,
} from '../types/aira';

const NativeAira = NativeModules.AiraNativeModule;
const emitter = NativeAira ? new NativeEventEmitter(NativeAira) : null;

export const AiraBridge = {
  async requestRuntimeAudioPermissions(): Promise<boolean> {
    if (Platform.OS !== 'android') {
      return true;
    }
    const grants = await PermissionsAndroid.requestMultiple([
      PermissionsAndroid.PERMISSIONS.RECORD_AUDIO,
      ...(Platform.Version >= 33
        ? [PermissionsAndroid.PERMISSIONS.POST_NOTIFICATIONS]
        : []),
    ]);
    return (
      grants[PermissionsAndroid.PERMISSIONS.RECORD_AUDIO] ===
      PermissionsAndroid.RESULTS.GRANTED
    );
  },

  async startAssistant(): Promise<boolean> {
    if (!NativeAira?.startAssistant) return false;
    return NativeAira.startAssistant();
  },

  async stopAssistant(): Promise<boolean> {
    if (!NativeAira?.stopAssistant) return false;
    return NativeAira.stopAssistant();
  },

  async getAssistantStatus(): Promise<AssistantStatus> {
    if (!NativeAira?.getAssistantStatus) {
      return {
        running: false,
        state: 'idle',
        message: 'AIRA Local Agent Ready',
        lastCommand: '',
      };
    }
    return NativeAira.getAssistantStatus();
  },

  async runTextCommand(command: string): Promise<boolean> {
    if (!NativeAira?.runTextCommand) return false;
    return NativeAira.runTextCommand(command);
  },

  async respondToConfirmation(confirmed: boolean): Promise<boolean> {
    if (!NativeAira?.respondToConfirmation) return false;
    return NativeAira.respondToConfirmation(confirmed);
  },

  async getInstalledApps(): Promise<InstalledAppItem[]> {
    if (!NativeAira?.getInstalledApps) return [];
    return NativeAira.getInstalledApps();
  },

  async setPermittedApps(packageNames: string[]): Promise<boolean> {
    if (!NativeAira?.setPermittedApps) return false;
    return NativeAira.setPermittedApps(packageNames);
  },

  async isAccessibilityEnabled(): Promise<boolean> {
    if (!NativeAira?.isAccessibilityEnabled) return false;
    return NativeAira.isAccessibilityEnabled();
  },

  async openAccessibilitySettings(): Promise<boolean> {
    if (!NativeAira?.openAccessibilitySettings) return false;
    return NativeAira.openAccessibilitySettings();
  },

  async hasOverlayPermission(): Promise<boolean> {
    if (!NativeAira?.hasOverlayPermission) return false;
    return NativeAira.hasOverlayPermission();
  },

  async requestOverlayPermission(): Promise<boolean> {
    if (!NativeAira?.requestOverlayPermission) return false;
    return NativeAira.requestOverlayPermission();
  },

  async isIgnoringBatteryOptimizations(): Promise<boolean> {
    if (!NativeAira?.isIgnoringBatteryOptimizations) return false;
    return NativeAira.isIgnoringBatteryOptimizations();
  },

  async requestIgnoreBatteryOptimizations(): Promise<boolean> {
    if (!NativeAira?.requestIgnoreBatteryOptimizations) return false;
    return NativeAira.requestIgnoreBatteryOptimizations();
  },

  async syncRuntimeConfig(
    backendUrl: string,
    authToken: string,
    hybridMode: boolean,
  ): Promise<boolean> {
    if (!NativeAira?.syncRuntimeConfig) return false;
    return NativeAira.syncRuntimeConfig(backendUrl, authToken, hybridMode);
  },

  async setActiveLlmProvider(provider: string): Promise<string> {
    if (!NativeAira?.setActiveLlmProvider) return 'gemma_3_1b';
    return NativeAira.setActiveLlmProvider(provider);
  },

  async getActiveLocalModel(): Promise<string> {
    if (!NativeAira?.getActiveLocalModel) return 'gemma_3_1b';
    return NativeAira.getActiveLocalModel();
  },

  async setActiveLocalModel(modelId: string): Promise<string> {
    if (!NativeAira?.setActiveLocalModel) return modelId;
    return NativeAira.setActiveLocalModel(modelId);
  },

  async getLocalVoiceModelStatus(): Promise<LocalModelStatus> {
    if (!NativeAira?.getLocalVoiceModelStatus) {
      return {ready: false, sizeMb: 0, path: ''};
    }
    return NativeAira.getLocalVoiceModelStatus();
  },

  async downloadLocalVoiceModel(url: string): Promise<LocalModelStatus> {
    if (!NativeAira?.downloadLocalVoiceModel) {
      throw new Error('Native voice downloader unavailable');
    }
    return NativeAira.downloadLocalVoiceModel(url);
  },

  async deleteLocalVoiceModel(): Promise<LocalModelStatus> {
    if (!NativeAira?.deleteLocalVoiceModel) {
      throw new Error('Native voice deleter unavailable');
    }
    return NativeAira.deleteLocalVoiceModel();
  },

  async configureVoiceEngine(
    picovoiceKey: string,
    sensitivity: number,
    noiseEnvironment: string,
  ): Promise<boolean> {
    if (!NativeAira?.configureVoiceEngine) return false;
    return NativeAira.configureVoiceEngine(picovoiceKey, sensitivity, noiseEnvironment);
  },

  async getGemmaModelStatus(): Promise<LocalModelStatus> {
    if (!NativeAira?.getGemmaModelStatus) {
      return {ready: false, sizeMb: 0, path: ''};
    }
    return NativeAira.getGemmaModelStatus();
  },

  async downloadGemmaModel(url: string): Promise<LocalModelStatus> {
    if (!NativeAira?.downloadGemmaModel) {
      throw new Error('Native Gemma downloader unavailable');
    }
    return NativeAira.downloadGemmaModel(url);
  },

  async deleteGemmaModel(): Promise<LocalModelStatus> {
    if (!NativeAira?.deleteGemmaModel) {
      throw new Error('Native Gemma deleter unavailable');
    }
    return NativeAira.deleteGemmaModel();
  },

  async getQwenModelStatus(): Promise<LocalModelStatus> {
    if (!NativeAira?.getQwenModelStatus) {
      return {ready: false, sizeMb: 0, path: ''};
    }
    return NativeAira.getQwenModelStatus();
  },

  async downloadQwenModel(url: string): Promise<LocalModelStatus> {
    if (!NativeAira?.downloadQwenModel) {
      throw new Error('Native Qwen LiteRT-LM downloader unavailable');
    }
    return NativeAira.downloadQwenModel(url);
  },

  async deleteQwenModel(): Promise<LocalModelStatus> {
    if (!NativeAira?.deleteQwenModel) {
      throw new Error('Native Qwen LiteRT-LM deleter unavailable');
    }
    return NativeAira.deleteQwenModel();
  },

  async getKaggleConfig(): Promise<KaggleConfigStatus> {
    if (!NativeAira?.getKaggleConfig) {
      return {ready: false, baseUrl: '', model: 'qwen2.5:14b'};
    }
    return NativeAira.getKaggleConfig();
  },

  async saveKaggleConfig(
    baseUrl: string,
    model: string,
    activate = true,
  ): Promise<KaggleConfigStatus> {
    if (!NativeAira?.saveKaggleConfig) {
      throw new Error('Native Kaggle config module unavailable');
    }
    return NativeAira.saveKaggleConfig(baseUrl, model, activate);
  },

  async testKaggleConnection(
    baseUrl: string,
    model: string,
  ): Promise<KaggleTestResult> {
    if (!NativeAira?.testKaggleConnection) {
      throw new Error('Native Kaggle test module unavailable');
    }
    return NativeAira.testKaggleConnection(baseUrl, model);
  },

  async getBenchmarkMetrics(): Promise<BenchmarkMetrics> {
    if (!NativeAira?.getBenchmarkMetrics) {
      return {
        sampleCount: 0,
        avgAsrMs: 0,
        avgLlmMs: 0,
        avgTtsFirstAudioMs: 0,
        avgActionMs: 0,
        avgTotalMs: 0,
        lastProvider: 'gemma_3_1b',
        lastEscalated: false,
        noiseEnvironment: 'balanced',
        hasPicovoiceKey: false,
        gemmaReady: false,
        qwenReady: false,
        activeLocalModel: 'gemma_3_1b',
        voskReady: false,
      };
    }
    return NativeAira.getBenchmarkMetrics();
  },

  subscribeStatus(listener: (status: AssistantStatus) => void): () => void {
    if (!emitter) return () => {};
    const sub = emitter.addListener('AiraStatusChanged', listener);
    return () => sub.remove();
  },

  subscribeChatEvents(listener: (event: ChatEvent) => void): () => void {
    if (!emitter) return () => {};
    const sub = emitter.addListener('AiraChatEvent', listener);
    return () => sub.remove();
  },

  subscribeModelDownloadProgress(listener: (progress: DownloadProgress) => void): () => void {
    if (!emitter) return () => {};
    const sub = emitter.addListener('AiraModelDownloadProgress', listener);
    return () => sub.remove();
  },

  subscribeQwenDownloadProgress(listener: (progress: DownloadProgress) => void): () => void {
    if (!emitter) return () => {};
    const sub = emitter.addListener('AiraQwenDownloadProgress', listener);
    return () => sub.remove();
  },

  subscribeVoiceDownloadProgress(listener: (progress: DownloadProgress) => void): () => void {
    if (!emitter) return () => {};
    const sub = emitter.addListener('AiraVoiceDownloadProgress', listener);
    return () => sub.remove();
  },
};
