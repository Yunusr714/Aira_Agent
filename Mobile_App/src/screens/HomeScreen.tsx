import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  ActivityIndicator,
  Alert,
  Animated,
  AppState,
  Dimensions,
  Easing,
  FlatList,
  Image,
  KeyboardAvoidingView,
  Modal,
  Platform,
  SafeAreaView,
  ScrollView,
  StyleSheet,
  Switch,
  Text,
  TextInput,
  TouchableOpacity,
  View,
} from 'react-native';
import Feather from 'react-native-vector-icons/Feather';
import Ionicons from 'react-native-vector-icons/Ionicons';
import { useAuth } from '../context/AuthContext';
import { AiraBridge } from '../native/AiraBridge';
import { airaApi } from '../services/api';
import { COLORS } from '../theme/colors';
import {
  AssistantStatus,
  BenchmarkMetrics,
  ChatConfirmDraft,
  ChatMessage,
  DownloadProgress,
  InstalledAppItem,
  LocalModelId,
  LocalModelStatus,
  NoiseEnvironment,
} from '../types/aira';

const SCREEN_WIDTH = Dimensions.get('window').width;

const FALLBACK_GEMMA_URL =
  'https://huggingface.co/aquhm/gemma3-1b-it-int4-litert/resolve/main/gemma3-1b-it-int4.task';
const FALLBACK_QWEN_URL =
  'https://huggingface.co/litert-community/Qwen3.5-2B/resolve/main/Qwen3.5-2B_int8.litertlm';
const FALLBACK_VOSK_URL =
  'https://huggingface.co/tech-guy-1991-A/vosk-model-small-en-us-0.15/resolve/main/vosk-model-small-en-us-0.15.zip';

const SUGGESTION_PROMPTS = [
  {
    icon: 'mail-outline',
    label: 'Draft an email in Gmail to alex@gmail.com saying Hello',
  },
  {
    icon: 'camera-outline',
    label: 'Open Camera and capture a photo',
  },
  {
    icon: 'chatbubbles-outline',
    label: 'Open WhatsApp and open the top chat',
  },
  {
    icon: 'time-outline',
    label: 'What time is it right now?',
  },
];

const NOISE_PROFILES: { id: NoiseEnvironment; label: string; desc: string }[] = [
  { id: 'balanced', label: 'Balanced', desc: 'Room / quiet office' },
  { id: 'classroom', label: 'Classroom', desc: 'Echo & background voices' },
  { id: 'canteen', label: 'Canteen', desc: 'High chatter suppression' },
  { id: 'outdoor', label: 'Outdoor', desc: 'Wind & traffic filtering' },
];

export const HomeScreen: React.FC = () => {
  const { user, token, signOut } = useAuth();

  // Screen view transition: 'chat' <-> 'permissions'
  const [activeView, setActiveView] = useState<'chat' | 'permissions'>('chat');
  const slideAnim = useRef(new Animated.Value(0)).current;

  // Assistant status & voice
  const [status, setStatus] = useState<AssistantStatus>({
    running: false,
    state: 'idle',
    message: 'AIRA Local Agent Ready',
    lastCommand: '',
  });
  const [accessibilityOn, setAccessibilityOn] = useState(false);
  const [overlayOn, setOverlayOn] = useState(false);
  const [batteryOk, setBatteryOk] = useState(false);
  const [micGranted, setMicGranted] = useState(true);

  // Conversational Chat State
  const [chatInput, setChatInput] = useState('');
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const chatScrollRef = useRef<ScrollView>(null);
  const lastLocalUserTextRef = useRef<{ text: string; ts: number } | null>(null);

  // Installed / System Apps Permissions
  const [apps, setApps] = useState<InstalledAppItem[]>([]);
  const [loadingApps, setLoadingApps] = useState(true);
  const [appSearch, setAppSearch] = useState('');
  const [appFilter, setAppFilter] = useState<'all' | 'allowed' | 'system'>('all');

  // Local AI & Voice Setup Modal
  const [setupOpen, setSetupOpen] = useState(false);
  const [activeModel, setActiveModel] = useState<LocalModelId>('gemma_3_1b');

  const [gemmaStatus, setGemmaStatus] = useState<LocalModelStatus>({
    ready: false,
    sizeMb: 0,
    path: '',
    defaultUrl: FALLBACK_GEMMA_URL,
  });
  const [gemmaUrl, setGemmaUrl] = useState(FALLBACK_GEMMA_URL);
  const [gemmaDlProgress, setGemmaDlProgress] = useState<DownloadProgress | null>(null);
  const [downloadingGemma, setDownloadingGemma] = useState(false);

  const [qwenStatus, setQwenStatus] = useState<LocalModelStatus>({
    ready: false,
    sizeMb: 0,
    path: '',
    defaultUrl: FALLBACK_QWEN_URL,
  });
  const [qwenUrl, setQwenUrl] = useState(FALLBACK_QWEN_URL);
  const [qwenDlProgress, setQwenDlProgress] = useState<DownloadProgress | null>(null);
  const [downloadingQwen, setDownloadingQwen] = useState(false);

  const [kaggleReady, setKaggleReady] = useState(false);
  const [kaggleUrl, setKaggleUrl] = useState('');
  const [kaggleModel, setKaggleModel] = useState('qwen2.5:14b');
  const [testingKaggle, setTestingKaggle] = useState(false);
  const [savingKaggle, setSavingKaggle] = useState(false);
  const [kaggleMessage, setKaggleMessage] = useState('');

  const [voskStatus, setVoskStatus] = useState<LocalModelStatus>({
    ready: false,
    sizeMb: 0,
    path: '',
    defaultUrl: FALLBACK_VOSK_URL,
  });
  const [voskUrl, setVoskUrl] = useState(FALLBACK_VOSK_URL);
  const [voskDlProgress, setVoskDlProgress] = useState<DownloadProgress | null>(null);
  const [downloadingVosk, setDownloadingVosk] = useState(false);
  const [deletingModel, setDeletingModel] = useState<string | null>(null);

  const [picovoiceKey, setPicovoiceKey] = useState('');
  const [noiseEnv, setNoiseEnv] = useState<NoiseEnvironment>('balanced');
  const [savingVoiceCfg, setSavingVoiceCfg] = useState(false);
  const [benchmarks, setBenchmarks] = useState<BenchmarkMetrics | null>(null);

  const switchView = useCallback(
    (target: 'chat' | 'permissions') => {
      setActiveView(target);
      Animated.timing(slideAnim, {
        toValue: target === 'permissions' ? 1 : 0,
        duration: 280,
        easing: Easing.out(Easing.cubic),
        useNativeDriver: true,
      }).start();
    },
    [slideAnim],
  );

  const refreshSystemPermissions = useCallback(async () => {
    const [a11y, ov, bat, st] = await Promise.all([
      AiraBridge.isAccessibilityEnabled(),
      AiraBridge.hasOverlayPermission(),
      AiraBridge.isIgnoringBatteryOptimizations(),
      AiraBridge.getAssistantStatus(),
    ]);
    setAccessibilityOn(a11y);
    setOverlayOn(ov);
    setBatteryOk(bat);
    setStatus(st);
  }, []);

  const refreshLocalModelsAndMetrics = useCallback(async () => {
    const [gSt, qSt, vSt, kCfg, activeId, bm] = await Promise.all([
      AiraBridge.getGemmaModelStatus(),
      AiraBridge.getQwenModelStatus(),
      AiraBridge.getLocalVoiceModelStatus(),
      AiraBridge.getKaggleConfig(),
      AiraBridge.getActiveLocalModel(),
      AiraBridge.getBenchmarkMetrics(),
    ]);
    setGemmaStatus(gSt);
    if (gSt.defaultUrl && gemmaUrl === FALLBACK_GEMMA_URL) {
      setGemmaUrl(gSt.defaultUrl);
    }
    setQwenStatus(qSt);
    if (qSt.defaultUrl && qwenUrl === FALLBACK_QWEN_URL) {
      setQwenUrl(qSt.defaultUrl);
    }
    setVoskStatus(vSt);
    if (vSt.defaultUrl && voskUrl === FALLBACK_VOSK_URL) {
      setVoskUrl(vSt.defaultUrl);
    }
    setKaggleReady(kCfg.ready);
    if (kCfg.baseUrl) {
      setKaggleUrl(kCfg.baseUrl);
    }
    if (kCfg.model) {
      setKaggleModel(kCfg.model);
    }
    setActiveModel(
      activeId === 'kaggle_gpu'
        ? 'kaggle_gpu'
        : activeId === 'qwen_3_5_2b'
        ? 'qwen_3_5_2b'
        : 'gemma_3_1b',
    );
    setBenchmarks(bm);
    if (bm.noiseEnvironment) {
      setNoiseEnv(bm.noiseEnvironment as NoiseEnvironment);
    }
  }, [gemmaUrl, qwenUrl, voskUrl]);

  const loadInstalledApps = useCallback(async () => {
    setLoadingApps(true);
    try {
      const nativeApps = await AiraBridge.getInstalledApps();
      nativeApps.sort((a, b) => {
        if (a.allowed !== b.allowed) return a.allowed ? -1 : 1;
        return a.app_name.localeCompare(b.app_name);
      });
      setApps(nativeApps);
    } finally {
      setLoadingApps(false);
    }
  }, []);

  useEffect(() => {
    refreshSystemPermissions();
    refreshLocalModelsAndMetrics();
    loadInstalledApps();

    const unsubStatus = AiraBridge.subscribeStatus(next => {
      setStatus(next);
    });

    const unsubChat = AiraBridge.subscribeChatEvents(evt => {
      // Deduplicate user echo if we optimistically added the exact text < 2s ago
      if (evt.type === 'user' && lastLocalUserTextRef.current) {
        const { text, ts } = lastLocalUserTextRef.current;
        if (text === evt.text.trim() && Date.now() - ts < 2500) {
          lastLocalUserTextRef.current = null;
          return;
        }
      }

      let draft: ChatConfirmDraft | undefined;
      if (evt.type === 'confirm_card' && evt.metaJson) {
        try {
          draft = JSON.parse(evt.metaJson) as ChatConfirmDraft;
        } catch {
          draft = {};
        }
      }

      setMessages(prev => [
        ...prev,
        {
          id: `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
          role: evt.type,
          text: evt.text,
          timestamp: evt.timestamp || Date.now(),
          draft,
        },
      ]);
      setTimeout(() => chatScrollRef.current?.scrollToEnd({ animated: true }), 80);
    });

    const unsubGemma = AiraBridge.subscribeModelDownloadProgress(p => {
      setGemmaDlProgress(p);
    });
    const unsubQwen = AiraBridge.subscribeQwenDownloadProgress(p => {
      setQwenDlProgress(p);
    });
    const unsubVosk = AiraBridge.subscribeVoiceDownloadProgress(p => {
      setVoskDlProgress(p);
    });

    const appStateSub = AppState.addEventListener('change', state => {
      if (state === 'active') {
        refreshSystemPermissions();
      }
    });

    return () => {
      unsubStatus();
      unsubChat();
      unsubGemma();
      unsubQwen();
      unsubVosk();
      appStateSub.remove();
    };
  }, [loadInstalledApps, refreshLocalModelsAndMetrics, refreshSystemPermissions]);

  const handleToggleAssistant = async (nextVal: boolean) => {
    if (!nextVal) {
      await AiraBridge.stopAssistant();
      await refreshSystemPermissions();
      return;
    }

    const micOk = await AiraBridge.requestRuntimeAudioPermissions();
    setMicGranted(micOk);
    if (!micOk) {
      Alert.alert('Microphone Needed', 'Allow Microphone access so AIRA can hear "Hey AIRA".');
      return;
    }

    if (!voskStatus.ready && !benchmarks?.hasPicovoiceKey) {
      Alert.alert(
        'Offline Voice Pack Needed',
        'Download the 39 MB Offline Voice Pack in Setup for instant hands-free "Hey AIRA" wake-up.',
        [
          { text: 'Open Setup', onPress: () => setSetupOpen(true) },
          {
            text: 'Start Anyway',
            onPress: async () => {
              await AiraBridge.startAssistant();
              await refreshSystemPermissions();
            },
          },
        ],
      );
      return;
    }

    if (!accessibilityOn) {
      Alert.alert(
        'Enable Accessibility',
        'Turn on AIRA Accessibility Service so AIRA can tap buttons, draft emails, and read screens for you.',
        [
          { text: 'Later', style: 'cancel' },
          { text: 'Open Settings', onPress: () => AiraBridge.openAccessibilitySettings() },
        ],
      );
    }

    await AiraBridge.startAssistant();
    await refreshSystemPermissions();
  };

  const handleSendCommand = async (rawCmd?: string) => {
    const cmd = (rawCmd ?? chatInput).trim();
    if (!cmd) return;
    if (!rawCmd) setChatInput('');

    lastLocalUserTextRef.current = { text: cmd, ts: Date.now() };
    setMessages(prev => [
      ...prev,
      {
        id: `u-${Date.now()}`,
        role: 'user',
        text: cmd,
        timestamp: Date.now(),
      },
    ]);
    setTimeout(() => chatScrollRef.current?.scrollToEnd({ animated: true }), 50);

    try {
      await AiraBridge.runTextCommand(cmd);
    } catch (err: any) {
      setMessages(prev => [
        ...prev,
        {
          id: `err-${Date.now()}`,
          role: 'error',
          text: err?.message || 'Failed to dispatch command to local agent.',
          timestamp: Date.now(),
        },
      ]);
    }
  };

  const handleConfirmCardAction = async (msgId: string, approved: boolean) => {
    setMessages(prev =>
      prev.map(m =>
        m.id === msgId
          ? {
            ...m,
            draft: {
              ...(m.draft || {}),
              resolved: approved ? 'confirmed' : 'cancelled',
            },
          }
          : m,
      ),
    );
    await AiraBridge.respondToConfirmation(approved);
  };

  const persistAllowedPackages = async (updatedApps: InstalledAppItem[]) => {
    const allowedPkgs = updatedApps.filter(a => a.allowed).map(a => a.package_name);
    await AiraBridge.setPermittedApps(allowedPkgs);
    if (token && token !== 'local-offline') {
      try {
        await airaApi.updateAppPermissions(updatedApps);
      } catch {
        // Offline local persistence already succeeded
      }
    }
  };

  const handleToggleAppPermission = async (pkgName: string) => {
    const updated = apps.map(a =>
      a.package_name === pkgName ? { ...a, allowed: !a.allowed } : a,
    );
    setApps(updated);
    await persistAllowedPackages(updated);
  };

  const handleBatchAppPermission = async (allowAll: boolean) => {
    const updated = apps.map(a => ({ ...a, allowed: allowAll }));
    setApps(updated);
    await persistAllowedPackages(updated);
  };

  const handleSelectLocalModel = async (modelId: LocalModelId) => {
    if (modelId === 'kaggle_gpu' && !kaggleReady) {
      Alert.alert(
        'Kaggle URL Needed',
        'Enter your Kaggle ngrok / Cloudflare Tunnel URL below and tap Save & Activate.',
      );
      return;
    }
    const selected = await AiraBridge.setActiveLocalModel(modelId);
    setActiveModel(
      selected === 'kaggle_gpu'
        ? 'kaggle_gpu'
        : selected === 'qwen_3_5_2b'
        ? 'qwen_3_5_2b'
        : 'gemma_3_1b',
    );
    await refreshLocalModelsAndMetrics();
  };

  const handleTestKaggle = async () => {
    const url = kaggleUrl.trim();
    if (!url) {
      Alert.alert('Enter URL', 'Paste your Kaggle ngrok or Cloudflare Tunnel URL first.');
      return;
    }
    setTestingKaggle(true);
    setKaggleMessage('Testing connection...');
    try {
      const res = await AiraBridge.testKaggleConnection(url, kaggleModel.trim() || 'qwen2.5:14b');
      setKaggleMessage(res.message);
      if (res.ok && res.availableModels.length > 0 && !res.availableModels.includes(kaggleModel.trim())) {
        setKaggleModel(res.availableModels[0]);
      }
      Alert.alert(res.ok ? 'Kaggle Connected' : 'Connection Failed', res.message);
    } catch (e: any) {
      const msg = e?.message || 'Could not reach Kaggle endpoint.';
      setKaggleMessage(msg);
      Alert.alert('Connection Failed', msg);
    } finally {
      setTestingKaggle(false);
    }
  };

  const handleSaveKaggle = async () => {
    const url = kaggleUrl.trim();
    if (!url.startsWith('http://') && !url.startsWith('https://')) {
      Alert.alert('Invalid URL', 'Kaggle URL must start with https:// or http://');
      return;
    }
    setSavingKaggle(true);
    try {
      const modelName = kaggleModel.trim() || 'qwen2.5:14b';
      const saved = await AiraBridge.saveKaggleConfig(url, modelName, true);
      setKaggleReady(saved.ready);
      setActiveModel('kaggle_gpu');
      setKaggleMessage(`Active on Kaggle GPU (${saved.model})`);
      Alert.alert('Kaggle GPU Activated', `AIRA is now using ${saved.model} on Kaggle GPU with 0 MB phone LLM RAM.`);
      await refreshLocalModelsAndMetrics();
    } catch (e: any) {
      Alert.alert('Save Failed', e?.message || 'Could not save Kaggle config.');
    } finally {
      setSavingKaggle(false);
    }
  };

  const handleDownloadGemma = async () => {
    if (downloadingGemma) return;
    setDownloadingGemma(true);
    setGemmaDlProgress({ percent: 0, downloadedMb: 0, totalMb: 529 });
    try {
      const res = await AiraBridge.downloadGemmaModel(gemmaUrl);
      setGemmaStatus(res);
      await AiraBridge.setActiveLocalModel('gemma_3_1b');
      Alert.alert('Gemma 3 1B Ready', 'On-device MediaPipe model downloaded and activated.');
      await refreshLocalModelsAndMetrics();
    } catch (e: any) {
      Alert.alert('Gemma Download Failed', e?.message || 'Check network and retry.');
    } finally {
      setDownloadingGemma(false);
    }
  };

  const handleDownloadQwen = async () => {
    if (downloadingQwen) return;
    setDownloadingQwen(true);
    setQwenDlProgress({ percent: 0, downloadedMb: 0, totalMb: 1020 });
    try {
      const res = await AiraBridge.downloadQwenModel(qwenUrl);
      setQwenStatus(res);
      setActiveModel('qwen_3_5_2b');
      Alert.alert('Qwen 3.5 2B Ready', 'LiteRT-LM Qwen 3.5 2B downloaded and set as active AI.');
      await refreshLocalModelsAndMetrics();
    } catch (e: any) {
      Alert.alert('Qwen Download Failed', e?.message || 'Check network or storage and retry.');
    } finally {
      setDownloadingQwen(false);
    }
  };

  const handleDownloadVosk = async () => {
    if (downloadingVosk) return;
    setDownloadingVosk(true);
    setVoskDlProgress({ percent: 0, downloadedMb: 0, totalMb: 39 });
    try {
      const res = await AiraBridge.downloadLocalVoiceModel(voskUrl);
      setVoskStatus(res);
      Alert.alert('Offline Voice Ready', 'Hey AIRA wake-word & streaming speech engine installed.');
      await refreshLocalModelsAndMetrics();
    } catch (e: any) {
      Alert.alert('Voice Pack Failed', e?.message || 'Check network and retry.');
    } finally {
      setDownloadingVosk(false);
    }
  };

  const handleDeleteModel = (kind: 'gemma' | 'qwen' | 'vosk', label: string) => {
    Alert.alert(
      `Delete ${label}?`,
      'This removes the downloaded model files from your phone to free storage. You can re-download anytime.',
      [
        { text: 'Cancel', style: 'cancel' },
        {
          text: 'Delete',
          style: 'destructive',
          onPress: async () => {
            setDeletingModel(kind);
            try {
              if (kind === 'gemma') {
                const res = await AiraBridge.deleteGemmaModel();
                setGemmaStatus(res);
              } else if (kind === 'qwen') {
                const res = await AiraBridge.deleteQwenModel();
                setQwenStatus(res);
              } else {
                const res = await AiraBridge.deleteLocalVoiceModel();
                setVoskStatus(res);
              }
              await refreshLocalModelsAndMetrics();
            } catch (e: any) {
              Alert.alert('Delete Failed', e?.message || `Could not delete ${label}.`);
            } finally {
              setDeletingModel(null);
            }
          },
        },
      ],
    );
  };

  const handleSaveVoiceConfig = async (nextEnv?: NoiseEnvironment) => {
    const envToSave = nextEnv || noiseEnv;
    if (nextEnv) setNoiseEnv(nextEnv);
    setSavingVoiceCfg(true);
    try {
      await AiraBridge.configureVoiceEngine(picovoiceKey.trim(), 0.62, envToSave);
      await refreshLocalModelsAndMetrics();
    } finally {
      setSavingVoiceCfg(false);
    }
  };

  const filteredApps = useMemo(() => {
    const q = appSearch.trim().toLowerCase();
    return apps.filter(app => {
      if (appFilter === 'allowed' && !app.allowed) return false;
      if (appFilter === 'system' && !app.is_system) return false;
      if (!q) return true;
      return (
        app.app_name.toLowerCase().includes(q) ||
        app.package_name.toLowerCase().includes(q)
      );
    });
  }, [apps, appFilter, appSearch]);

  const missingCorePermission = !accessibilityOn || !overlayOn || !batteryOk || !micGranted;
  const isBusy =
    status.state === 'processing' ||
    status.state === 'executing' ||
    status.state === 'awake';

  const statusLabel = useMemo(() => {
    switch (status.state) {
      case 'listening':
        return 'Standby • Hey AIRA';
      case 'awake':
        return 'Listening...';
      case 'processing':
        return 'Thinking...';
      case 'executing':
        return 'Acting on screen...';
      case 'speaking':
        return 'Speaking...';
      case 'awaiting_confirmation':
        return 'Needs Confirm';
      case 'error':
        return 'Attention';
      default:
        return 'Local Ready';
    }
  }, [status.state]);

  const chatTranslateX = slideAnim.interpolate({
    inputRange: [0, 1],
    outputRange: [0, -SCREEN_WIDTH * 0.25],
  });
  const chatOpacity = slideAnim.interpolate({
    inputRange: [0, 1],
    outputRange: [1, 0],
  });
  const permTranslateX = slideAnim.interpolate({
    inputRange: [0, 1],
    outputRange: [SCREEN_WIDTH, 0],
  });

  return (
    <SafeAreaView style={styles.root}>
      {/* ==================== VIEW 1: DARK BIXBY-STYLE CHAT ==================== */}
      <Animated.View
        pointerEvents={activeView === 'chat' ? 'auto' : 'none'}
        style={[
          styles.viewLayer,
          { transform: [{ translateX: chatTranslateX }], opacity: chatOpacity },
        ]}>
        {/* Top Bar */}
        <View style={styles.header}>
          <TouchableOpacity
            style={styles.iconBtn}
            onPress={() => {
              refreshSystemPermissions();
              switchView('permissions');
            }}>
            <Feather name="menu" size={22} color={COLORS.textPrimary} />
            {missingCorePermission && <View style={styles.badgeDot} />}
          </TouchableOpacity>

          <View style={styles.headerCenter}>
            <Text style={styles.brandTitle}>AIRA</Text>
            <View
              style={[
                styles.statusChip,
                status.running && styles.statusChipLive,
                status.state === 'error' && styles.statusChipErr,
              ]}>
              <View
                style={[
                  styles.statusDot,
                  {
                    backgroundColor:
                      status.state === 'error'
                        ? COLORS.danger
                        : status.running
                          ? COLORS.accent
                          : COLORS.textMuted,
                  },
                ]}
              />
              <Text style={styles.statusChipText}>{statusLabel}</Text>
            </View>
          </View>

          <View style={styles.headerRight}>
            <Switch
              value={status.running}
              onValueChange={handleToggleAssistant}
              trackColor={{ false: '#282E42', true: '#3B5BFF' }}
              thumbColor={status.running ? '#FFFFFF' : '#94A3B8'}
            />
            <TouchableOpacity
              style={styles.iconBtn}
              onPress={() => setMessages([])}>
              <Feather name="edit" size={19} color={COLORS.textSecondary} />
            </TouchableOpacity>
            <TouchableOpacity
              style={styles.iconBtn}
              onPress={() => {
                refreshLocalModelsAndMetrics();
                setSetupOpen(true);
              }}>
              <Feather name="sliders" size={19} color={COLORS.textSecondary} />
              {((!gemmaStatus.ready && !qwenStatus.ready) || !voskStatus.ready) && (
                <View style={[styles.badgeDot, { backgroundColor: COLORS.warning }]} />
              )}
            </TouchableOpacity>
          </View>
        </View>

        {/* Local Model Readiness Banner (only if no local LLM or Vosk missing) */}
        {((!gemmaStatus.ready && !qwenStatus.ready) || !voskStatus.ready) && (
          <TouchableOpacity
            style={styles.setupBanner}
            onPress={() => {
              refreshLocalModelsAndMetrics();
              setSetupOpen(true);
            }}>
            <View style={styles.setupBannerLeft}>
              <Ionicons name="hardware-chip-outline" size={18} color={COLORS.accent} />
              <Text style={styles.setupBannerText}>
                {!gemmaStatus.ready && !qwenStatus.ready && !voskStatus.ready
                  ? 'Download a local LLM (Gemma 3 1B or Qwen 3.5 2B) + Offline Voice Pack'
                  : !gemmaStatus.ready && !qwenStatus.ready
                    ? 'Download Gemma 3 1B or Qwen 3.5 2B (LiteRT-LM) for local AI reasoning'
                    : 'Download Offline Voice Pack (39 MB) for wake-up speech'}
              </Text>
            </View>
            <Ionicons name="chevron-forward" size={18} color={COLORS.accent} />
          </TouchableOpacity>
        )}

        {/* Chat Feed / Welcome Card */}
        <KeyboardAvoidingView
          style={styles.chatBody}
          behavior={Platform.OS === 'ios' ? 'padding' : undefined}>
          <ScrollView
            ref={chatScrollRef}
            style={styles.chatScroll}
            contentContainerStyle={styles.chatScrollContent}
            keyboardShouldPersistTaps="handled">
            {messages.length === 0 ? (
              <View style={styles.welcomeWrap}>
                <View style={styles.youCanSayCard}>
                  <View style={styles.youCanSayHeader}>
                    <Ionicons name="sparkles" size={18} color={COLORS.accent} />
                    <Text style={styles.youCanSayTitle}>You can say</Text>
                  </View>
                  {SUGGESTION_PROMPTS.map(item => (
                    <TouchableOpacity
                      key={item.label}
                      style={styles.suggestionPill}
                      onPress={() => handleSendCommand(item.label)}>
                      <Ionicons
                        name={item.icon}
                        size={16}
                        color={COLORS.primary}
                        style={{ marginRight: 10 }}
                      />
                      <Text style={styles.suggestionText}>{item.label}</Text>
                    </TouchableOpacity>
                  ))}
                </View>

                <View style={styles.localCapabilityRow}>
                  <View style={styles.capBadge}>
                    <Ionicons name="shield-checkmark-outline" size={14} color={COLORS.success} />
                    <Text style={styles.capText}>100% On-Device</Text>
                  </View>
                  <View style={styles.capBadge}>
                    <Ionicons name="apps-outline" size={14} color={COLORS.primary} />
                    <Text style={styles.capText}>
                      {apps.filter(a => a.allowed).length} Apps Permitted
                    </Text>
                  </View>
                </View>
              </View>
            ) : (
              messages.map(msg => {
                if (msg.role === 'user') {
                  return (
                    <View key={msg.id} style={styles.userBubbleWrap}>
                      <View style={styles.userBubble}>
                        <Text style={styles.userBubbleText}>{msg.text}</Text>
                      </View>
                    </View>
                  );
                }

                if (msg.role === 'step') {
                  return (
                    <View key={msg.id} style={styles.stepRow}>
                      <Ionicons
                        name="radio-button-on"
                        size={12}
                        color={COLORS.accent}
                        style={{ marginRight: 8 }}
                      />
                      <Text style={styles.stepText}>{msg.text}</Text>
                    </View>
                  );
                }

                if (msg.role === 'confirm_card') {
                  const resolved = msg.draft?.resolved;
                  return (
                    <View key={msg.id} style={styles.confirmCard}>
                      <View style={styles.confirmHeader}>
                        <Ionicons name="alert-circle" size={18} color={COLORS.warning} />
                        <Text style={styles.confirmHeaderTitle}>
                          {msg.draft?.app ? `Action in ${msg.draft.app}` : 'Confirm Action'}
                        </Text>
                      </View>
                      <Text style={styles.confirmPrompt}>{msg.text}</Text>
                      {!!msg.draft?.previewText && (
                        <View style={styles.draftPreviewBox}>
                          <Text style={styles.draftPreviewText}>{msg.draft.previewText}</Text>
                        </View>
                      )}
                      {resolved ? (
                        <View style={styles.resolvedPill}>
                          <Ionicons
                            name={resolved === 'confirmed' ? 'checkmark-circle' : 'close-circle'}
                            size={16}
                            color={resolved === 'confirmed' ? COLORS.success : COLORS.danger}
                          />
                          <Text
                            style={[
                              styles.resolvedText,
                              { color: resolved === 'confirmed' ? COLORS.success : COLORS.danger },
                            ]}>
                            {resolved === 'confirmed' ? 'Approved' : 'Cancelled'}
                          </Text>
                        </View>
                      ) : (
                        <View style={styles.confirmActions}>
                          <TouchableOpacity
                            style={styles.cancelActionBtn}
                            onPress={() => handleConfirmCardAction(msg.id, false)}>
                            <Text style={styles.cancelActionText}>Cancel</Text>
                          </TouchableOpacity>
                          <TouchableOpacity
                            style={styles.confirmActionBtn}
                            onPress={() => handleConfirmCardAction(msg.id, true)}>
                            <Text style={styles.confirmActionText}>Confirm</Text>
                          </TouchableOpacity>
                        </View>
                      )}
                    </View>
                  );
                }

                const isError = msg.role === 'error';
                return (
                  <View key={msg.id} style={styles.assistantRow}>
                    <View
                      style={[
                        styles.assistantAvatar,
                        isError && { backgroundColor: COLORS.dangerSoft },
                      ]}>
                      <Ionicons
                        name={isError ? 'warning-outline' : 'sparkles'}
                        size={14}
                        color={isError ? COLORS.danger : COLORS.accent}
                      />
                    </View>
                    <View style={styles.assistantContent}>
                      <Text
                        style={[
                          styles.assistantText,
                          isError && { color: '#FCA5A5' },
                        ]}>
                        {msg.text}
                      </Text>
                    </View>
                  </View>
                );
              })
            )}

            {isBusy && (
              <View style={styles.liveActivityRow}>
                <ActivityIndicator size="small" color={COLORS.accent} />
                <Text style={styles.liveActivityText}>{status.message}</Text>
              </View>
            )}
          </ScrollView>

          {/* Bottom Bixby-Style Glowing Input Bar */}
          <View style={styles.bottomBarWrap}>
            <View style={styles.bottomCapsule}>
              <View style={styles.orbMini}>
                <Ionicons name="sparkles" size={16} color="#FFFFFF" />
              </View>
              <TextInput
                style={styles.askInput}
                placeholder="Ask AIRA..."
                placeholderTextColor={COLORS.textMuted}
                value={chatInput}
                onChangeText={setChatInput}
                onSubmitEditing={() => handleSendCommand()}
                returnKeyType="send"
              />
              {chatInput.trim().length > 0 ? (
                <TouchableOpacity
                  style={styles.sendIconBtn}
                  onPress={() => handleSendCommand()}>
                  <Ionicons name="arrow-up-circle" size={30} color={COLORS.primary} />
                </TouchableOpacity>
              ) : (
                <TouchableOpacity
                  style={[
                    styles.micBtn,
                    status.running && styles.micBtnActive,
                  ]}
                  onPress={() => handleToggleAssistant(!status.running)}>
                  <Ionicons
                    name={status.running ? 'mic' : 'mic-outline'}
                    size={20}
                    color={status.running ? '#FFFFFF' : COLORS.primary}
                  />
                </TouchableOpacity>
              )}
            </View>
          </View>
        </KeyboardAvoidingView>
      </Animated.View>

      {/* ==================== VIEW 2: PERMISSIONS & APPS ==================== */}
      <Animated.View
        pointerEvents={activeView === 'permissions' ? 'auto' : 'none'}
        style={[
          styles.viewLayer,
          styles.permOverlayLayer,
          { transform: [{ translateX: permTranslateX }] },
        ]}>
        <View style={styles.header}>
          <TouchableOpacity
            style={styles.iconBtn}
            onPress={() => switchView('chat')}>
            <Ionicons name="arrow-back" size={22} color={COLORS.textPrimary} />
          </TouchableOpacity>
          <Text style={styles.permScreenTitle}>Permissions & Apps</Text>
          <TouchableOpacity style={styles.iconBtn} onPress={loadInstalledApps}>
            <Feather name="refresh-cw" size={18} color={COLORS.textSecondary} />
          </TouchableOpacity>
        </View>

        <FlatList
          data={filteredApps}
          keyExtractor={item => item.package_name}
          contentContainerStyle={styles.permListContent}
          ListHeaderComponent={
            <View>
              <Text style={styles.sectionHeading}>Required System Permissions</Text>
              <View style={styles.sysPermCard}>
                <SystemPermRow
                  icon="mic-outline"
                  title="Microphone"
                  subtitle="Spontaneous Hey AIRA wake-word & voice commands"
                  granted={micGranted}
                  onPress={async () => {
                    const ok = await AiraBridge.requestRuntimeAudioPermissions();
                    setMicGranted(ok);
                  }}
                />
                <View style={styles.rowDivider} />
                <SystemPermRow
                  icon="accessibility-outline"
                  title="Accessibility Engine"
                  subtitle="Inspect UI Tree, tap buttons & draft inside System APKs"
                  granted={accessibilityOn}
                  onPress={() => AiraBridge.openAccessibilitySettings()}
                />
                <View style={styles.rowDivider} />
                <SystemPermRow
                  icon="layers-outline"
                  title="Display Over Other Apps"
                  subtitle="Floating bottom listening capsule across apps"
                  granted={overlayOn}
                  onPress={() => AiraBridge.requestOverlayPermission()}
                />
                <View style={styles.rowDivider} />
                <SystemPermRow
                  icon="battery-charging-outline"
                  title="Unrestricted Background Run"
                  subtitle="Stay active when screen is locked or app closed"
                  granted={batteryOk}
                  onPress={() => AiraBridge.requestIgnoreBatteryOptimizations()}
                />
              </View>

              <View style={styles.appsHeaderRow}>
                <View>
                  <Text style={styles.sectionHeading}>Permitted Apps</Text>
                  <Text style={styles.appsSub}>
                    {apps.filter(a => a.allowed).length} of {apps.length} allowed (User & System)
                  </Text>
                </View>
                <View style={styles.batchBtns}>
                  <TouchableOpacity
                    style={styles.batchBtn}
                    onPress={() => handleBatchAppPermission(true)}>
                    <Text style={styles.batchBtnText}>Allow All</Text>
                  </TouchableOpacity>
                  <TouchableOpacity
                    style={styles.batchBtn}
                    onPress={() => handleBatchAppPermission(false)}>
                    <Text style={styles.batchBtnText}>Clear</Text>
                  </TouchableOpacity>
                </View>
              </View>

              <View style={styles.searchBox}>
                <Feather name="search" size={16} color={COLORS.textMuted} />
                <TextInput
                  style={styles.searchInput}
                  placeholder="Search Gmail, Camera, WhatsApp..."
                  placeholderTextColor={COLORS.textMuted}
                  value={appSearch}
                  onChangeText={setAppSearch}
                />
              </View>

              <View style={styles.filterPills}>
                {(['all', 'allowed', 'system'] as const).map(f => (
                  <TouchableOpacity
                    key={f}
                    style={[
                      styles.filterChip,
                      appFilter === f && styles.filterChipActive,
                    ]}
                    onPress={() => setAppFilter(f)}>
                    <Text
                      style={[
                        styles.filterChipText,
                        appFilter === f && styles.filterChipTextActive,
                      ]}>
                      {f === 'all' ? 'All Apps' : f === 'allowed' ? 'Allowed' : 'System APKs'}
                    </Text>
                  </TouchableOpacity>
                ))}
              </View>

              {loadingApps && (
                <ActivityIndicator
                  color={COLORS.primary}
                  style={{ marginVertical: 20 }}
                />
              )}
            </View>
          }
          renderItem={({ item }) => (
            <View style={styles.appCard}>
              <View style={styles.appLeft}>
                {item.icon_uri ? (
                  <Image source={{ uri: item.icon_uri }} style={styles.appIconImg} />
                ) : (
                  <View style={styles.appIconPlaceholder}>
                    <Ionicons name="apps-outline" size={22} color={COLORS.primary} />
                  </View>
                )}
                <View style={styles.appInfo}>
                  <View style={styles.appTitleRow}>
                    <Text style={styles.appName} numberOfLines={1}>
                      {item.app_name}
                    </Text>
                    <View
                      style={[
                        styles.typeTag,
                        item.is_system ? styles.typeTagSys : styles.typeTagUser,
                      ]}>
                      <Text
                        style={[
                          styles.typeTagText,
                          item.is_system && { color: COLORS.accent },
                        ]}>
                        {item.is_system ? 'SYSTEM' : 'APP'}
                      </Text>
                    </View>
                  </View>
                  <Text style={styles.pkgText} numberOfLines={1}>
                    {item.package_name}
                  </Text>
                </View>
              </View>
              <Switch
                value={item.allowed}
                onValueChange={() => handleToggleAppPermission(item.package_name)}
                trackColor={{ false: '#2A3042', true: '#3B5BFF' }}
                thumbColor={item.allowed ? '#FFFFFF' : '#94A3B8'}
              />
            </View>
          )}
        />
      </Animated.View>

      {/* ==================== MODAL: 100% LOCAL AI & VOICE SETUP ==================== */}
      <Modal
        visible={setupOpen}
        animationType="slide"
        transparent
        onRequestClose={() => setSetupOpen(false)}>
        <View style={styles.modalBackdrop}>
          <View style={styles.modalSheet}>
            <View style={styles.modalHeader}>
              <View>
                <Text style={styles.modalTitle}>Local AI & Voice Engine</Text>
                <Text style={styles.modalSub}>100% On-Device • Zero Cloud APIs</Text>
              </View>
              <TouchableOpacity
                style={styles.closeBtn}
                onPress={() => setSetupOpen(false)}>
                <Ionicons name="close" size={20} color={COLORS.textPrimary} />
              </TouchableOpacity>
            </View>

            <ScrollView contentContainerStyle={styles.modalBody}>
              {/* 0. Active On-Device LLM Switcher */}
              <View style={styles.setupCard}>
                <View style={styles.setupTitleRow}>
                  <Ionicons name="swap-horizontal" size={18} color={COLORS.accent} />
                  <Text style={styles.setupCardTitle}>Active Local AI Engine</Text>
                </View>
                <View style={styles.modelSelectorRow}>
                  <TouchableOpacity
                    style={[
                      styles.modelSelectorCard,
                      activeModel === 'gemma_3_1b' && styles.modelSelectorCardActive,
                    ]}
                    onPress={() => handleSelectLocalModel('gemma_3_1b')}>
                    <View style={styles.modelSelectorTop}>
                      <Text style={styles.modelSelectorName}>Gemma 3 1B</Text>
                      {activeModel === 'gemma_3_1b' && (
                        <Ionicons name="checkmark-circle" size={16} color={COLORS.primary} />
                      )}
                    </View>
                    <Text style={styles.modelSelectorEngine}>MediaPipe • 529 MB</Text>
                    <Text
                      style={[
                        styles.modelSelectorState,
                        { color: gemmaStatus.ready ? COLORS.success : COLORS.warning },
                      ]}>
                      {gemmaStatus.ready ? 'Installed' : 'Not Installed'}
                    </Text>
                  </TouchableOpacity>

                  <TouchableOpacity
                    style={[
                      styles.modelSelectorCard,
                      activeModel === 'qwen_3_5_2b' && styles.modelSelectorCardActive,
                    ]}
                    onPress={() => handleSelectLocalModel('qwen_3_5_2b')}>
                    <View style={styles.modelSelectorTop}>
                      <Text style={styles.modelSelectorName}>Qwen 3.5 2B</Text>
                      {activeModel === 'qwen_3_5_2b' && (
                        <Ionicons name="checkmark-circle" size={16} color={COLORS.primary} />
                      )}
                    </View>
                    <Text style={styles.modelSelectorEngine}>LiteRT-LM • 1.97 GB</Text>
                    <Text
                      style={[
                        styles.modelSelectorState,
                        { color: qwenStatus.ready ? COLORS.success : COLORS.warning },
                      ]}>
                      {qwenStatus.ready ? 'Installed' : 'Not Installed'}
                    </Text>
                  </TouchableOpacity>
                </View>

                <TouchableOpacity
                  style={[
                    styles.modelSelectorCard,
                    {marginTop: 10},
                    activeModel === 'kaggle_gpu' && styles.modelSelectorCardActive,
                  ]}
                  onPress={() => handleSelectLocalModel('kaggle_gpu')}>
                  <View style={styles.modelSelectorTop}>
                    <Text style={styles.modelSelectorName}>3. Kaggle Notebook GPU</Text>
                    {activeModel === 'kaggle_gpu' && (
                      <Ionicons name="checkmark-circle" size={16} color={COLORS.accent} />
                    )}
                  </View>
                  <Text style={styles.modelSelectorEngine}>
                    Ollama / vLLM • {kaggleModel} • 0 MB Phone RAM
                  </Text>
                  <Text
                    style={[
                      styles.modelSelectorState,
                      {color: kaggleReady ? COLORS.success : COLORS.warning},
                    ]}>
                    {kaggleReady ? 'Configured (Free T4x2 GPU)' : 'Enter Tunnel URL Below'}
                  </Text>
                </TouchableOpacity>
              </View>

              {/* 0.5 Kaggle Notebook GPU Setup */}
              <View style={styles.setupCard}>
                <View style={styles.setupCardHead}>
                  <View style={styles.setupTitleRow}>
                    <Ionicons name="cloud-outline" size={18} color={COLORS.accent} />
                    <Text style={styles.setupCardTitle}>Kaggle Notebook GPU</Text>
                  </View>
                  <View style={[styles.readyPill, kaggleReady && styles.readyPillOk]}>
                    <Text
                      style={[
                        styles.readyPillText,
                        kaggleReady && {color: COLORS.success},
                      ]}>
                      {kaggleReady ? 'Configured' : 'Setup Needed'}
                    </Text>
                  </View>
                </View>

                <Text style={styles.inputLabel}>Kaggle ngrok / Cloudflare URL</Text>
                <TextInput
                  style={styles.modalInput}
                  value={kaggleUrl}
                  onChangeText={setKaggleUrl}
                  placeholder="https://xxxx.ngrok-free.app/v1"
                  placeholderTextColor={COLORS.textMuted}
                  autoCapitalize="none"
                />

                <Text style={styles.inputLabel}>Model Name (Recommended: qwen2.5:14b)</Text>
                <TextInput
                  style={styles.modalInput}
                  value={kaggleModel}
                  onChangeText={setKaggleModel}
                  placeholder="qwen2.5:14b"
                  placeholderTextColor={COLORS.textMuted}
                  autoCapitalize="none"
                />

                <View style={[styles.noiseGrid, {marginBottom: 10}]}>
                  {['qwen2.5:14b', 'qwen2.5:7b', 'llama3.1:8b'].map(preset => (
                    <TouchableOpacity
                      key={preset}
                      style={[
                        styles.noiseChip,
                        {width: '31%', paddingVertical: 7},
                        kaggleModel === preset && styles.noiseChipActive,
                      ]}
                      onPress={() => setKaggleModel(preset)}>
                      <Text
                        style={[
                          styles.noiseChipTitle,
                          {fontSize: 11, textAlign: 'center'},
                          kaggleModel === preset && {color: '#FFFFFF'},
                        ]}>
                        {preset}
                      </Text>
                    </TouchableOpacity>
                  ))}
                </View>

                {!!kaggleMessage && (
                  <Text style={[styles.progressLabel, {marginBottom: 8, textAlign: 'left'}]}>
                    {kaggleMessage}
                  </Text>
                )}

                <View style={styles.modelActionRow}>
                  <TouchableOpacity
                    style={[
                      styles.primaryModalBtn,
                      {flex: 1, backgroundColor: '#1E293B', borderWidth: 1, borderColor: COLORS.accent},
                      testingKaggle && {opacity: 0.6},
                    ]}
                    onPress={handleTestKaggle}
                    disabled={testingKaggle || savingKaggle}>
                    <Ionicons name="pulse-outline" size={16} color={COLORS.accent} />
                    <Text style={[styles.primaryModalBtnText, {color: COLORS.accent}]}>
                      {testingKaggle ? 'Testing...' : 'Test'}
                    </Text>
                  </TouchableOpacity>
                  <TouchableOpacity
                    style={[
                      styles.primaryModalBtn,
                      {flex: 1.5, backgroundColor: '#0E7490'},
                      savingKaggle && {opacity: 0.6},
                    ]}
                    onPress={handleSaveKaggle}
                    disabled={savingKaggle || testingKaggle}>
                    <Ionicons name="flash-outline" size={16} color="#FFFFFF" />
                    <Text style={styles.primaryModalBtnText}>
                      {savingKaggle ? 'Saving...' : 'Save & Activate'}
                    </Text>
                  </TouchableOpacity>
                </View>
              </View>

              {/* 1. Gemma 3 1B Local (MediaPipe) */}
              <View style={styles.setupCard}>
                <View style={styles.setupCardHead}>
                  <View style={styles.setupTitleRow}>
                    <Ionicons name="hardware-chip" size={18} color={COLORS.primary} />
                    <Text style={styles.setupCardTitle}>Gemma 3 1B (MediaPipe)</Text>
                  </View>
                  <View
                    style={[
                      styles.readyPill,
                      gemmaStatus.ready && styles.readyPillOk,
                    ]}>
                    <Text
                      style={[
                        styles.readyPillText,
                        gemmaStatus.ready && { color: COLORS.success },
                      ]}>
                      {gemmaStatus.ready ? `Ready (${gemmaStatus.sizeMb} MB)` : 'Not Installed'}
                    </Text>
                  </View>
                </View>

                <Text style={styles.inputLabel}>MediaPipe `.task` Model URL</Text>
                <TextInput
                  style={styles.modalInput}
                  value={gemmaUrl}
                  onChangeText={setGemmaUrl}
                  placeholder="https://...gemma3-1b-it-int4.task"
                  placeholderTextColor={COLORS.textMuted}
                  autoCapitalize="none"
                />

                {downloadingGemma && gemmaDlProgress && (
                  <View style={styles.progressWrap}>
                    <View style={styles.progressBarBg}>
                      <View
                        style={[
                          styles.progressBarFill,
                          { width: `${gemmaDlProgress.percent}%` },
                        ]}
                      />
                    </View>
                    <Text style={styles.progressLabel}>
                      {gemmaDlProgress.percent}% ({Math.round(gemmaDlProgress.downloadedMb)} MB)
                    </Text>
                  </View>
                )}

                <View style={styles.modelActionRow}>
                  <TouchableOpacity
                    style={[
                      styles.primaryModalBtn,
                      { flex: 1 },
                      downloadingGemma && { opacity: 0.6 },
                    ]}
                    onPress={handleDownloadGemma}
                    disabled={downloadingGemma}>
                    <Ionicons name="cloud-download-outline" size={17} color="#FFFFFF" />
                    <Text style={styles.primaryModalBtnText}>
                      {downloadingGemma
                        ? 'Downloading Gemma 3 1B...'
                        : gemmaStatus.ready
                          ? 'Re-download Gemma'
                          : 'Download Gemma 3 1B (~529 MB)'}
                    </Text>
                  </TouchableOpacity>
                  {gemmaStatus.ready && (
                    <TouchableOpacity
                      style={[
                        styles.deleteModelBtn,
                        deletingModel === 'gemma' && { opacity: 0.5 },
                      ]}
                      onPress={() => handleDeleteModel('gemma', 'Gemma 3 1B')}
                      disabled={deletingModel === 'gemma' || downloadingGemma}>
                      <Ionicons name="trash-outline" size={18} color={COLORS.danger} />
                    </TouchableOpacity>
                  )}
                </View>
              </View>

              {/* 2. Qwen 3.5 2B Local (LiteRT-LM) */}
              <View style={styles.setupCard}>
                <View style={styles.setupCardHead}>
                  <View style={styles.setupTitleRow}>
                    <Ionicons name="cube-outline" size={18} color={COLORS.violet} />
                    <Text style={styles.setupCardTitle}>Qwen 3.5 2B (LiteRT-LM)</Text>
                  </View>
                  <View
                    style={[
                      styles.readyPill,
                      qwenStatus.ready && styles.readyPillOk,
                    ]}>
                    <Text
                      style={[
                        styles.readyPillText,
                        qwenStatus.ready && { color: COLORS.success },
                      ]}>
                      {qwenStatus.ready ? `Ready (${qwenStatus.sizeMb} MB)` : 'Not Installed'}
                    </Text>
                  </View>
                </View>

                <Text style={styles.inputLabel}>LiteRT-LM `.litertlm` Model URL</Text>
                <TextInput
                  style={styles.modalInput}
                  value={qwenUrl}
                  onChangeText={setQwenUrl}
                  placeholder="https://...Qwen3.5-2B_int8.litertlm"
                  placeholderTextColor={COLORS.textMuted}
                  autoCapitalize="none"
                />

                {downloadingQwen && qwenDlProgress && (
                  <View style={styles.progressWrap}>
                    <View style={styles.progressBarBg}>
                      <View
                        style={[
                          styles.progressBarFill,
                          { width: `${qwenDlProgress.percent}%`, backgroundColor: COLORS.violet },
                        ]}
                      />
                    </View>
                    <Text style={styles.progressLabel}>
                      {qwenDlProgress.percent}% ({Math.round(qwenDlProgress.downloadedMb)} MB)
                    </Text>
                  </View>
                )}

                <View style={styles.modelActionRow}>
                  <TouchableOpacity
                    style={[
                      styles.primaryModalBtn,
                      { flex: 1, backgroundColor: '#6D28D9' },
                      downloadingQwen && { opacity: 0.6 },
                    ]}
                    onPress={handleDownloadQwen}
                    disabled={downloadingQwen}>
                    <Ionicons name="cloud-download-outline" size={17} color="#FFFFFF" />
                    <Text style={styles.primaryModalBtnText}>
                      {downloadingQwen
                        ? 'Downloading Qwen 3.5 2B...'
                        : qwenStatus.ready
                          ? 'Re-download Qwen 3.5 2B'
                          : 'Download Qwen 3.5 2B (~1.97 GB)'}
                    </Text>
                  </TouchableOpacity>
                  {qwenStatus.ready && (
                    <TouchableOpacity
                      style={[
                        styles.deleteModelBtn,
                        deletingModel === 'qwen' && { opacity: 0.5 },
                      ]}
                      onPress={() => handleDeleteModel('qwen', 'Qwen 3.5 2B')}
                      disabled={deletingModel === 'qwen' || downloadingQwen}>
                      <Ionicons name="trash-outline" size={18} color={COLORS.danger} />
                    </TouchableOpacity>
                  )}
                </View>
              </View>

              {/* 3. Offline Vosk Voice Pack */}
              <View style={styles.setupCard}>
                <View style={styles.setupCardHead}>
                  <View style={styles.setupTitleRow}>
                    <Ionicons name="mic-circle" size={19} color={COLORS.accent} />
                    <Text style={styles.setupCardTitle}>Offline Voice Pack (Vosk ASR)</Text>
                  </View>
                  <View
                    style={[
                      styles.readyPill,
                      voskStatus.ready && styles.readyPillOk,
                    ]}>
                    <Text
                      style={[
                        styles.readyPillText,
                        voskStatus.ready && { color: COLORS.success },
                      ]}>
                      {voskStatus.ready ? `Ready (${voskStatus.sizeMb} MB)` : 'Required'}
                    </Text>
                  </View>
                </View>

                <Text style={styles.inputLabel}>Vosk Acoustic Model URL (.zip)</Text>
                <TextInput
                  style={styles.modalInput}
                  value={voskUrl}
                  onChangeText={setVoskUrl}
                  placeholder="https://...vosk-model-small-en-us-0.15.zip"
                  placeholderTextColor={COLORS.textMuted}
                  autoCapitalize="none"
                />

                {downloadingVosk && voskDlProgress && (
                  <View style={styles.progressWrap}>
                    <View style={styles.progressBarBg}>
                      <View
                        style={[
                          styles.progressBarFill,
                          { width: `${voskDlProgress.percent}%`, backgroundColor: COLORS.accent },
                        ]}
                      />
                    </View>
                    <Text style={styles.progressLabel}>
                      {voskDlProgress.percent}% ({Math.round(voskDlProgress.downloadedMb)} MB)
                    </Text>
                  </View>
                )}

                <View style={styles.modelActionRow}>
                  <TouchableOpacity
                    style={[
                      styles.primaryModalBtn,
                      { flex: 1, backgroundColor: '#0E7490' },
                      downloadingVosk && { opacity: 0.6 },
                    ]}
                    onPress={handleDownloadVosk}
                    disabled={downloadingVosk}>
                    <Ionicons name="volume-high-outline" size={17} color="#FFFFFF" />
                    <Text style={styles.primaryModalBtnText}>
                      {downloadingVosk
                        ? 'Installing Voice Engine...'
                        : voskStatus.ready
                          ? 'Re-install Offline Voice'
                          : 'Download Offline Voice (~39 MB)'}
                    </Text>
                  </TouchableOpacity>
                  {voskStatus.ready && (
                    <TouchableOpacity
                      style={[
                        styles.deleteModelBtn,
                        deletingModel === 'vosk' && { opacity: 0.5 },
                      ]}
                      onPress={() => handleDeleteModel('vosk', 'Offline Voice Pack')}
                      disabled={deletingModel === 'vosk' || downloadingVosk}>
                      <Ionicons name="trash-outline" size={18} color={COLORS.danger} />
                    </TouchableOpacity>
                  )}
                </View>
              </View>

              {/* 3. Noise Environment & Optional Porcupine */}
              <View style={styles.setupCard}>
                <View style={styles.setupTitleRow}>
                  <Ionicons name="pulse" size={18} color={COLORS.violet} />
                  <Text style={styles.setupCardTitle}>Noise Cancellation (RNNoise + Silero)</Text>
                </View>
                <View style={styles.noiseGrid}>
                  {NOISE_PROFILES.map(p => (
                    <TouchableOpacity
                      key={p.id}
                      style={[
                        styles.noiseChip,
                        noiseEnv === p.id && styles.noiseChipActive,
                      ]}
                      onPress={() => handleSaveVoiceConfig(p.id)}>
                      <Text
                        style={[
                          styles.noiseChipTitle,
                          noiseEnv === p.id && { color: '#FFFFFF' },
                        ]}>
                        {p.label}
                      </Text>
                      <Text style={styles.noiseChipSub}>{p.desc}</Text>
                    </TouchableOpacity>
                  ))}
                </View>

                <Text style={[styles.inputLabel, { marginTop: 12 }]}>
                  Optional Picovoice AccessKey (DSP Wake Accelerator)
                </Text>
                <View style={styles.rowGap}>
                  <TextInput
                    style={[styles.modalInput, { flex: 1, marginBottom: 0 }]}
                    value={picovoiceKey}
                    onChangeText={setPicovoiceKey}
                    placeholder="Optional Porcupine key..."
                    placeholderTextColor={COLORS.textMuted}
                    autoCapitalize="none"
                  />
                  <TouchableOpacity
                    style={styles.saveSmallBtn}
                    onPress={() => handleSaveVoiceConfig()}
                    disabled={savingVoiceCfg}>
                    <Text style={styles.saveSmallText}>
                      {savingVoiceCfg ? '...' : 'Save'}
                    </Text>
                  </TouchableOpacity>
                </View>
              </View>

              {/* 4. On-Device Benchmarks */}
              {benchmarks && (
                <View style={styles.setupCard}>
                  <View style={styles.setupTitleRow}>
                    <Ionicons name="speedometer-outline" size={18} color={COLORS.success} />
                    <Text style={styles.setupCardTitle}>Latency Telemetry</Text>
                  </View>
                  <View style={styles.benchGrid}>
                    <BenchMetric label="ASR" value={`${Math.round(benchmarks.avgAsrMs)} ms`} />
                    <BenchMetric label="Local LLM" value={`${Math.round(benchmarks.avgLlmMs)} ms`} />
                    <BenchMetric label="UI Act" value={`${Math.round(benchmarks.avgActionMs)} ms`} />
                    <BenchMetric label="Total" value={`${Math.round(benchmarks.avgTotalMs)} ms`} />
                  </View>
                </View>
              )}

              {/* Account Footer */}
              <View style={styles.accountFooter}>
                <View>
                  <Text style={styles.accountName}>{user?.name || 'Local User'}</Text>
                  <Text style={styles.accountEmail}>{user?.email || 'local@aira.device'}</Text>
                </View>
                <TouchableOpacity style={styles.signOutBtn} onPress={signOut}>
                  <Feather name="log-out" size={16} color={COLORS.danger} />
                  <Text style={styles.signOutText}>Sign Out</Text>
                </TouchableOpacity>
              </View>
            </ScrollView>
          </View>
        </View>
      </Modal>
    </SafeAreaView>
  );
};

const SystemPermRow: React.FC<{
  icon: string;
  title: string;
  subtitle: string;
  granted: boolean;
  onPress: () => void;
}> = ({ icon, title, subtitle, granted, onPress }) => (
  <TouchableOpacity style={styles.sysPermRow} onPress={onPress}>
    <View
      style={[
        styles.sysPermIcon,
        granted ? styles.sysPermIconOk : styles.sysPermIconWarn,
      ]}>
      <Ionicons
        name={icon}
        size={20}
        color={granted ? COLORS.success : COLORS.warning}
      />
    </View>
    <View style={styles.sysPermBody}>
      <Text style={styles.sysPermTitle}>{title}</Text>
      <Text style={styles.sysPermSub}>{subtitle}</Text>
    </View>
    <View style={[styles.sysStatusPill, granted && styles.sysStatusPillOk]}>
      <Text style={[styles.sysStatusText, granted && { color: COLORS.success }]}>
        {granted ? 'Enabled' : 'Enable'}
      </Text>
    </View>
  </TouchableOpacity>
);

const BenchMetric: React.FC<{ label: string; value: string }> = ({ label, value }) => (
  <View style={styles.benchBox}>
    <Text style={styles.benchVal}>{value}</Text>
    <Text style={styles.benchLbl}>{label}</Text>
  </View>
);

const styles = StyleSheet.create({
  root: { flex: 1, backgroundColor: COLORS.bg },
  viewLayer: {
    position: 'absolute',
    top: 0,
    left: 0,
    right: 0,
    bottom: 0,
    backgroundColor: COLORS.bg,
  },
  permOverlayLayer: {
    shadowColor: '#000',
    shadowOffset: { width: -6, height: 0 },
    shadowOpacity: 0.5,
    shadowRadius: 16,
    elevation: 14,
  },
  header: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    paddingHorizontal: 14,
    paddingVertical: 12,
    borderBottomWidth: 1,
    borderBottomColor: 'rgba(255,255,255,0.06)',
    backgroundColor: COLORS.bg,
  },
  iconBtn: {
    width: 38,
    height: 38,
    borderRadius: 12,
    alignItems: 'center',
    justifyContent: 'center',
    backgroundColor: COLORS.surface,
    position: 'relative',
  },
  badgeDot: {
    position: 'absolute',
    top: 7,
    right: 7,
    width: 7,
    height: 7,
    borderRadius: 4,
    backgroundColor: COLORS.danger,
  },
  headerCenter: { flex: 1, marginLeft: 12 },
  brandTitle: { fontSize: 18, fontWeight: '800', color: COLORS.textPrimary, letterSpacing: 0.6 },
  statusChip: {
    flexDirection: 'row',
    alignItems: 'center',
    alignSelf: 'flex-start',
    marginTop: 2,
    gap: 5,
  },
  statusChipLive: {},
  statusChipErr: {},
  statusDot: { width: 6, height: 6, borderRadius: 3 },
  statusChipText: { fontSize: 11, color: COLORS.textSecondary, fontWeight: '600' },
  headerRight: { flexDirection: 'row', alignItems: 'center', gap: 8 },
  setupBanner: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    backgroundColor: 'rgba(34, 211, 238, 0.09)',
    borderBottomWidth: 1,
    borderBottomColor: 'rgba(34, 211, 238, 0.22)',
    paddingHorizontal: 16,
    paddingVertical: 10,
  },
  setupBannerLeft: { flexDirection: 'row', alignItems: 'center', gap: 10, flex: 1 },
  setupBannerText: { color: '#CFFAFE', fontSize: 12, fontWeight: '600', flex: 1 },

  chatBody: { flex: 1 },
  chatScroll: { flex: 1 },
  chatScrollContent: { padding: 16, paddingBottom: 28, flexGrow: 1 },
  welcomeWrap: { marginTop: 12 },
  youCanSayCard: {
    backgroundColor: COLORS.surface,
    borderRadius: 22,
    padding: 18,
    borderWidth: 1,
    borderColor: COLORS.border,
  },
  youCanSayHeader: { flexDirection: 'row', alignItems: 'center', gap: 8, marginBottom: 14 },
  youCanSayTitle: { fontSize: 17, fontWeight: '700', color: COLORS.textPrimary },
  suggestionPill: {
    flexDirection: 'row',
    alignItems: 'center',
    backgroundColor: COLORS.surfaceAlt,
    borderRadius: 14,
    paddingVertical: 12,
    paddingHorizontal: 14,
    marginBottom: 10,
    borderWidth: 1,
    borderColor: 'rgba(255,255,255,0.06)',
  },
  suggestionText: { color: COLORS.textPrimary, fontSize: 13.5, flex: 1, lineHeight: 18 },
  localCapabilityRow: {
    flexDirection: 'row',
    gap: 10,
    marginTop: 14,
    justifyContent: 'center',
  },
  capBadge: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 6,
    backgroundColor: COLORS.surface,
    paddingHorizontal: 12,
    paddingVertical: 7,
    borderRadius: 20,
    borderWidth: 1,
    borderColor: COLORS.border,
  },
  capText: { color: COLORS.textSecondary, fontSize: 11.5, fontWeight: '600' },

  userBubbleWrap: { alignItems: 'flex-end', marginBottom: 12 },
  userBubble: {
    backgroundColor: COLORS.primary,
    borderRadius: 18,
    borderBottomRightRadius: 4,
    paddingHorizontal: 15,
    paddingVertical: 10,
    maxWidth: '84%',
  },
  userBubbleText: { color: '#FFFFFF', fontSize: 14.5, lineHeight: 20 },
  stepRow: {
    flexDirection: 'row',
    alignItems: 'center',
    marginBottom: 8,
    marginLeft: 6,
  },
  stepText: { color: COLORS.textMuted, fontSize: 12.5, fontStyle: 'italic' },
  assistantRow: { flexDirection: 'row', alignItems: 'flex-start', marginBottom: 14, gap: 10 },
  assistantAvatar: {
    width: 28,
    height: 28,
    borderRadius: 14,
    backgroundColor: COLORS.surfaceAlt,
    alignItems: 'center',
    justifyContent: 'center',
    marginTop: 2,
  },
  assistantContent: {
    flex: 1,
    backgroundColor: COLORS.surface,
    borderRadius: 16,
    borderTopLeftRadius: 4,
    padding: 13,
    borderWidth: 1,
    borderColor: COLORS.border,
  },
  assistantText: { color: COLORS.textPrimary, fontSize: 14.5, lineHeight: 21 },

  confirmCard: {
    backgroundColor: COLORS.surfaceAlt,
    borderRadius: 18,
    padding: 14,
    marginBottom: 14,
    borderWidth: 1,
    borderColor: 'rgba(245, 158, 11, 0.35)',
  },
  confirmHeader: { flexDirection: 'row', alignItems: 'center', gap: 8, marginBottom: 6 },
  confirmHeaderTitle: { color: COLORS.warning, fontWeight: '700', fontSize: 13 },
  confirmPrompt: { color: COLORS.textPrimary, fontSize: 14, lineHeight: 20, marginBottom: 10 },
  draftPreviewBox: {
    backgroundColor: COLORS.bg,
    borderRadius: 10,
    padding: 10,
    marginBottom: 12,
    borderWidth: 1,
    borderColor: COLORS.border,
  },
  draftPreviewText: { color: COLORS.textSecondary, fontSize: 13 },
  confirmActions: { flexDirection: 'row', gap: 10 },
  cancelActionBtn: {
    flex: 1,
    backgroundColor: COLORS.surfaceElevated,
    paddingVertical: 10,
    borderRadius: 12,
    alignItems: 'center',
  },
  cancelActionText: { color: COLORS.textPrimary, fontWeight: '700', fontSize: 13.5 },
  confirmActionBtn: {
    flex: 1,
    backgroundColor: COLORS.primary,
    paddingVertical: 10,
    borderRadius: 12,
    alignItems: 'center',
  },
  confirmActionText: { color: '#FFFFFF', fontWeight: '700', fontSize: 13.5 },
  resolvedPill: { flexDirection: 'row', alignItems: 'center', gap: 6 },
  resolvedText: { fontSize: 12.5, fontWeight: '700' },

  liveActivityRow: { flexDirection: 'row', alignItems: 'center', gap: 10, paddingVertical: 8 },
  liveActivityText: { color: COLORS.accent, fontSize: 12.5, fontWeight: '600' },

  bottomBarWrap: {
    paddingHorizontal: 14,
    paddingBottom: 14,
    paddingTop: 6,
    backgroundColor: COLORS.bg,
  },
  bottomCapsule: {
    flexDirection: 'row',
    alignItems: 'center',
    backgroundColor: COLORS.surface,
    borderRadius: 28,
    paddingHorizontal: 10,
    paddingVertical: 6,
    borderWidth: 1.5,
    borderColor: 'rgba(91, 127, 255, 0.55)',
    shadowColor: COLORS.primary,
    shadowOffset: { width: 0, height: 0 },
    shadowOpacity: 0.35,
    shadowRadius: 12,
    elevation: 8,
  },
  orbMini: {
    width: 32,
    height: 32,
    borderRadius: 16,
    backgroundColor: COLORS.primary,
    alignItems: 'center',
    justifyContent: 'center',
  },
  askInput: {
    flex: 1,
    color: COLORS.textPrimary,
    fontSize: 15,
    paddingHorizontal: 12,
    paddingVertical: 8,
  },
  sendIconBtn: { paddingHorizontal: 4 },
  micBtn: {
    width: 36,
    height: 36,
    borderRadius: 18,
    alignItems: 'center',
    justifyContent: 'center',
    backgroundColor: COLORS.surfaceAlt,
  },
  micBtnActive: { backgroundColor: COLORS.primary },

  // Permissions Screen
  permScreenTitle: { fontSize: 18, fontWeight: '800', color: COLORS.textPrimary },
  permListContent: { padding: 16, paddingBottom: 36 },
  sectionHeading: {
    fontSize: 13,
    fontWeight: '700',
    color: COLORS.textSecondary,
    textTransform: 'uppercase',
    letterSpacing: 0.8,
    marginBottom: 10,
  },
  sysPermCard: {
    backgroundColor: COLORS.surface,
    borderRadius: 18,
    borderWidth: 1,
    borderColor: COLORS.border,
    marginBottom: 22,
    overflow: 'hidden',
  },
  sysPermRow: { flexDirection: 'row', alignItems: 'center', padding: 14 },
  sysPermIcon: {
    width: 40,
    height: 40,
    borderRadius: 12,
    alignItems: 'center',
    justifyContent: 'center',
  },
  sysPermIconOk: { backgroundColor: COLORS.successSoft },
  sysPermIconWarn: { backgroundColor: COLORS.warningSoft },
  sysPermBody: { flex: 1, marginHorizontal: 12 },
  sysPermTitle: { color: COLORS.textPrimary, fontWeight: '700', fontSize: 14.5 },
  sysPermSub: { color: COLORS.textSecondary, fontSize: 12, marginTop: 2 },
  sysStatusPill: {
    backgroundColor: COLORS.warningSoft,
    paddingHorizontal: 10,
    paddingVertical: 5,
    borderRadius: 10,
  },
  sysStatusPillOk: { backgroundColor: COLORS.successSoft },
  sysStatusText: { color: COLORS.warning, fontSize: 11.5, fontWeight: '700' },
  rowDivider: { height: 1, backgroundColor: COLORS.border, marginLeft: 66 },

  appsHeaderRow: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    marginBottom: 10,
  },
  appsSub: { color: COLORS.textMuted, fontSize: 12 },
  batchBtns: { flexDirection: 'row', gap: 8 },
  batchBtn: {
    backgroundColor: COLORS.surfaceAlt,
    borderRadius: 10,
    paddingHorizontal: 10,
    paddingVertical: 6,
    borderWidth: 1,
    borderColor: COLORS.border,
  },
  batchBtnText: { color: COLORS.textPrimary, fontSize: 12, fontWeight: '600' },
  searchBox: {
    flexDirection: 'row',
    alignItems: 'center',
    backgroundColor: COLORS.surface,
    borderRadius: 14,
    paddingHorizontal: 12,
    borderWidth: 1,
    borderColor: COLORS.border,
    marginBottom: 10,
  },
  searchInput: { flex: 1, color: COLORS.textPrimary, paddingVertical: 10, paddingLeft: 8, fontSize: 14 },
  filterPills: { flexDirection: 'row', gap: 8, marginBottom: 12 },
  filterChip: {
    backgroundColor: COLORS.surface,
    paddingHorizontal: 12,
    paddingVertical: 6,
    borderRadius: 16,
    borderWidth: 1,
    borderColor: COLORS.border,
  },
  filterChipActive: { backgroundColor: COLORS.primarySoft, borderColor: COLORS.primary },
  filterChipText: { color: COLORS.textSecondary, fontSize: 12, fontWeight: '600' },
  filterChipTextActive: { color: COLORS.primary },
  appCard: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    backgroundColor: COLORS.surface,
    borderRadius: 16,
    padding: 12,
    marginBottom: 10,
    borderWidth: 1,
    borderColor: COLORS.border,
  },
  appLeft: { flexDirection: 'row', alignItems: 'center', flex: 1, marginRight: 8 },
  appIconImg: { width: 42, height: 42, borderRadius: 11 },
  appIconPlaceholder: {
    width: 42,
    height: 42,
    borderRadius: 11,
    backgroundColor: COLORS.surfaceAlt,
    alignItems: 'center',
    justifyContent: 'center',
  },
  appInfo: { flex: 1, marginLeft: 12 },
  appTitleRow: { flexDirection: 'row', alignItems: 'center', gap: 6 },
  appName: { color: COLORS.textPrimary, fontWeight: '700', fontSize: 14.5, flexShrink: 1 },
  typeTag: {
    paddingHorizontal: 6,
    paddingVertical: 2,
    borderRadius: 6,
  },
  typeTagUser: { backgroundColor: COLORS.primarySoft },
  typeTagSys: { backgroundColor: 'rgba(34, 211, 238, 0.14)' },
  typeTagText: { fontSize: 9.5, fontWeight: '800', color: COLORS.primary },
  pkgText: { color: COLORS.textMuted, fontSize: 11, marginTop: 2 },

  // Modal Setup
  modalBackdrop: {
    flex: 1,
    backgroundColor: 'rgba(0,0,0,0.72)',
    justifyContent: 'flex-end',
  },
  modalSheet: {
    backgroundColor: COLORS.bg,
    borderTopLeftRadius: 26,
    borderTopRightRadius: 26,
    maxHeight: '90%',
    borderTopWidth: 1,
    borderColor: COLORS.border,
  },
  modalHeader: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    paddingHorizontal: 20,
    paddingVertical: 16,
    borderBottomWidth: 1,
    borderBottomColor: COLORS.border,
  },
  modalTitle: { fontSize: 18, fontWeight: '800', color: COLORS.textPrimary },
  modalSub: { fontSize: 12, color: COLORS.textSecondary, marginTop: 2 },
  closeBtn: {
    width: 34,
    height: 34,
    borderRadius: 17,
    backgroundColor: COLORS.surfaceAlt,
    alignItems: 'center',
    justifyContent: 'center',
  },
  modalBody: { padding: 16, paddingBottom: 34 },
  setupCard: {
    backgroundColor: COLORS.surface,
    borderRadius: 18,
    padding: 14,
    borderWidth: 1,
    borderColor: COLORS.border,
    marginBottom: 14,
  },
  setupCardHead: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    marginBottom: 10,
  },
  setupTitleRow: { flexDirection: 'row', alignItems: 'center', gap: 8, marginBottom: 4 },
  setupCardTitle: { color: COLORS.textPrimary, fontWeight: '700', fontSize: 14.5 },
  readyPill: {
    backgroundColor: COLORS.warningSoft,
    paddingHorizontal: 9,
    paddingVertical: 4,
    borderRadius: 10,
  },
  readyPillOk: { backgroundColor: COLORS.successSoft },
  readyPillText: { color: COLORS.warning, fontSize: 11, fontWeight: '700' },
  inputLabel: { color: COLORS.textSecondary, fontSize: 11.5, fontWeight: '600', marginBottom: 6 },
  modalInput: {
    backgroundColor: COLORS.surfaceAlt,
    color: COLORS.textPrimary,
    borderRadius: 12,
    paddingHorizontal: 12,
    paddingVertical: 9,
    fontSize: 12.5,
    borderWidth: 1,
    borderColor: COLORS.border,
    marginBottom: 10,
  },
  progressWrap: { marginBottom: 10 },
  progressBarBg: {
    height: 6,
    borderRadius: 3,
    backgroundColor: COLORS.surfaceAlt,
    overflow: 'hidden',
  },
  progressBarFill: { height: 6, backgroundColor: COLORS.primary },
  progressLabel: { color: COLORS.textSecondary, fontSize: 11, marginTop: 4 },
  primaryModalBtn: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'center',
    gap: 8,
    backgroundColor: COLORS.primary,
    paddingVertical: 11,
    borderRadius: 12,
  },
  primaryModalBtnText: { color: '#FFFFFF', fontWeight: '700', fontSize: 13.5 },
  modelSelectorRow: { flexDirection: 'row', gap: 10, marginTop: 8 },
  modelSelectorCard: {
    flex: 1,
    backgroundColor: COLORS.surfaceAlt,
    borderRadius: 14,
    padding: 12,
    borderWidth: 1,
    borderColor: COLORS.border,
  },
  modelSelectorCardActive: {
    backgroundColor: COLORS.primarySoft,
    borderColor: COLORS.primary,
  },
  modelSelectorTop: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    marginBottom: 4,
  },
  modelSelectorName: { color: COLORS.textPrimary, fontWeight: '800', fontSize: 13.5 },
  modelSelectorEngine: { color: COLORS.textSecondary, fontSize: 11, marginBottom: 6 },
  modelSelectorState: { fontSize: 11, fontWeight: '700' },
  modelActionRow: { flexDirection: 'row', alignItems: 'center', gap: 10 },
  deleteModelBtn: {
    width: 44,
    height: 44,
    borderRadius: 12,
    backgroundColor: COLORS.dangerSoft,
    borderWidth: 1,
    borderColor: 'rgba(239, 68, 68, 0.35)',
    alignItems: 'center',
    justifyContent: 'center',
  },

  noiseGrid: { flexDirection: 'row', flexWrap: 'wrap', gap: 8, marginTop: 8 },
  noiseChip: {
    width: '48%',
    backgroundColor: COLORS.surfaceAlt,
    borderRadius: 12,
    padding: 10,
    borderWidth: 1,
    borderColor: COLORS.border,
  },
  noiseChipActive: { backgroundColor: COLORS.primarySoft, borderColor: COLORS.primary },
  noiseChipTitle: { color: COLORS.textPrimary, fontWeight: '700', fontSize: 13 },
  noiseChipSub: { color: COLORS.textMuted, fontSize: 11, marginTop: 2 },
  rowGap: { flexDirection: 'row', alignItems: 'center', gap: 8 },
  saveSmallBtn: {
    backgroundColor: COLORS.primary,
    paddingHorizontal: 14,
    paddingVertical: 10,
    borderRadius: 12,
  },
  saveSmallText: { color: '#FFFFFF', fontWeight: '700', fontSize: 13 },

  benchGrid: { flexDirection: 'row', gap: 8, marginTop: 8 },
  benchBox: {
    flex: 1,
    backgroundColor: COLORS.surfaceAlt,
    borderRadius: 12,
    paddingVertical: 10,
    alignItems: 'center',
  },
  benchVal: { color: COLORS.textPrimary, fontWeight: '800', fontSize: 13 },
  benchLbl: { color: COLORS.textMuted, fontSize: 10.5, marginTop: 2 },

  accountFooter: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    backgroundColor: COLORS.surface,
    borderRadius: 16,
    padding: 14,
    borderWidth: 1,
    borderColor: COLORS.border,
  },
  accountName: { color: COLORS.textPrimary, fontWeight: '700', fontSize: 14 },
  accountEmail: { color: COLORS.textMuted, fontSize: 12, marginTop: 2 },
  signOutBtn: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 6,
    backgroundColor: COLORS.dangerSoft,
    paddingHorizontal: 12,
    paddingVertical: 8,
    borderRadius: 10,
  },
  signOutText: { color: COLORS.danger, fontWeight: '700', fontSize: 12.5 },
});
