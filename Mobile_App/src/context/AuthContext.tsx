import React, {createContext, useCallback, useContext, useEffect, useState} from 'react';
import AsyncStorage from '@react-native-async-storage/async-storage';
import {airaApi, DEFAULT_BACKEND_URL} from '../services/api';
import {AiraBridge} from '../native/AiraBridge';
import {UserProfile} from '../types/aira';

const STORAGE_TOKEN = '@aira/token';
const STORAGE_USER = '@aira/user';
const STORAGE_BACKEND_URL = '@aira/backend_url';

interface AuthContextValue {
  user: UserProfile | null;
  token: string | null;
  backendUrl: string;
  loading: boolean;
  signInWithGoogle: (params: {
    id_token?: string;
    email?: string;
    name?: string;
    picture?: string;
  }) => Promise<void>;
  continueLocalMode: (email?: string, name?: string) => Promise<void>;
  refreshProfile: () => Promise<void>;
  setBackendUrl: (url: string) => Promise<void>;
  signOut: () => Promise<void>;
  setUser: React.Dispatch<React.SetStateAction<UserProfile | null>>;
}

const AuthContext = createContext<AuthContextValue | undefined>(undefined);

export const AuthProvider: React.FC<{children: React.ReactNode}> = ({children}) => {
  const [user, setUser] = useState<UserProfile | null>(null);
  const [token, setToken] = useState<string | null>(null);
  const [backendUrl, setBackendUrlState] = useState<string>(DEFAULT_BACKEND_URL);
  const [loading, setLoading] = useState<boolean>(true);

  const syncNative = useCallback(
    async (url: string, jwtToken: string | null, hybridMode = true) => {
      if (jwtToken) {
        await AiraBridge.syncRuntimeConfig(url, jwtToken, hybridMode);
      }
    },
    [],
  );

  useEffect(() => {
    const hydrate = async () => {
      try {
        const savedUrl = (await AsyncStorage.getItem(STORAGE_BACKEND_URL)) || DEFAULT_BACKEND_URL;
        const savedToken = await AsyncStorage.getItem(STORAGE_TOKEN);
        const savedUserRaw = await AsyncStorage.getItem(STORAGE_USER);
        setBackendUrlState(savedUrl);
        airaApi.setConfig(savedUrl, savedToken);

        if (savedUserRaw) {
          const cachedUser = JSON.parse(savedUserRaw) as UserProfile;
          setUser(cachedUser);
        }

        if (savedToken && savedToken !== 'local-offline') {
          setToken(savedToken);
          try {
            const profile = await airaApi.getMe();
            setUser(profile);
            await AsyncStorage.setItem(STORAGE_USER, JSON.stringify(profile));
            await syncNative(savedUrl, savedToken, profile.hybrid_mode);
          } catch {
            // Keep cached profile usable offline when backend is not running
            if (!savedUserRaw) {
              await AsyncStorage.removeItem(STORAGE_TOKEN);
              setToken(null);
              setUser(null);
            }
          }
        } else if (savedToken === 'local-offline' && savedUserRaw) {
          setToken('local-offline');
        }
      } catch {
        setToken(null);
        setUser(null);
      } finally {
        setLoading(false);
      }
    };
    hydrate();
  }, [syncNative]);

  const buildLocalUser = (email = 'local@aira.device', name = 'AIRA User'): UserProfile => ({
    id: 'local-device',
    email,
    name,
    picture: undefined,
    llm_provider: 'gemma_local',
    has_groq_key: false,
    groq_key_masked: '',
    groq_model: '',
    has_gemini_key: false,
    gemini_key_masked: '',
    gemini_model: '',
    has_kaggle_url: false,
    kaggle_base_url: '',
    kaggle_model: '',
    permitted_apps: [],
    hybrid_mode: true,
    require_sensitive_confirmation: true,
    wake_word_enabled: true,
  });

  const continueLocalMode = useCallback(async (email?: string, name?: string) => {
    const cleanEmail = (email || '').trim().toLowerCase() || 'local@aira.device';
    const cleanName = (name || '').trim() || cleanEmail.split('@')[0] || 'AIRA User';
    const localProfile = buildLocalUser(cleanEmail, cleanName);
    await AsyncStorage.setItem(STORAGE_TOKEN, 'local-offline');
    await AsyncStorage.setItem(STORAGE_USER, JSON.stringify(localProfile));
    setToken('local-offline');
    setUser(localProfile);
  }, []);

  const signInWithGoogle = useCallback(
    async (params: {id_token?: string; email?: string; name?: string; picture?: string}) => {
      try {
        airaApi.setConfig(backendUrl, null);
        const auth = await airaApi.googleSignIn(params);
        airaApi.setConfig(backendUrl, auth.access_token);
        await AsyncStorage.setItem(STORAGE_TOKEN, auth.access_token);
        await AsyncStorage.setItem(STORAGE_USER, JSON.stringify(auth.user));
        setToken(auth.access_token);
        setUser(auth.user);
        await syncNative(backendUrl, auth.access_token, auth.user.hybrid_mode);
      } catch {
        // Fallback smoothly to on-device Local AIRA profile if backend server is offline
        await continueLocalMode(params.email, params.name);
      }
    },
    [backendUrl, continueLocalMode, syncNative],
  );

  const refreshProfile = useCallback(async () => {
    if (!token) {
      return;
    }
    const profile = await airaApi.getMe();
    setUser(profile);
    await syncNative(backendUrl, token, profile.hybrid_mode);
  }, [backendUrl, syncNative, token]);

  const setBackendUrl = useCallback(
    async (url: string) => {
      const cleaned = url.trim().replace(/\/+$/, '') || DEFAULT_BACKEND_URL;
      setBackendUrlState(cleaned);
      await AsyncStorage.setItem(STORAGE_BACKEND_URL, cleaned);
      airaApi.setConfig(cleaned, token);
      if (token) {
        await syncNative(cleaned, token, user?.hybrid_mode ?? true);
      }
    },
    [syncNative, token, user?.hybrid_mode],
  );

  const signOut = useCallback(async () => {
    await AiraBridge.stopAssistant();
    await AsyncStorage.removeItem(STORAGE_TOKEN);
    await AsyncStorage.removeItem(STORAGE_USER);
    airaApi.setConfig(backendUrl, null);
    setToken(null);
    setUser(null);
  }, [backendUrl]);

  return (
    <AuthContext.Provider
      value={{
        user,
        token,
        backendUrl,
        loading,
        signInWithGoogle,
        continueLocalMode,
        refreshProfile,
        setBackendUrl,
        signOut,
        setUser,
      }}>
      {children}
    </AuthContext.Provider>
  );
};

export function useAuth(): AuthContextValue {
  const ctx = useContext(AuthContext);
  if (!ctx) {
    throw new Error('useAuth must be used inside AuthProvider');
  }
  return ctx;
}
