import React, {useState} from 'react';
import {
  ActivityIndicator,
  Alert,
  KeyboardAvoidingView,
  Platform,
  SafeAreaView,
  StyleSheet,
  Text,
  TextInput,
  TouchableOpacity,
  View,
} from 'react-native';
import {GoogleSignin} from '@react-native-google-signin/google-signin';
import Ionicons from 'react-native-vector-icons/Ionicons';
import {useAuth} from '../context/AuthContext';
import {COLORS} from '../theme/colors';

export const AuthScreen: React.FC = () => {
  const {signInWithGoogle, continueLocalMode, backendUrl, setBackendUrl} = useAuth();
  const [email, setEmail] = useState('');
  const [name, setName] = useState('');
  const [serverInput, setServerInput] = useState(backendUrl);
  const [showServerConfig, setShowServerConfig] = useState(false);
  const [submitting, setSubmitting] = useState(false);

  const handleGoogleSdkSignIn = async () => {
    setSubmitting(true);
    try {
      await setBackendUrl(serverInput);
      GoogleSignin.configure({
        webClientId: '46929783528-dvvf7qingr46sldbc15jl015crv8coef.apps.googleusercontent.com',
      });
      await GoogleSignin.hasPlayServices();
      const userInfo = await GoogleSignin.signIn();
      const idToken = userInfo.data?.idToken ?? undefined;
      const gEmail = userInfo.data?.user.email ?? undefined;
      const gName = userInfo.data?.user.name ?? undefined;
      const gPhoto = userInfo.data?.user.photo ?? undefined;

      if (!idToken && !gEmail) {
        throw new Error('Google Sign-In did not return an account email.');
      }
      await signInWithGoogle({
        id_token: idToken,
        email: gEmail,
        name: gName,
        picture: gPhoto,
      });
    } catch (err: any) {
      Alert.alert(
        'Google Sign-In',
        err?.message || 'Google Sign-In unavailable in this build. Use Google Email below.',
      );
    } finally {
      setSubmitting(false);
    }
  };

  const handleEmailSignIn = async () => {
    const trimmed = email.trim().toLowerCase();
    if (!trimmed || !trimmed.includes('@')) {
      Alert.alert('Invalid Email', 'Please enter your Google email address.');
      return;
    }
    setSubmitting(true);
    try {
      await setBackendUrl(serverInput);
      await signInWithGoogle({
        email: trimmed,
        name: name.trim() || trimmed.split('@')[0],
      });
    } catch (err: any) {
      Alert.alert('Sign-In Failed', err?.message || 'Could not reach AIRA backend.');
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <SafeAreaView style={styles.container}>
      <KeyboardAvoidingView
        behavior={Platform.OS === 'ios' ? 'padding' : undefined}
        style={styles.inner}>
        <View style={styles.brandBlock}>
          <View style={styles.logoBadge}>
            <Ionicons name="sparkles" size={28} color="#FFFFFF" />
          </View>
          <Text style={styles.title}>AIRA</Text>
          <Text style={styles.tagline}>Your Phone. Your Voice. On-Device AI.</Text>
          <Text style={styles.subtitle}>
            100% Local AI Assistant powered by Gemma 3 1B + Offline Voice Engine.
          </Text>
        </View>

        <View style={styles.card}>
          <TouchableOpacity
            style={[styles.primaryBtn, {marginTop: 0, marginBottom: 12}]}
            onPress={() => continueLocalMode(email || undefined, name || undefined)}
            disabled={submitting}>
            <View style={{flexDirection: 'row', alignItems: 'center', gap: 8}}>
              <Ionicons name="flash" size={18} color="#FFFFFF" />
              <Text style={styles.primaryBtnText}>Start Local AIRA (No Account Needed)</Text>
            </View>
          </TouchableOpacity>

          <TouchableOpacity
            style={styles.googleSdkBtn}
            onPress={handleGoogleSdkSignIn}
            disabled={submitting}>
            <Text style={styles.googleSdkBtnText}>Continue with Google Account</Text>
          </TouchableOpacity>

          <View style={styles.dividerRow}>
            <View style={styles.divider} />
            <Text style={styles.dividerText}>or sign in with Google email</Text>
            <View style={styles.divider} />
          </View>

          <Text style={styles.label}>Google Email</Text>
          <TextInput
            style={styles.input}
            placeholder="you@gmail.com"
            placeholderTextColor={COLORS.textMuted}
            keyboardType="email-address"
            autoCapitalize="none"
            autoCorrect={false}
            value={email}
            onChangeText={setEmail}
          />

          <Text style={styles.label}>Name (optional)</Text>
          <TextInput
            style={styles.input}
            placeholder="Your name"
            placeholderTextColor={COLORS.textMuted}
            value={name}
            onChangeText={setName}
          />

          <TouchableOpacity
            style={[styles.primaryBtn, submitting && styles.disabledBtn]}
            onPress={handleEmailSignIn}
            disabled={submitting}>
            {submitting ? (
              <ActivityIndicator color="#FFFFFF" />
            ) : (
              <Text style={styles.primaryBtnText}>Sign Up / Sign In</Text>
            )}
          </TouchableOpacity>

          <TouchableOpacity
            style={styles.serverToggle}
            onPress={() => setShowServerConfig(prev => !prev)}>
            <Text style={styles.serverToggleText}>
              {showServerConfig ? 'Hide Backend URL' : 'Configure Backend Server URL'}
            </Text>
          </TouchableOpacity>

          {showServerConfig && (
            <View style={styles.serverBox}>
              <Text style={styles.label}>FastAPI Backend URL</Text>
              <TextInput
                style={styles.input}
                value={serverInput}
                onChangeText={setServerInput}
                autoCapitalize="none"
                placeholder="http://10.0.2.2:8000"
                placeholderTextColor={COLORS.textMuted}
              />
            </View>
          )}
        </View>
      </KeyboardAvoidingView>
    </SafeAreaView>
  );
};

const styles = StyleSheet.create({
  container: {
    flex: 1,
    backgroundColor: COLORS.bg,
  },
  inner: {
    flex: 1,
    justifyContent: 'center',
    paddingHorizontal: 22,
  },
  brandBlock: {
    alignItems: 'center',
    marginBottom: 24,
  },
  logoBadge: {
    width: 64,
    height: 64,
    borderRadius: 20,
    backgroundColor: COLORS.primary,
    alignItems: 'center',
    justifyContent: 'center',
    marginBottom: 12,
    elevation: 4,
  },
  logoText: {
    color: '#FFFFFF',
    fontSize: 30,
    fontWeight: '800',
  },
  title: {
    fontSize: 30,
    fontWeight: '800',
    color: COLORS.textPrimary,
    letterSpacing: 2,
  },
  tagline: {
    fontSize: 13,
    color: COLORS.primary,
    fontWeight: '600',
    marginTop: 4,
  },
  subtitle: {
    fontSize: 13,
    color: COLORS.textSecondary,
    textAlign: 'center',
    marginTop: 8,
    lineHeight: 19,
  },
  card: {
    backgroundColor: COLORS.surface,
    borderRadius: 22,
    padding: 20,
    borderWidth: 1,
    borderColor: COLORS.border,
    elevation: 3,
  },
  googleSdkBtn: {
    backgroundColor: COLORS.surfaceAlt,
    borderWidth: 1,
    borderColor: COLORS.border,
    borderRadius: 12,
    paddingVertical: 14,
    alignItems: 'center',
  },
  googleSdkBtnText: {
    color: COLORS.textPrimary,
    fontWeight: '700',
    fontSize: 15,
  },
  dividerRow: {
    flexDirection: 'row',
    alignItems: 'center',
    marginVertical: 16,
  },
  divider: {
    flex: 1,
    height: 1,
    backgroundColor: COLORS.border,
  },
  dividerText: {
    color: COLORS.textMuted,
    fontSize: 12,
    marginHorizontal: 10,
  },
  label: {
    color: COLORS.textSecondary,
    fontSize: 12,
    fontWeight: '600',
    marginBottom: 6,
  },
  input: {
    backgroundColor: COLORS.surfaceAlt,
    borderWidth: 1,
    borderColor: COLORS.border,
    borderRadius: 12,
    color: COLORS.textPrimary,
    paddingHorizontal: 14,
    paddingVertical: 12,
    fontSize: 15,
    marginBottom: 14,
  },
  primaryBtn: {
    backgroundColor: COLORS.primary,
    borderRadius: 12,
    paddingVertical: 14,
    alignItems: 'center',
    marginTop: 4,
  },
  disabledBtn: {
    opacity: 0.65,
  },
  primaryBtnText: {
    color: '#FFFFFF',
    fontSize: 15,
    fontWeight: '700',
  },
  serverToggle: {
    marginTop: 14,
    alignItems: 'center',
  },
  serverToggleText: {
    color: COLORS.primary,
    fontSize: 12,
    fontWeight: '600',
  },
  serverBox: {
    marginTop: 12,
  },
});
