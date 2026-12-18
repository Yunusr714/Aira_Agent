import React from 'react';
import {ActivityIndicator, StyleSheet, Text, View} from 'react-native';
import {useAuth} from '../context/AuthContext';
import {AuthScreen} from '../screens/AuthScreen';
import {HomeScreen} from '../screens/HomeScreen';
import {COLORS} from '../theme/colors';

export const AppNavigator: React.FC = () => {
  const {user, loading} = useAuth();

  if (loading) {
    return (
      <View style={styles.loadingScreen}>
        <ActivityIndicator size="large" color={COLORS.primary} />
        <Text style={styles.loadingLabel}>Starting AIRA...</Text>
      </View>
    );
  }

  if (!user) {
    return <AuthScreen />;
  }

  return <HomeScreen />;
};

const styles = StyleSheet.create({
  loadingScreen: {
    flex: 1,
    backgroundColor: COLORS.bg,
    alignItems: 'center',
    justifyContent: 'center',
  },
  loadingLabel: {color: COLORS.textSecondary, marginTop: 12, fontSize: 14},
});
