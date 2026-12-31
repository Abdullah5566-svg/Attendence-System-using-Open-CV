import { useEffect, useState } from 'react';
import { ScrollView, StyleSheet, Text, TextInput, TouchableOpacity } from 'react-native';
import * as LocalAuthentication from 'expo-local-authentication';

const DEFAULT_SERVER = '192.168.137.1:5000';

export default function App() {
  const [server, setServer] = useState(DEFAULT_SERVER);
  const [studentId, setStudentId] = useState('');
  const [password, setPassword] = useState('');
  const [user, setUser] = useState(null); // { token, name, student_id }
  const [status, setStatus] = useState({ enabled: false, marked: false });
  const [message, setMessage] = useState('');
  const [busy, setBusy] = useState(false);

  async function api(path, body, token) {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 8000);
    try {
      const response = await fetch(`http://${server.trim()}/api/phone/${path}`, {
        method: body ? 'POST' : 'GET',
        headers: {
          'Content-Type': 'application/json',
          ...(token ? { Authorization: `Bearer ${token}` } : {}),
        },
        body: body ? JSON.stringify(body) : undefined,
        signal: controller.signal,
      });
      return { code: response.status, ...(await response.json()) };
    } catch {
      return { ok: false, error: "Cannot reach the server. Join the teacher's hotspot." };
    } finally {
      clearTimeout(timer);
    }
  }

  // While logged in, check every 3 seconds whether the teacher has enabled us.
  useEffect(() => {
    if (!user) return;
    let active = true;
    const check = async () => {
      const r = await api('status', null, user.token);
      if (!active) return;
      if (r.ok) setStatus(r);
      else if (r.code === 401) logout(r.error);
    };
    check();
    const id = setInterval(check, 3000);
    return () => {
      active = false;
      clearInterval(id);
    };
  }, [user]);

  function logout(text = '') {
    setUser(null);
    setStatus({ enabled: false, marked: false });
    setMessage(text);
  }

  async function login() {
    setBusy(true);
    setMessage('');
    const r = await api('login', { student_id: studentId, password });
    if (r.ok) {
      setUser(r);
      setPassword('');
    } else setMessage(r.error);
    setBusy(false);
  }

  async function mark() {
    setBusy(true);
    setMessage('');
    try {
      const ready =
        (await LocalAuthentication.hasHardwareAsync()) &&
        (await LocalAuthentication.isEnrolledAsync());
      if (!ready) {
        setMessage("Add a fingerprint in your phone's settings first.");
        return;
      }
      const result = await LocalAuthentication.authenticateAsync({
        promptMessage: 'Mark your attendance',
        cancelLabel: 'Cancel',
        disableDeviceFallback: true, // no PIN or pattern
        biometricsSecurityLevel: 'strong',
      });
      if (!result.success) {
        setMessage('Fingerprint not confirmed.');
        return;
      }
      const r = await api('mark', { student_id: user.student_id, verified: true }, user.token);
      setMessage(r.ok ? r.message : r.error);
      if (r.ok) setStatus({ enabled: false, marked: true });
    } finally {
      setBusy(false);
    }
  }

  const button = (label, onPress, disabled) => (
    <TouchableOpacity
      style={[styles.button, (disabled || busy) && styles.off]}
      onPress={onPress}
      disabled={disabled || busy}>
      <Text style={styles.buttonText}>{label}</Text>
    </TouchableOpacity>
  );

  return (
    <ScrollView contentContainerStyle={styles.page} keyboardShouldPersistTaps="handled">
      <Text style={styles.title}>Attendance</Text>
      {!user ? (
        <>
          <TextInput style={styles.input} value={server} onChangeText={setServer}
            placeholder="Server address" autoCapitalize="none" autoCorrect={false} />
          <TextInput style={styles.input} value={studentId} onChangeText={setStudentId}
            placeholder="Student ID" autoCapitalize="characters" autoCorrect={false} />
          <TextInput style={styles.input} value={password} onChangeText={setPassword}
            placeholder="Password" secureTextEntry />
          {button('Log in', login, !studentId || !password)}
        </>
      ) : (
        <>
          <Text style={styles.text}>{user.name} ({user.student_id})</Text>
          <Text style={styles.text}>
            {status.marked
              ? 'You are marked present today.'
              : status.enabled
                ? 'Mark your attendance now.'
                : 'Waiting for the teacher to enable fingerprint.'}
          </Text>
          {button('Use fingerprint', mark, !status.enabled || status.marked)}
          {button('Log out', () => logout(), false)}
        </>
      )}
      <Text style={styles.text}>{message}</Text>
    </ScrollView>
  );
}

const styles = StyleSheet.create({
  page: { flexGrow: 1, justifyContent: 'center', padding: 24, gap: 14, backgroundColor: '#fff' },
  title: { fontSize: 28, fontWeight: '700', textAlign: 'center' },
  text: { fontSize: 16, textAlign: 'center', color: '#222' },
  input: { borderWidth: 1, borderColor: '#bbb', borderRadius: 8, padding: 12, fontSize: 16, color: '#000' },
  button: { backgroundColor: '#4f46e5', borderRadius: 8, padding: 14, alignItems: 'center' },
  off: { opacity: 0.4 },
  buttonText: { color: '#fff', fontSize: 16, fontWeight: '600' },
});
