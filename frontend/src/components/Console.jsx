import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import {
  ArrowLeft, AudioLines, Check, Cpu, FastForward, FileAudio, Hand, Headphones, Info,
  Library, ListChecks, ListMusic, Loader2, MessageSquareText, Mic, MicOff,
  Pause, Pencil, Play, Repeat2, RotateCcw, Settings, Shield, SkipForward,
  Square, Wand2, X,
} from 'lucide-react'
import { Brand } from './Brand'
import SettingsSheet from './SettingsSheet'
import ScriptEditorModal from './ScriptEditorModal'
import SummaryModal from './SummaryModal'
import TranscriptWorkbench from './TranscriptWorkbench'
import { api, wsUrl } from '../lib/api'
import { AudioCapture } from '../lib/audio'
import { whisperPlayer } from '../lib/player'
import { clamp, cx, fmtClock, fmtDuration, fmtMs, fmtSeconds, progressText } from '../lib/format'

const DEFAULT_CONFIG = {
  threshold: 2.0,
  llm_mode: 'auto',
  voice: 'xiaoya',
  speed: 0,
  whisper_enabled: true,
  repeat_limit: 2,
  speaker_enabled: true,
  speaker_threshold: 0.36,
}

// 旧版 Windows SAPI 音色 id：读取到旧缓存时迁移到新的神经语音
const LEGACY_VOICES = new Set(['huihui', 'kangkang', 'yaoyao'])

function pickServerConfig(c) {
  return {
    threshold: Number(c.threshold) || 2.0,
    llm_mode: c.llm_mode || 'auto',
    voice: c.voice || 'xiaoya',
    speed: Number(c.speed) || 0,
    whisper_enabled: !!c.whisper_enabled,
    repeat_limit: Number(c.repeat_limit) || 2,
    speaker_enabled: c.speaker_enabled !== false,
    speaker_threshold: clamp(Number(c.speaker_threshold) || 0.36, 0.2, 0.6),
  }
}

function loadConfig() {
  try {
    const raw = localStorage.getItem('ear_config')
    const obj = raw ? JSON.parse(raw) : {}
    return {
      ...DEFAULT_CONFIG,
      ...obj,
      threshold: clamp(Number(obj.threshold) || DEFAULT_CONFIG.threshold, 1.0, 2.5),
      speed: [1, 0, -1].includes(Number(obj.speed)) ? Number(obj.speed) : 0,
      voice: !obj.voice || LEGACY_VOICES.has(obj.voice) ? DEFAULT_CONFIG.voice : obj.voice,
      speaker_enabled: obj.speaker_enabled !== false,
      speaker_threshold: clamp(Number(obj.speaker_threshold) || DEFAULT_CONFIG.speaker_threshold, 0.2, 0.6),
    }
  } catch (e) {
    return { ...DEFAULT_CONFIG }
  }
}

function loadUiPrefs() {
  try {
    const raw = localStorage.getItem('ear_ui')
    const obj = raw ? JSON.parse(raw) : {}
    const pan = ['left', 'right', 'both'].includes(obj.whisperPan) ? obj.whisperPan : 'both'
    const vol = Number(obj.whisperVolume)
    return {
      autoWhisper: obj.autoWhisper !== false,
      demoMode: !!obj.demoMode,
      whisperVolume: !Number.isNaN(vol) && vol > 0 ? clamp(vol, 0.2, 1.0) : 0.85,
      whisperPan: pan,
      micDeviceId: typeof obj.micDeviceId === 'string' ? obj.micDeviceId : '',
      outputDeviceId: typeof obj.outputDeviceId === 'string' ? obj.outputDeviceId : '',
    }
  } catch (e) {
    return {
      autoWhisper: true,
      demoMode: false,
      whisperVolume: 0.85,
      whisperPan: 'both',
      micDeviceId: '',
      outputDeviceId: '',
    }
  }
}

function emptyStats(totalCues) {
  return {
    duration_seconds: 0, progress: 0, cues_completed: 0, total_cues: totalCues || 0,
    whisper_count: 0, resume_count: 0, asr_chars: 0, jump_count: 0, restart_count: 0,
    total_stalled_seconds: 0, last_response_ms: null, avg_response_ms: null,
    last_lead_ms: null, avg_lead_ms: null, last_resume_ms: null,
    fastest_resume_ms: null, avg_resume_ms: null,
  }
}

function buildInitialSession(script) {
  return {
    started: false,
    paused: false,
    holding: false,
    finished: false,
    align: {
      pos: 0, cue_index: 0, cue_offset: 0, cue_progress: 0, overall_progress: 0,
      total_chars: script.total_chars || 0,
    },
    heard: '',
    partial: '',
    last_whisper: null,
    whisper_pending: false,
    speaker: { enabled: false, status: 'disabled', enrolled: false },
    events: [],
    stats: emptyStats(script.cues ? script.cues.length : 0),
  }
}

function prependEvent(events, ev) {
  if (!ev) return events || []
  const list = events || []
  if (ev.id && list.some((x) => x.id === ev.id)) return list
  return [ev, ...list].slice(0, 40)
}

const STATUS_META = {
  idle: { text: '准备就绪', tone: 'idle' },
  speaking: { text: '正在聆听', tone: 'ok' },
  tracking: { text: '正在聆听', tone: 'ok' },
  stalling: { text: '卡顿计时中', tone: 'warn' },
  adjusting: { text: '正在识别改口 · 先不打扰', tone: 'warm' },
  thinking: { text: '正在组织提词', tone: 'warm' },
  whispering: { text: '耳语已送达', tone: 'fire' },
  paused: { text: '已暂停耳语', tone: 'idle' },
  holding: { text: '我自己停一下', tone: 'warm' },
  finished: { text: '演讲完成', tone: 'ok' },
}

function useWhisperPlayer() {
  const [state, setState] = useState({ id: null, playing: false })
  useEffect(() => whisperPlayer.subscribe(setState), [])
  return state
}

export default function Console({ script, onHome, onBackToLibrary, notify, onScriptSaved }) {
  const cues = script.cues || []
  const totalCues = cues.length

  const [health, setHealth] = useState(null)
  const [config, setConfig] = useState(loadConfig)
  const [uiPrefs, setUiPrefs] = useState(loadUiPrefs)
  const [conn, setConn] = useState('connecting')
  const [session, setSession] = useState(() => buildInitialSession(script))
  const [tick, setTick] = useState({
    status: 'idle', stall_seconds: 0, vad: false, elapsed_seconds: 0,
    hold_seconds: 0, whisper_pending: false, ready_for_prompt: false,
  })
  const [resumeInfo, setResumeInfo] = useState(null)
  const [requesting, setRequesting] = useState(false)
  const [micError, setMicError] = useState('')
  const [micLevel, setMicLevel] = useState(0)
  const [summaryOpen, setSummaryOpen] = useState(false)
  const [settingsOpen, setSettingsOpen] = useState(false)
  const [editorOpen, setEditorOpen] = useState(false)
  const [workbench, setWorkbench] = useState({ open: false, sessionId: '' })
  const [drawer, setDrawer] = useState(null)

  // Round 4：答辩会话（EarWhisper 2.0 Defense Session）
  const [defense, setDefense] = useState(() => ({
    sessionId: '', active: false, recording: false, phase: 'presentation',
    durationMs: 0, ended: false, endedInfo: null,
  }))
  const [defenseRecWanted, setDefenseRecWanted] = useState(false)
  const [defenseConsent, setDefenseConsent] = useState(false)
  const defenseRef = useRef(defense)
  const defenseRecRef = useRef(false)
  const defenseConsentRef = useRef(false)

  const playerState = useWhisperPlayer()

  const wsRef = useRef(null)
  const captureRef = useRef(null)
  const configRef = useRef(config)
  const uiPrefsRef = useRef(uiPrefs)
  const startedRef = useRef(false)
  const pausedRef = useRef(false)
  const finishedRef = useRef(false)
  const holdingRef = useRef(false)
  const sessionRef = useRef(session)
  const onMessageRef = useRef(null)

  useEffect(() => { configRef.current = config }, [config])
  useEffect(() => { defenseRef.current = defense }, [defense])
  useEffect(() => { defenseRecRef.current = defenseRecWanted }, [defenseRecWanted])
  useEffect(() => { defenseConsentRef.current = defenseConsent }, [defenseConsent])

  // 播放生命周期上报：player.js 事件 → WS play_started/done/cancelled/error
  useEffect(() => {
    whisperPlayer.setPlayEventReporter((kind, whisperId) => {
      const ws = wsRef.current
      if (ws && ws.readyState === WebSocket.OPEN) {
        try { ws.send(JSON.stringify({ type: kind, whisper_id: whisperId })) } catch (e) { /* ignore */ }
      }
    })
    return () => whisperPlayer.setPlayEventReporter(null)
  }, [])
  useEffect(() => {
    uiPrefsRef.current = uiPrefs
    whisperPlayer.setOutputOptions({
      volume: uiPrefs.whisperVolume,
      pan: uiPrefs.whisperPan,
      sinkId: uiPrefs.outputDeviceId,
    })
  }, [uiPrefs])
  useEffect(() => { sessionRef.current = session }, [session])

  const sendWs = useCallback((payload) => {
    const ws = wsRef.current
    if (!ws || ws.readyState !== WebSocket.OPEN) return false
    try {
      ws.send(JSON.stringify(payload))
      return true
    } catch (e) {
      return false
    }
  }, [])

  const stopCapture = useCallback(() => {
    if (captureRef.current) {
      try { captureRef.current.stop() } catch (e) { /* ignore */ }
      captureRef.current = null
    }
    setMicLevel(0)
  }, [])

  const updateConfig = useCallback((patch) => {
    setConfig((prev) => {
      const next = { ...prev, ...patch }
      configRef.current = next
      try { localStorage.setItem('ear_config', JSON.stringify(next)) } catch (e) { /* ignore */ }
      sendWs({ type: 'config', config: pickServerConfig(next) })
      return next
    })
  }, [sendWs])

  const updateUiPrefs = useCallback((patch) => {
    setUiPrefs((prev) => {
      const next = { ...prev, ...patch }
      uiPrefsRef.current = next
      try { localStorage.setItem('ear_ui', JSON.stringify(next)) } catch (e) { /* ignore */ }
      return next
    })
  }, [])

  const applyState = useCallback((s) => {
    startedRef.current = !!s.started
    pausedRef.current = !!s.paused
    finishedRef.current = !!s.finished
    holdingRef.current = !!s.holding
    setSession((prev) => ({
      ...prev,
      started: !!s.started,
      paused: !!s.paused,
      holding: !!s.holding,
      finished: !!s.finished,
      align: s.align || prev.align,
      heard: s.heard || '',
      partial: s.partial || '',
      last_whisper: s.last_whisper || null,
      whisper_pending: !!s.whisper_pending,
      speaker: s.speaker || prev.speaker,
      events: Array.isArray(s.events) ? s.events : prev.events,
      stats: s.stats || prev.stats,
    }))
    if (s.finished && s.started) {
      whisperPlayer.stop()
    }
    if (!s.last_whisper) setResumeInfo(null)
  }, [])

  onMessageRef.current = (msg) => {
    if (!msg || !msg.type) return
    switch (msg.type) {
      case 'session_state': {
        applyState(msg)
        if (typeof msg.audio_offset_ms === 'number') {
          setDefense((prev) => ({ ...prev, durationMs: msg.audio_offset_ms }))
        }
        break
      }
      case 'defense_state': {
        if (msg.ended) {
          setDefense((prev) => ({ ...prev, active: false, ended: true, endedInfo: msg }))
          notify('答辩会话已结束，录音已保存到本机', 'ok')
        } else if (msg.session_id) {
          setDefense((prev) => ({
            ...prev, sessionId: msg.session_id, active: true,
            recording: !!msg.recording_enabled,
          }))
          notify('答辩会话已开始' + (msg.recording_enabled ? '，全程录音中' : '（未开启录音）'), 'ok')
        } else if (msg.recording_enabled !== undefined) {
          setDefense((prev) => ({ ...prev, recording: !!msg.recording_enabled }))
          notify(msg.recording_enabled ? '已开启全程录音' : '已关闭全程录音', 'ok')
        }
        break
      }
      case 'phase': {
        setDefense((prev) => ({ ...prev, phase: msg.phase || prev.phase }))
        break
      }
      case 'play_state': {
        break
      }
      case 'tick': {
        setTick({
          status: msg.status || 'tracking',
          stall_seconds: msg.stall_seconds || 0,
          vad: !!msg.vad,
          elapsed_seconds: msg.elapsed_seconds || 0,
          hold_seconds: msg.hold_seconds || 0,
          whisper_pending: !!msg.whisper_pending,
          ready_for_prompt: !!msg.ready_for_prompt,
          threshold: msg.threshold,
        })
        if (msg.status === 'thinking' || msg.whisper_pending) {
          setSession((prev) => (prev.whisper_pending ? prev : { ...prev, whisper_pending: true }))
        } else {
          setSession((prev) => (!prev.whisper_pending ? prev : { ...prev, whisper_pending: false }))
        }
        break
      }
      case 'asr': {
        setSession((prev) => ({
          ...prev,
          heard: msg.heard !== undefined ? msg.heard : prev.heard,
          partial: msg.partial !== undefined ? msg.partial : '',
        }))
        break
      }
      case 'align': {
        if (msg.finished) finishedRef.current = true
        const autoJump = msg.jump === 'skip' || msg.jump === 'restart'
        if (autoJump) {
          whisperPlayer.stop()
          setResumeInfo(null)
        }
        setSession((prev) => ({
          ...prev,
          align: {
            pos: msg.pos,
            cue_index: msg.cue_index,
            cue_offset: msg.cue_offset,
            cue_progress: msg.cue_progress,
            overall_progress: msg.overall_progress,
            total_chars: prev.align.total_chars,
          },
          last_whisper: autoJump ? null : prev.last_whisper,
          finished: msg.finished ? true : prev.finished,
          events: prependEvent(prev.events, msg.event),
          stats: msg.stats || prev.stats,
        }))
        break
      }
      case 'whisper': {
        const w = {
          id: msg.id,
          trigger_cue_index: msg.trigger_cue_index,
          cue_index: msg.cue_index,
          cue_text: msg.cue_text,
          text: msg.text,
          provider: msg.provider,
          model: msg.model,
          fallback: msg.fallback,
          fallback_reason: msg.fallback_reason,
          grounded: msg.grounded,
          audio_url: msg.audio_url,
          audio_key: msg.audio_key,
          voice: msg.voice,
          speed: msg.speed,
          stall_seconds: msg.stall_seconds,
          threshold: msg.threshold,
          decision_ms: msg.decision_ms,
          is_repeat: !!msg.is_repeat,
          compute_ms: msg.compute_ms,
          llm_ms: msg.llm_ms,
          created_at: msg.created_at,
          emitted_at: msg.emitted_at,
        }
        setResumeInfo(null)
        setSession((prev) => ({
          ...prev,
          last_whisper: w,
          whisper_pending: false,
          events: prependEvent(prev.events, msg.event),
          stats: msg.stats || prev.stats,
        }))
        if (uiPrefsRef.current.autoWhisper) {
          try { whisperPlayer.play(w) } catch (e) { /* ignore */ }
        }
        break
      }
      case 'whisper_cancel': {
        setSession((prev) => ({ ...prev, whisper_pending: false }))
        if (msg.reason === 'barge') {
          notify('检测到你继续讲话，已停止耳语播放', 'ok')
        }
        // Barge-in：后端判定取消 → 前端立即停止播放（player 会上报 play_cancelled）
        if (whisperPlayer.playing) {
          try { whisperPlayer.stop() } catch (e) { /* ignore */ }
        }
        break
      }
      case 'resume': {
        whisperPlayer.stop()
        setResumeInfo({
          resumed_after_ms: msg.resumed_after_ms,
          total_stall_ms: msg.total_stall_ms,
          cue_index: msg.cue_index,
          whisper_id: msg.whisper_id,
          at: msg.at,
        })
        setSession((prev) => ({
          ...prev,
          last_whisper: null,
          whisper_pending: false,
          events: prependEvent(prev.events, msg.event),
          stats: msg.stats || prev.stats,
        }))
        break
      }
      case 'jump': {
        whisperPlayer.stop()
        setResumeInfo(null)
        const ci = clamp(msg.cue_index || 0, 0, Math.max(0, totalCues - 1))
        const c = cues[ci] || (cues[0] || { char_start: 0, char_end: 1 })
        const span = Math.max(1, c.char_end - c.char_start)
        setSession((prev) => ({
          ...prev,
          last_whisper: null,
          whisper_pending: false,
          align: {
            ...prev.align,
            pos: msg.pos,
            cue_index: ci,
            cue_offset: clamp(msg.pos - c.char_start, 0, span),
            cue_progress: clamp((msg.pos - c.char_start) / span, 0, 1),
            overall_progress: script.total_chars ? clamp(msg.pos / script.total_chars, 0, 1) : prev.align.overall_progress,
          },
          events: prependEvent(prev.events, msg.event),
          stats: msg.stats || prev.stats,
        }))
        break
      }
      case 'speaker': {
        setSession((prev) => ({
          ...prev,
          speaker: {
            ...(prev.speaker || {}),
            enrolled: msg.enrolled ?? prev.speaker?.enrolled,
            status: msg.accepted === false ? 'rejected' : 'verified',
            last_similarity: msg.similarity,
          },
          events: prependEvent(prev.events, msg.event),
          stats: msg.stats || prev.stats,
        }))
        break
      }
      case 'command': {
        if (msg.event) {
          setSession((prev) => ({
            ...prev,
            events: prependEvent(prev.events, msg.event),
            stats: msg.stats || prev.stats,
          }))
        }
        if (msg.command === 'stop') {
          pausedRef.current = true
          if (!(defenseRef.current.active && defenseRef.current.recording)) stopCapture()
          whisperPlayer.stop()
          setSession((prev) => ({ ...prev, paused: true, whisper_pending: false }))
          notify('已识别语音指令「停」，耳语已暂停', 'ok')
        } else if (msg.command === 'skip') {
          notify('已识别语音指令「跳过」', 'ok')
        } else if (msg.command === 'restart') {
          notify('已识别语音指令「重来」', 'ok')
        }
        break
      }
      case 'error': {
        notify(msg.message || '会话出现错误', 'error')
        break
      }
      default:
        break
    }
  }

  // ---------- WebSocket 连接（自动重连） ----------
  useEffect(() => {
    let disposed = false
    let retryTimer = null
    let hadOpen = false

    const connect = () => {
      if (disposed) return
      setConn('connecting')
      let ws
      try {
        ws = new WebSocket(wsUrl(script.id))
      } catch (e) {
        setConn('closed')
        retryTimer = window.setTimeout(connect, 1800)
        return
      }
      wsRef.current = ws
      ws.onopen = () => {
        if (disposed || wsRef.current !== ws) return
        setConn('open')
        if (hadOpen) notify('与本地服务的连接已恢复', 'ok')
        hadOpen = true
        try {
          ws.send(JSON.stringify({ type: 'config', config: pickServerConfig(configRef.current) }))
        } catch (e) { /* ignore */ }
      }
      ws.onmessage = (ev) => {
        if (wsRef.current !== ws || typeof ev.data !== 'string') return
        let msg
        try { msg = JSON.parse(ev.data) } catch (e) { return }
        if (onMessageRef.current) onMessageRef.current(msg)
      }
      ws.onclose = () => {
        if (wsRef.current !== ws) return
        wsRef.current = null
        setConn('closed')
        startedRef.current = false
        pausedRef.current = false
        finishedRef.current = false
        holdingRef.current = false
        stopCapture()
        whisperPlayer.stop()
        if (!disposed) {
          if (hadOpen) notify('与本地服务的连接断开，正在重连…', 'error')
          retryTimer = window.setTimeout(connect, 1600)
        }
      }
      ws.onerror = () => { /* onclose 会接手 */ }
    }

    connect()
    const pingTimer = window.setInterval(() => {
      const ws = wsRef.current
      if (ws && ws.readyState === WebSocket.OPEN) {
        try { ws.send(JSON.stringify({ type: 'ping' })) } catch (e) { /* ignore */ }
      }
    }, 20000)

    return () => {
      disposed = true
      window.clearTimeout(retryTimer)
      window.clearInterval(pingTimer)
      const ws = wsRef.current
      wsRef.current = null
      if (ws) {
        try {
          ws.onopen = null
          ws.onmessage = null
          ws.onclose = null
          ws.onerror = null
          ws.close()
        } catch (e) { /* ignore */ }
      }
    }
  }, [script.id, notify, stopCapture])

  // 卸载时释放麦克风与播放
  useEffect(() => () => {
    stopCapture()
    whisperPlayer.stop()
  }, [stopCapture])

  // 健康状态 + 模型状态轮询
  useEffect(() => {
    let alive = true
    const load = async () => {
      try {
        const h = await api.health()
        if (alive) setHealth(h)
      } catch (e) { /* 服务未就绪时静默 */ }
    }
    load()
    const timer = window.setInterval(load, 15000)
    return () => { alive = false; window.clearInterval(timer) }
  }, [])

  // 暂停耳语时收好播放；若答辩录音正在进行，必须保持同一麦克风采集流连续，不能 stopCapture
  useEffect(() => {
    if (!session.paused) return
    whisperPlayer.stop()
    if (!(defense.active && defense.recording)) {
      stopCapture()
      setMicLevel(0)
    }
  }, [session.paused, defense.active, defense.recording, stopCapture])

  useEffect(() => {
    if (session.finished && session.started) {
      // 提词稿读完不应打断进行中的答辩全程录音；只有未开启答辩录音时才停采集
      if (!(defenseRef.current.active && defenseRef.current.recording)) {
        stopCapture()
      }
      whisperPlayer.stop()
      setSummaryOpen(true)
    }
  }, [session.finished, session.started, stopCapture])

  // ---------- 音频块发送 ----------
  const handleChunk = useCallback((seq, buf) => {
    const ws = wsRef.current
    if (!ws || ws.readyState !== WebSocket.OPEN) return
    if (!startedRef.current) return
    // 答辩录音进行中：即使提词稿已读完（finished）也继续上送音频，直到结束答辩
    if (finishedRef.current && !(defenseRef.current.active && defenseRef.current.recording)) return
    // 答辩会话进行中：即使暂停耳返也继续上送音频（全程录音不中断）
    if (pausedRef.current && !defenseRef.current.active) return
    if (uiPrefsRef.current.demoMode) return
    try {
      // 帧协议：4 字节大端序号 + PCM16（服务端据此检测缺帧/重复帧）
      const pcm = new Uint8Array(buf)
      const frame = new ArrayBuffer(4 + pcm.byteLength)
      const view = new DataView(frame)
      view.setUint32(0, seq, false)
      new Uint8Array(frame, 4).set(pcm)
      ws.send(frame)
    } catch (e) { /* ignore */ }
  }, [])

  // ---------- 控制动作 ----------
  const startSession = useCallback(async () => {
    setMicError('')
    setSummaryOpen(false)
    setResumeInfo(null)
    whisperPlayer.stop()
    if (!wsRef.current || wsRef.current.readyState !== WebSocket.OPEN) {
      notify('本地服务还没连上，请稍等一下再试', 'error')
      return
    }
    if (uiPrefsRef.current.demoMode) {
      startedRef.current = true
      finishedRef.current = false
      pausedRef.current = false
      setSession((prev) => ({ ...prev, started: true, finished: false, paused: false, holding: false }))
      sendWs({ type: 'start', config: pickServerConfig(configRef.current) })
      return
    }
    setRequesting(true)
    try {
      const stream = await AudioCapture.requestStream(uiPrefsRef.current.micDeviceId)
      const cap = new AudioCapture({
        onChunk: handleChunk,
        onLevel: (lv) => setMicLevel(lv),
      })
      await cap.start(stream)
      captureRef.current = cap
      if (!sendWs({ type: 'start', config: pickServerConfig(configRef.current) })) {
        stopCapture()
        throw new Error('与本地服务的连接已断开，请稍后重试')
      }
    } catch (err) {
      stopCapture()
      const m = (err && err.message) || '无法访问麦克风'
      setMicError(m)
      notify(`麦克风没有打开：${m}`, 'error')
    } finally {
      setRequesting(false)
    }
  }, [handleChunk, notify, sendWs, stopCapture])

  const pauseSession = useCallback(() => {
    // 答辩会话录音进行中：暂停耳返但保留采集（全程录音继续，同一会话同一 WAV）
    if (!(defenseRef.current.active && defenseRef.current.recording)) stopCapture()
    whisperPlayer.stop()
    pausedRef.current = true
    sendWs({ type: 'pause' })
    setSession((prev) => ({ ...prev, paused: true, whisper_pending: false }))
  }, [sendWs, stopCapture])

  const resumeSession = useCallback(async () => {
    setMicError('')
    setResumeInfo(null)
    if (!wsRef.current || wsRef.current.readyState !== WebSocket.OPEN) {
      notify('本地服务还没连上，请稍等', 'error')
      return
    }
    pausedRef.current = false
    setSession((prev) => ({ ...prev, paused: false }))
    sendWs({ type: 'resume' })
    if (uiPrefsRef.current.demoMode) return
    if (captureRef.current && defenseRef.current.active && defenseRef.current.recording) {
      // 答辩会话录音继续期间复用现有采集流，避免重复申请麦克风或截断同一 WAV
      return
    }
    setRequesting(true)
    try {
      const stream = await AudioCapture.requestStream(uiPrefsRef.current.micDeviceId)
      const cap = new AudioCapture({
        onChunk: handleChunk,
        onLevel: (lv) => setMicLevel(lv),
      })
      await cap.start(stream)
      captureRef.current = cap
    } catch (err) {
      stopCapture()
      const m = (err && err.message) || '无法访问麦克风'
      setMicError(m)
      pausedRef.current = true
      sendWs({ type: 'pause' })
      setSession((prev) => ({ ...prev, paused: true }))
      notify(`麦克风没有打开：${m}`, 'error')
    } finally {
      setRequesting(false)
    }
  }, [handleChunk, notify, sendWs, stopCapture])

  const finishSession = useCallback(() => {
    // 仅为结束提词；答辩录音仍在进行时保持同一麦克风采集流，避免“结束提词”造成录音中断
    if (!(defenseRef.current.active && defenseRef.current.recording)) stopCapture()
    whisperPlayer.stop()
    sendWs({ type: 'stop' })
  }, [sendWs, stopCapture])

  const toggleHold = useCallback(() => {
    const next = !holdingRef.current
    holdingRef.current = next
    if (next) whisperPlayer.stop()
    sendWs({ type: 'hold', on: next })
    setSession((prev) => ({ ...prev, holding: next }))
  }, [sendWs])

  const skipCue = useCallback(() => {
    whisperPlayer.stop()
    setResumeInfo(null)
    sendWs({ type: 'skip' })
  }, [sendWs])

  const restartCue = useCallback(() => {
    whisperPlayer.stop()
    setResumeInfo(null)
    sendWs({ type: 'restart' })
  }, [sendWs])

  const seekCue = useCallback((index) => {
    whisperPlayer.stop()
    setResumeInfo(null)
    sendWs({ type: 'seek', cue: index })
  }, [sendWs])

  const replayWhisper = useCallback(() => {
    const w = sessionRef.current.last_whisper
    if (w) whisperPlayer.play(w, { manual: true })
  }, [])

  const handleUseDemo = useCallback(() => {
    updateUiPrefs({ demoMode: true })
    setMicError('')
    notify('已切到演示模式：点「开始提词」不需要麦克风', 'ok')
  }, [notify, updateUiPrefs])

  // ---------- 演示注入 ----------
  const sendSim = useCallback((text, settle = true) => {
    if (!text) return
    const ok = sendWs({ type: 'sim', text, final: true, settle })
    if (!ok) notify('本地服务还没连上，请稍等', 'error')
  }, [notify, sendWs])

  const simSpeak = useCallback(() => {
    const s = sessionRef.current
    const ci = clamp(s.align.cue_index, 0, totalCues - 1)
    const c = cues[ci]
    if (!c) return
    const offset = clamp(s.align.cue_offset || 0, 0, c.norm.length)
    let rest = c.norm.slice(offset)
    if (!rest) rest = c.norm
    const chunk = rest.slice(0, Math.min(9, rest.length))
    sendSim(chunk, true)
  }, [cues, sendSim, totalCues])

  const simJump = useCallback(() => {
    const s = sessionRef.current
    const ci = clamp(s.align.cue_index, 0, totalCues - 1)
    const target = Math.min(totalCues - 1, ci + 2)
    if (target <= ci) {
      notify('已经在最后一句了，可以点「重来」或「讲一句」收尾', 'info')
      return
    }
    const c = cues[target]
    let text = c.norm || ''
    if (text.length < 14 && cues[target + 1]) text += cues[target + 1].norm.slice(0, 10)
    sendSim(text, true)
  }, [cues, notify, sendSim, totalCues])

  const simParaphrase = useCallback(() => {
    const s = sessionRef.current
    const ci = clamp(s.align.cue_index, 0, totalCues - 1)
    const c = cues[ci]
    if (!c) return
    let alt
    if (ci <= 1) alt = '今天我汇报的内容是深度学习驱动的智能耳返提词系统'
    else if (ci === 2) alt = '我先给大家还原一个画面汇报到一半突然大脑一片空白'
    else {
      const norm = c.norm || ''
      alt = norm.length > 8 ? `其实${norm.slice(2)}` : norm
    }
    sendSim(alt, true)
  }, [cues, sendSim, totalCues])

  const simVoice = useCallback((word) => {
    sendSim(word, true)
  }, [sendSim])

  const refreshHealth = useCallback(async () => {
    try {
      const h = await api.health()
      setHealth(h)
      return h
    } catch (e) {
      return null
    }
  }, [])

  const refreshLlm = useCallback(async () => {
    await api.refreshLlm()
    await refreshHealth()
  }, [refreshHealth])

  const resetSpeaker = useCallback((useSavedProfile = true) => {
    sendWs({ type: 'speaker_reset', use_saved_profile: useSavedProfile })
  }, [sendWs])

  // ---------- 答辩会话（Round 4：EarWhisper 2.0 Defense Session） ----------
  const startDefense = useCallback(() => {
    if (defenseRef.current.active) return
    if (uiPrefsRef.current.demoMode) {
      notify('演示模式下无法开始答辩录音，请先关闭演示模式', 'error')
      return
    }
    const rec = defenseRecRef.current && defenseConsentRef.current
    sendWs({ type: 'defense_session', action: 'start',
             recording_enabled: rec, consent_ok: rec, title: script.title })
  }, [notify, sendWs, script.title])

  const endDefense = useCallback(() => {
    // 先送出尾部不足 20ms 的缓存帧，再发送 end 握手：WebSocket 同一连接内保持“尾帧在前、end 在后”
    const cap = captureRef.current
    if (cap) {
      try { cap.flush() } catch (e) { /* ignore */ }
    }
    sendWs({ type: 'defense_session', action: 'end' })
    if (cap) {
      try { cap.stop() } catch (e) { /* ignore */ }
      captureRef.current = null
      setMicLevel(0)
    }
    whisperPlayer.stop()
  }, [sendWs])

  const switchPhase = useCallback((phase) => {
    sendWs({ type: 'phase', phase })
  }, [sendWs])

  const toggleRecording = useCallback(async () => {
    const next = !defenseRef.current.recording
    sendWs({ type: 'recording_toggle', enabled: next })
    if (!next && pausedRef.current) {
      // 暂停期间关闭录音：界面显示未录音时同步停采集，保持一致
      stopCapture()
      return
    }
    if (next && defenseRef.current.active && pausedRef.current && !captureRef.current && !uiPrefsRef.current.demoMode) {
      // 暂停期间重新开启录音：恢复同一答辩会话的麦克风采集（服务端 recorder 重新接收后续帧）
      try {
        const stream = await AudioCapture.requestStream(uiPrefsRef.current.micDeviceId)
        const cap = new AudioCapture({ onChunk: handleChunk, onLevel: (lv) => setMicLevel(lv) })
        await cap.start(stream)
        captureRef.current = cap
      } catch (err) {
        const m = (err && err.message) || '无法访问麦克风'
        setMicError(m)
        notify(`录音采集没有恢复：${m}`, 'error')
      }
    }
  }, [handleChunk, notify, sendWs, stopCapture])

  // ---------- 派生状态 ----------
  const align = session.align || { pos: 0, cue_index: 0, cue_offset: 0, overall_progress: 0 }
  const cueIndex = clamp(align.cue_index || 0, 0, Math.max(0, totalCues - 1))
  const cue = cues[cueIndex] || { index: 0, text: '', norm: '', char_start: 0, char_end: 1 }
  const prevCue = cues[cueIndex - 1] || null
  const nextCue = cues[cueIndex + 1] || null
  const consumedNorm = clamp(align.cue_offset || 0, 0, cue.norm ? cue.norm.length : 0)

  let status = 'idle'
  if (session.started) {
    if (session.finished) status = 'finished'
    else if (session.paused) status = 'paused'
    else if (session.holding) status = 'holding'
    else if (tick.status && !['idle', 'finished', 'paused', 'holding'].includes(tick.status)) status = tick.status
    else if (session.whisper_pending) status = 'thinking'
    else status = 'tracking'
  }

  let statusMeta = STATUS_META[status] || STATUS_META.idle
  if (requesting) statusMeta = { text: '正在开启麦克风…', tone: 'warm' }
  else if (conn === 'connecting') statusMeta = { text: '正在连接本地服务…', tone: 'warm' }
  else if (conn === 'closed') statusMeta = { text: '连接已断开，正在重连…', tone: 'warn' }
  else if (status === 'idle' && uiPrefs.demoMode) statusMeta = { text: '演示模式 · 准备就绪', tone: 'idle' }

  const threshold = Number(config.threshold) || 2.0
  const active = session.started && !session.paused && !session.finished
  const rawStall = active && !session.holding ? (tick.stall_seconds || 0) : 0
  const elapsed = session.finished
    ? (session.stats.duration_seconds || tick.elapsed_seconds || 0)
    : (tick.elapsed_seconds || 0)

  const llmInfo = health && health.models && health.models.llm
  const ollama = (llmInfo && llmInfo.ollama) || {}
  const modelChip = config.llm_mode === 'script'
    ? { text: '原句直提', ok: true }
    : (ollama.available
      ? { text: `本地 ${ollama.model || 'qwen'}${ollama.warming ? ' · 预热中' : ''}`, ok: true }
      : { text: '原句兜底', ok: false })

  // ---------- 面板 ----------
  const leftPanel = (
    <CueList
      script={script}
      cueIndex={cueIndex}
      pos={align.pos || 0}
      overall={align.overall_progress || 0}
      interactive={session.started && !session.finished}
      onSeek={(i) => { seekCue(i); setDrawer(null) }}
    />
  )

  const rightPanel = (
    <div className="right-stack">
      <WhisperCard
        session={session}
        status={status}
        threshold={threshold}
        resumeInfo={resumeInfo}
        playerState={playerState}
        onReplay={replayWhisper}
      />

      <div className="mini-stats">
        <div className="mini-stat">
          <span>讲述时长</span>
          <b>{fmtClockDuration(elapsed)}</b>
        </div>
        <div className="mini-stat">
          <span>识别字数</span>
          <b>{session.stats.asr_chars || 0}<em>字</em></b>
        </div>
        <div className="mini-stat">
          <span>耳语次数</span>
          <b className={cx((session.stats.whisper_count || 0) > 0 && 'is-fire')}>{session.stats.whisper_count || 0}<em>次</em></b>
        </div>
      </div>

      <HeardCard
        heard={session.heard}
        partial={session.partial}
        micLevel={micLevel}
        demoMode={uiPrefs.demoMode}
        started={session.started}
        paused={session.paused || session.finished}
      />

      <EventsCard events={session.events} />
    </div>
  )

  return (
    <div className="console">
      <header className="console-top">
        <div className="top-left">
          <Brand size={30} compact onClick={onHome} />
          <span className="top-divider" />
          <div className="top-title">
            <h1 title={script.title}>{script.title}</h1>
            <span className="top-sub">
              <i className="top-scene">{script.scene}</i>
              <span>{totalCues} 句</span>
              <span>约 {fmtDuration(script.estimated_seconds || 0)}</span>
            </span>
          </div>
          <button type="button" className="icon-btn top-edit" onClick={() => setEditorOpen(true)} title="编辑稿件" aria-label="编辑稿件">
            <Pencil size={15} />
          </button>
        </div>

        <div className="top-right">
          <span className={cx('top-status', `tone-${statusMeta.tone}`)}>
            <i /> {statusMeta.text}
          </span>
          <span className={cx('top-model', !modelChip.ok && 'is-fallback')} title="当前提词大脑">
            <Cpu size={13} /> {modelChip.text}
          </span>
          <span className="top-offline"><i /> 本地离线</span>
          <button type="button" className="icon-btn top-mobile-btn top-mobile-cues" onClick={() => setDrawer('cues')} aria-label="打开提词稿">
            <ListMusic size={18} />
          </button>
          <button type="button" className="icon-btn top-mobile-btn top-mobile-ear" onClick={() => setDrawer('ear')} aria-label="打开耳返提示">
            <Headphones size={18} />
          </button>
          <button type="button" className="icon-btn" onClick={() => setSettingsOpen(true)} title="设置" aria-label="设置">
            <Settings size={18} />
          </button>
          <button type="button" className="btn btn-sm btn-ghost top-library" onClick={() => setWorkbench({ open: true, sessionId: defense.sessionId || '' })} title="答辩记录、回听与离线转写工作台">
            <FileAudio size={15} /> 答辩记录
          </button>
          <button type="button" className="btn btn-sm btn-ghost top-library" onClick={onBackToLibrary} title="返回稿本库">
            <Library size={15} /> 稿本库
          </button>
        </div>
      </header>

      <main className="console-main">
        <div className="col-left">{leftPanel}</div>

        <section className="col-center">
          <StageCard
            script={script}
            session={session}
            cue={cue}
            prevCue={prevCue}
            nextCue={nextCue}
            cueIndex={cueIndex}
            consumedNorm={consumedNorm}
            totalCues={totalCues}
            status={status}
            demoMode={uiPrefs.demoMode}
            micError={micError}
            onRetryMic={startSession}
            onUseDemo={handleUseDemo}
            onStart={() => startSession()}
            requesting={requesting}
          />

          {uiPrefs.demoMode ? (
            <DemoStrip
              active={active}
              cueIndex={cueIndex}
              totalCues={totalCues}
              onSpeak={simSpeak}
              onJump={simJump}
              onParaphrase={simParaphrase}
              onVoice={simVoice}
            />
          ) : null}

          <ControlDock
            session={session}
            config={config}
            updateConfig={updateConfig}
            stall={rawStall}
            status={status}
            requesting={requesting}
            conn={conn}
            onStart={() => startSession()}
            onPause={pauseSession}
            onResume={resumeSession}
            onStop={finishSession}
            onHold={toggleHold}
            onSkip={skipCue}
            onRestart={restartCue}
          />

          <DefenseBar
            defense={defense}
            demoMode={uiPrefs.demoMode}
            recWanted={defenseRecWanted}
            consent={defenseConsent}
            onRecChange={(e) => setDefenseRecWanted(e.target.checked)}
            onConsentChange={(e) => setDefenseConsent(e.target.checked)}
            onStart={startDefense}
            onEnd={endDefense}
            onPhase={switchPhase}
            onToggleRec={toggleRecording}
          />
        </section>

        <div className="col-right">{rightPanel}</div>
      </main>

      {drawer ? (
        <div className="drawer-overlay" onMouseDown={(e) => { if (e.target === e.currentTarget) setDrawer(null) }}>
          <div className={cx('drawer-panel', drawer === 'cues' ? 'drawer-left' : 'drawer-right')}>
            <header className="drawer-head">
              <b>{drawer === 'cues' ? '提词稿' : '耳返提示'}</b>
              <span className="drawer-head-actions">
                {drawer === 'cues' ? (
                  <button type="button" className="icon-btn" onClick={() => { setDrawer(null); setEditorOpen(true) }} aria-label="编辑稿件" title="编辑稿件">
                    <Pencil size={16} />
                  </button>
                ) : null}
                <button type="button" className="icon-btn" onClick={() => setDrawer(null)} aria-label="关闭面板">
                  <X size={18} />
                </button>
              </span>
            </header>
            <div className="drawer-body">
              {drawer === 'cues' ? leftPanel : rightPanel}
            </div>
          </div>
        </div>
      ) : null}

      {settingsOpen ? (
        <SettingsSheet
          config={config}
          updateConfig={updateConfig}
          uiPrefs={uiPrefs}
          updateUiPrefs={updateUiPrefs}
          health={health}
          speakerState={session.speaker}
          sessionStarted={session.started && !session.finished}
          onRefreshLlm={refreshLlm}
          onRefreshHealth={refreshHealth}
          onResetSpeaker={resetSpeaker}
          notify={notify}
          onClose={() => setSettingsOpen(false)}
        />
      ) : null}

      {editorOpen ? (
        <ScriptEditorModal
          script={script}
          notify={notify}
          onClose={() => setEditorOpen(false)}
          onSaved={(newScript) => {
            setEditorOpen(false)
            onScriptSaved(newScript)
          }}
        />
      ) : null}

      {summaryOpen && session.finished && session.started ? (
        <SummaryModal
          script={script}
          stats={session.stats}
          elapsedSeconds={elapsed}
          restarting={requesting}
          onRestart={() => startSession()}
          onLibrary={onBackToLibrary}
          onOpenWorkbench={() => {
            setSummaryOpen(false)
            setWorkbench({ open: true, sessionId: defense.sessionId || '' })
          }}
          onClose={() => setSummaryOpen(false)}
        />
      ) : null}

      {defense.ended && defense.endedInfo ? (
        <DefenseEndModal
          info={defense.endedInfo}
          onClose={() => setDefense((prev) => ({ ...prev, ended: false, endedInfo: null }))}
          onOpenWorkbench={(sid) => {
            setDefense((prev) => ({ ...prev, ended: false, endedInfo: null }))
            setWorkbench({ open: true, sessionId: sid })
          }}
        />
      ) : null}

      {workbench.open ? (
        <TranscriptWorkbench
          initialSessionId={workbench.sessionId}
          onClose={() => setWorkbench({ open: false, sessionId: '' })}
          onSessionDeleted={(sid, deleteAudio) => {
            if (deleteAudio && defense.sessionId === sid) {
              setDefense((prev) => ({ ...prev, sessionId: '', active: false, recording: false }))
            }
          }}
        />
      ) : null}
    </div>
  )
}

function fmtClockDuration(seconds) {
  const s = Math.max(0, Math.round(Number(seconds) || 0))
  const m = Math.floor(s / 60)
  const r = s % 60
  return `${String(m).padStart(2, '0')}:${String(r).padStart(2, '0')}`
}

// ------------------------------------------------------------------ 答辩会话控制区（Round 4）
function DefenseBar({ defense, demoMode, recWanted, consent, onRecChange, onConsentChange,
                      onStart, onEnd, onPhase, onToggleRec }) {
  if (!defense.active) {
    return (
      <section className="defense-bar">
        <div className="defense-head">
          <Shield size={14} />
          <span>答辩会话 · EarWhisper 2.0</span>
          <span className="defense-note">录音仅保存在本机，开启前需获得现场授权</span>
        </div>
        <div className="defense-actions">
          <label className="defense-opt">
            <input type="checkbox" checked={consent} onChange={onConsentChange} />
            我已获得答辩场所录音授权
          </label>
          <label className="defense-opt">
            <input type="checkbox" checked={recWanted} disabled={!consent} onChange={onRecChange} />
            开启全程录音
          </label>
          <button type="button" className="btn btn-sm btn-dark" onClick={onStart} disabled={demoMode}
                  title={demoMode ? '演示模式下无法录音' : ''}>
            {demoMode ? '演示模式不可用' : '开始答辩'}
          </button>
        </div>
      </section>
    )
  }
  const phaseLabels = { presentation: '陈述', qa: '问答', feedback: '点评' }
  return (
    <section className="defense-bar is-active">
      <div className="defense-head">
        <Shield size={14} />
        <span className="defense-live"><i /> 答辩进行中 · {fmtClockDuration(defense.durationMs)}</span>
        <span className={cx('defense-rec', defense.recording && 'is-on')}>
          {defense.recording ? '● 录音中' : '○ 未录音'}
        </span>
      </div>
      <div className="defense-actions">
        <div className="defense-phase-group">
          {['presentation', 'qa', 'feedback'].map((p) => (
            <button key={p} type="button"
                    className={cx('defense-phase', defense.phase === p && 'is-on')}
                    onClick={() => onPhase(p)}>
              {phaseLabels[p]}
            </button>
          ))}
        </div>
        <button type="button" className="btn btn-sm btn-ghost" onClick={onToggleRec}>
          {defense.recording ? '关闭录音' : '开启录音'}
        </button>
        <button type="button" className="btn btn-sm btn-primary" onClick={onEnd}>结束答辩</button>
      </div>
    </section>
  )
}

function DefenseEndModal({ info, onClose, onOpenWorkbench }) {
  const [detail, setDetail] = useState(null)
  useEffect(() => {
    let alive = true
    if (info && info.session_id) {
      api.defenseSession(info.session_id)
        .then((d) => { if (alive) setDetail(d) })
        .catch(() => {})
    }
    return () => { alive = false }
  }, [info])
  const sid = info.session_id || ''
  const rec = info.recording_status || {}
  const segCount = detail && detail.segments ? detail.segments.length : 0
  return (
    <div className="modal-overlay">
      <section className="defense-end-card">
        <header className="defense-end-head">
          <Shield size={20} />
          <h3>答辩会话已结束</h3>
          <button type="button" className="icon-btn" onClick={onClose} aria-label="关闭">
            <X size={16} />
          </button>
        </header>
        <div className="defense-end-body">
          <div className="defense-end-row"><span>会话</span><b>{sid}</b></div>
          <div className="defense-end-row"><span>时长</span><b>{fmtClockDuration((info.duration_ms || 0) / 1000)}</b></div>
          <div className="defense-end-row">
            <span>录音</span>
            <b>{rec.status === 'completed' ? '已保存' : (rec.status || '未开启')}</b>
          </div>
          <div className="defense-end-row"><span>实时转写段</span><b>{segCount} 段</b></div>
          {rec.status === 'completed' ? (
            <a className="btn btn-sm btn-dark" href={api.defenseAudioUrl(sid)} download>
              下载录音 WAV
            </a>
          ) : null}
          <button type="button" className="btn btn-sm btn-primary" onClick={() => onOpenWorkbench && onOpenWorkbench(sid)}>
            <FileAudio size={14} /> 打开转写工作台
          </button>
          <p className="defense-end-note">
            {rec.status === 'completed' || rec.status === 'interrupted'
              ? '录音已保存在本机，可在转写工作台回听录音、进行离线转写并人工核对说话人；原始录音与转写均在本地处理。'
              : '本次会话没有可用录音（未开启录音或录音失败），因此无法进行离线转写。'}
          </p>
        </div>
      </section>
    </div>
  )
}

// ------------------------------------------------------------------ 左侧提词稿
function CueList({ script, cueIndex, pos, overall, interactive, onSeek }) {
  const scrollRef = useRef(null)
  const itemsRef = useRef({})

  useEffect(() => {
    const el = itemsRef.current[cueIndex]
    if (el && typeof el.scrollIntoView === 'function') {
      try { el.scrollIntoView({ block: 'nearest', behavior: 'smooth' }) } catch (e) { /* ignore */ }
    }
  }, [cueIndex])

  const nodes = []
  let lastPara = -1
  script.cues.forEach((c, i) => {
    if (c.paragraph !== lastPara) {
      lastPara = c.paragraph
      nodes.push(<div className="cue-para" key={`para-${c.paragraph}`}>第 {c.paragraph + 1} 段</div>)
    }
    const current = i === cueIndex
    const spoken = pos >= c.char_end || i < cueIndex
    const span = Math.max(1, c.char_end - c.char_start)
    const localProgress = current ? clamp((pos - c.char_start) / span, 0, 1) : (spoken ? 1 : 0)
    nodes.push(
      <button
        type="button"
        key={c.index}
        ref={(el) => { itemsRef.current[i] = el }}
        className={cx('cue-item', current && 'is-current', spoken && 'is-spoken')}
        onClick={() => { if (interactive) onSeek(i) }}
        disabled={!interactive}
        title={interactive ? '点击从这一句开始' : '开始提词后可点击定位'}
      >
        <span className="cue-no">{String(i + 1).padStart(2, '0')}</span>
        <span className="cue-text">{c.text}</span>
        {current ? (
          <span className="cue-mini"><i style={{ width: `${localProgress * 100}%` }} /></span>
        ) : null}
      </button>,
    )
  })

  return (
    <aside className="cue-panel">
      <header className="cue-head">
        <div>
          <span className="panel-kicker">提词稿</span>
          <h3>{script.cues.length} 句 · 按段落</h3>
        </div>
        <span className="cue-head-badge">{Math.round((overall || 0) * 100)}%</span>
      </header>
      <div className="cue-scroll" ref={scrollRef}>{nodes}</div>
      <footer className="cue-foot">
        {interactive ? '点任意一句，可直接从那里接着提' : '开始提词后，可以点句子手动定位'}
      </footer>
    </aside>
  )
}

// ------------------------------------------------------------------ 中央舞台
function StageCard({
  script, session, cue, prevCue, nextCue, cueIndex, consumedNorm, totalCues,
  status, demoMode, micError, onRetryMic, onUseDemo, onStart, requesting,
}) {
  const pct = Math.round((session.align.overall_progress || 0) * 100)

  if (session.finished && session.started) {
    return (
      <section className="stage-card stage-complete">
        <div className="stage-complete-inner">
          <div className="stage-complete-mark"><Check size={30} /></div>
          <span className="section-kicker">ALL CUES DELIVERED</span>
          <h2>讲完了，<em>掌声属于你。</em></h2>
          <p>稿子的最后一句已经讲完，耳语自动收起。</p>
          <div className="stage-complete-actions">
            <button type="button" className="btn btn-primary btn-lg" onClick={onStart} disabled={requesting}>
              {requesting ? <Loader2 size={17} className="spin" /> : <RotateCcw size={17} />} 再讲一次
            </button>
          </div>
        </div>
      </section>
    )
  }

  const items = progressText(cue, consumedNorm)
  const spans = []
  let caretPlaced = false
  items.forEach((it, i) => {
    spans.push(
      <span key={`ch-${i}`} className={cx(it.spoken && 'is-spoken', it.active && 'is-active')}>{it.ch}</span>,
    )
    if (it.active) {
      spans.push(<span key="caret" className="stage-caret" />)
      caretPlaced = true
    }
  })
  if (!caretPlaced) spans.push(<span key="caret-end" className="stage-caret is-end" />)

  const normLen = cue.norm ? cue.norm.length : 0
  const statusHint = status === 'speaking' || status === 'tracking'
    ? '正在聆听 · 没有卡顿，耳语不出声'
    : status === 'adjusting'
      ? '识别到你在换说法，先不打扰'
      : status === 'stalling'
        ? (session.holding ? '手动停顿中，不会触发耳语' : '没听到新词，正在数卡顿时长…')
        : status === 'thinking'
          ? '到阈值了，正在组织下一句'
          : status === 'whispering'
            ? '耳语已送达，等你接上'
            : status === 'holding'
              ? '你自己按了停一下，不会被提示'
              : status === 'paused'
                ? '已暂停：评委提问时可以放心聊'
                : '准备就绪'

  return (
    <section className="stage-card">
      <header className="stage-head">
        <div className="stage-head-left">
          <span className="stage-kicker">{script.scene} · 提词台 {demoMode ? '· 演示模式' : ''}</span>
          <h2 className="stage-script-title" title={script.title}>{script.title}</h2>
        </div>
        <div className="stage-head-right">
          <div className="stage-count"><b>{String(cueIndex + 1).padStart(2, '0')}</b><span>/ {totalCues} 句</span></div>
          <div className="stage-overall">
            <span>整体进度 <b>{pct}%</b></span>
            <div className="stage-overall-track"><i style={{ width: `${pct}%` }} /></div>
          </div>
        </div>
      </header>

      {micError && !demoMode ? (
        <div className="mic-error">
          <span className="mic-error-icon"><MicOff size={17} /></span>
          <div className="mic-error-copy">
            <b>麦克风没有打开</b>
            <p>{micError}。请检查浏览器地址栏的麦克风权限，或先用演示模式体验完整链路。</p>
          </div>
          <div className="mic-error-actions">
            <button type="button" className="btn btn-sm btn-ghost" onClick={onRetryMic}>重试麦克风</button>
            <button type="button" className="btn btn-sm btn-dark" onClick={onUseDemo}>用演示模式</button>
          </div>
        </div>
      ) : null}

      <div className="stage-body">
        <div className={cx('stage-prev', !prevCue && 'is-empty')}>
          <span className="stage-label">上一句</span>
          <p>{prevCue ? prevCue.text : '这是开场第一句，从你开口的那刻开始跟读。'}</p>
        </div>

        <div className="stage-cur">
          <span className="stage-label strong">
            <i className="stage-label-dot" /> 正在跟读
            <span className="stage-label-count">已讲 {consumedNorm} / {normLen} 字</span>
          </span>
          <p className="stage-cur-text">{spans}</p>
        </div>

        <div className="stage-next">
          <span className="stage-label">
            {nextCue ? '下一句 · 只有卡壳时才会从耳机里提醒' : '最后一句 · 讲完就结束本场'}
          </span>
          <p>{nextCue ? nextCue.text : '讲完当前这句，本次提词就完成了。'}</p>
        </div>
      </div>

      <footer className="stage-foot">
        <span className={cx('stage-live-hint', (status === 'speaking' || status === 'tracking') && 'is-on')}>
          <i /> {statusHint}
        </span>
        {!session.started ? (
          <span className="stage-foot-tip">戴好耳机，点「开始提词」；不用盯着屏幕，正常讲就好。</span>
        ) : (
          <span className="stage-foot-tip">听到新词就继续跟读；超过阈值没匹配到，耳朵里才会轻轻补一句</span>
        )}
      </footer>
    </section>
  )
}

// ------------------------------------------------------------------ 演示注入条
function DemoStrip({ active, cueIndex, totalCues, onSpeak, onJump, onParaphrase, onVoice }) {
  return (
    <section className="demo-strip">
      <div className="demo-strip-head">
        <span className="demo-badge"><Wand2 size={13} /> 演示注入</span>
        <span className="demo-hint">
          {active
            ? `当前第 ${cueIndex + 1} / ${totalCues} 句 · 点一下模拟你说出的内容，然后停住等耳语`
            : '先点下方「开始提词」——演示模式不占用麦克风'}
        </span>
      </div>
      <div className="demo-actions">
        <button type="button" className="demo-btn demo-btn-main" onClick={onSpeak} disabled={!active}>
          <MessageSquareText size={14} /> 讲一句
        </button>
        <button type="button" className="demo-btn" onClick={onJump} disabled={!active || totalCues <= 1}>
          <FastForward size={14} /> 跳稿
        </button>
        <button type="button" className="demo-btn" onClick={onParaphrase} disabled={!active}>
          <Repeat2 size={14} /> 改口
        </button>
        <span className="demo-sep" />
        <span className="demo-voice-label">语音指令</span>
        <span className="demo-voice-group">
          <button type="button" className="demo-chip" onClick={() => onVoice('跳过')} disabled={!active}>「跳过」</button>
          <button type="button" className="demo-chip" onClick={() => onVoice('重来')} disabled={!active}>「重来」</button>
          <button type="button" className="demo-chip" onClick={() => onVoice('停')} disabled={!active}>「停」</button>
        </span>
      </div>
    </section>
  )
}

// ------------------------------------------------------------------ 右侧耳返卡
function WhisperCard({ session, status, threshold, resumeInfo, playerState, onReplay }) {
  const last = session.last_whisper
  const thinking = !last && !resumeInfo && (session.whisper_pending || status === 'thinking')
  let mode = 'idle'
  if (session.finished && session.started) mode = 'finished'
  else if (session.paused && session.started) mode = 'paused'
  else if (session.holding && session.started) mode = 'holding'
  else if (last) mode = 'whisper'
  else if (resumeInfo) mode = 'resumed'
  else if (thinking) mode = 'thinking'
  else if (session.started) mode = 'listening'

  const modeLabel = {
    idle: '待机', finished: '已完成', paused: '已暂停', holding: '手动停一下',
    whisper: '已送达', resumed: '已接回', thinking: '思考中', listening: '闭麦监听',
  }[mode]

  const playing = !!(playerState && playerState.playing && last && playerState.id === last.id)

  let sourceLabel = '原稿原句直提'
  if (last) {
    if (last.provider === 'llm') sourceLabel = `Qwen 智能提句${last.model ? ` · ${last.model}` : ''}`
    else if (last.provider === 'script-fallback') sourceLabel = '原句兜底'
    else if (last.provider === 'script') sourceLabel = '原稿原句直提'
    else sourceLabel = last.provider || '原稿原句直提'
  }

  return (
    <section className={cx('whisper-card', `mode-${mode}`)}>
      <header className="whisper-head">
        <span className="whisper-brand"><Headphones size={15} /> 耳返 · 耳边提示</span>
        <span className={cx('whisper-state', `mode-${mode}`)}>
          <i /> {modeLabel}
        </span>
      </header>

      {mode === 'idle' ? (
        <div className="whisper-body">
          <h3>平时闭麦，不打扰</h3>
          <p>戴上耳机，点「开始提词」正常讲。只有你停住超过 <b>{threshold.toFixed(1)} 秒</b>，这里才会轻轻提醒下一句。</p>
        </div>
      ) : null}

      {mode === 'listening' ? (
        <div className="whisper-body">
          <h3>正在听你说…</h3>
          <p>讲到哪，跟到哪。没有卡顿，耳朵里就是安静的。当前阈值 <b>{threshold.toFixed(1)} 秒</b>。</p>
        </div>
      ) : null}

      {mode === 'thinking' ? (
        <div className="whisper-body">
          <h3>正在组织下一句<span className="whisper-dots"><i /><i /><i /></span></h3>
          <p>从原稿截取紧接其后的文字，并合成耳语音频。通常不到 1 秒。</p>
        </div>
      ) : null}

      {mode === 'whisper' && last ? (
        <div className="whisper-body whisper-live">
          <span className="whisper-eyebrow">{last.is_repeat ? '耳机里再次轻轻传来' : '耳机里轻轻传来'}</span>
          <p className="whisper-text">“{last.text}”</p>
          <div className="whisper-tags">
            <span className="whisper-source">{sourceLabel}</span>
            <span className="whisper-metrics">
              {last.is_repeat
                ? `仍没接上 · 再提醒 ${last.decision_ms} ms`
                : `停顿 ${fmtSeconds(last.stall_seconds)}s 后开口 · 判定→出声 ${last.decision_ms} ms`}
            </span>
          </div>
          {last.fallback && last.fallback_reason ? (
            <p className="whisper-fallback"><Info size={12} /> {last.fallback_reason}</p>
          ) : null}
          <div className="whisper-actions">
            <button type="button" className={cx('whisper-replay', playing && 'is-playing')} onClick={onReplay}>
              {playing ? <AudioLines size={14} /> : <Play size={14} />}
              {playing ? '正在播放…' : '重播这一句'}
            </button>
            <span className="whisper-timing">
              {last.compute_ms != null ? `生成+合成 ${last.compute_ms} ms` : ''}
            </span>
          </div>
        </div>
      ) : null}

      {mode === 'resumed' && resumeInfo ? (
        <div className="whisper-body whisper-resumed">
          <span className="whisper-eyebrow">RESUME</span>
          <h3>已接上 · 耳语后 {fmtSeconds((resumeInfo.resumed_after_ms || 0) / 1000)} 秒恢复讲述</h3>
          <p>你重新开口的那一刻，耳语自动收起，不抢话。</p>
          <div className="whisper-resume-meta">
            此次停顿共 {fmtSeconds((resumeInfo.total_stall_ms || 0) / 1000)} 秒 · 已继续跟读
          </div>
        </div>
      ) : null}

      {mode === 'paused' ? (
        <div className="whisper-body">
          <h3>已暂停，放心聊</h3>
          <p>评委提问或临时交流时不会提词。点「继续提词」，从刚才的位置接着讲。</p>
        </div>
      ) : null}

      {mode === 'holding' ? (
        <div className="whisper-body">
          <h3>你自己停一下</h3>
          <p>手动停顿期间不会触发耳语。再次开口会自动恢复监听，不用再点按钮。</p>
        </div>
      ) : null}

      {mode === 'finished' ? (
        <div className="whisper-body">
          <h3>耳语已收起</h3>
          <p>本次演讲完成。可以点「再讲一次」再来一遍，或者回稿本库换一篇稿子。</p>
        </div>
      ) : null}

      <div className="whisper-wave" aria-hidden="true">
        {Array.from({ length: 34 }).map((_, i) => (
          <i key={i} style={{ height: `${5 + ((i * 37) % 17)}px`, animationDelay: `${(i % 8) * 0.11}s` }} />
        ))}
      </div>
    </section>
  )
}

// ------------------------------------------------------------------ 实时听到
function HeardCard({ heard, partial, micLevel, demoMode, started, paused }) {
  const active = started && !paused
  const hasText = !!(heard || partial)
  return (
    <section className="side-card heard-card">
      <header className="side-head">
        <span className="side-title"><AudioLines size={14} /> 实时听到</span>
        <div className="mic-meter" title="麦克风输入电平">
          {Array.from({ length: 8 }).map((_, i) => (
            <i key={i} className={cx(micLevel > (i + 0.5) / 8 && 'is-on')} />
          ))}
        </div>
      </header>
      <div className="heard-body">
        {hasText ? (
          <p>
            <span className="heard-final">{heard || ''}</span>
            <span className="heard-partial">{partial || ''}</span>
            <span className="heard-caret" />
          </p>
        ) : (
          <p className="heard-empty">
            {demoMode
              ? (active ? '演示模式：点下方「讲一句 / 跳稿 / 改口」，模拟你说出的内容。' : '演示模式已开启，开始提词后用「演示注入」模拟讲述。')
              : (active ? '开口说第一句，识别到的文字会实时出现在这里…' : '开始提词后，这里会实时显示识别到的内容。')}
          </p>
        )}
      </div>
      <footer className="heard-foot">
        {demoMode ? 'DEMO · 文本模拟输入' : (active ? '浏览器麦克风 · 16kHz PCM · 流式 ASR' : '麦克风未采集')}
      </footer>
    </section>
  )
}

// ------------------------------------------------------------------ 现场动态
function EventsCard({ events }) {
  const list = Array.isArray(events) ? events : []
  const toneOf = (kind) => {
    if (kind === 'whisper') return 'fire'
    if (kind === 'resume' || kind === 'finish' || kind === 'unhold') return 'ok'
    if (kind === 'skip' || kind === 'restart' || kind === 'seek' || kind === 'command' || kind === 'hold') return 'warm'
    return 'gray'
  }
  return (
    <section className="side-card events-card">
      <header className="side-head">
        <span className="side-title"><ListChecks size={14} /> 现场动态</span>
        <span className="side-count">{list.length}</span>
      </header>
      <div className="events-scroll">
        {list.length === 0 ? (
          <p className="events-empty">开始后，耳语、恢复、跳稿和语音指令都会按时间记录在这里。</p>
        ) : list.map((ev) => (
          <div className={cx('event-row', `ev-${toneOf(ev.kind)}`)} key={ev.id || `${ev.t}-${ev.title}`}>
            <span className="event-dot" />
            <div className="event-copy">
              <b>{ev.title}</b>
              {ev.detail ? <span>{ev.detail}</span> : null}
            </div>
            <time>{fmtClock(ev.t)}</time>
          </div>
        ))}
      </div>
    </section>
  )
}

// ------------------------------------------------------------------ 底部控制坞
function ControlDock({
  session, config, updateConfig, stall, status, requesting, conn,
  onStart, onPause, onResume, onStop, onHold, onSkip, onRestart,
}) {
  const threshold = Number(config.threshold) || 2.0
  const active = session.started && !session.paused && !session.finished
  const paused = session.started && session.paused && !session.finished
  const finished = session.started && session.finished
  const connected = conn === 'open'
  const ratio = clamp(stall / threshold, 0, 1)
  const hot = ratio >= 0.98
  const warm = ratio >= 0.55 && !hot

  let primary
  if (finished) primary = { label: '再讲一次', icon: <RotateCcw size={17} />, onClick: onStart, cls: 'btn-primary' }
  else if (paused) primary = { label: requesting ? '正在开启麦克风…' : '继续提词', icon: requesting ? <Loader2 size={17} className="spin" /> : <Play size={17} />, onClick: onResume, cls: 'btn-primary' }
  else if (active) primary = { label: '暂停', icon: <Pause size={17} />, onClick: onPause, cls: 'btn-dark' }
  else primary = {
    label: requesting ? '正在开启麦克风…' : (!connected ? '连接本地服务中…' : '开始提词'),
    icon: requesting ? <Loader2 size={17} className="spin" /> : <Mic size={17} />,
    onClick: onStart,
    cls: 'btn-primary',
  }
  const primaryDisabled = requesting || !connected

  const gaugeState = !active
    ? (finished ? '本场已结束' : '待机')
    : session.holding
      ? '手动停一下'
      : hot ? '已触发耳语' : warm ? '快到了' : '闭麦监听'

  return (
    <section className="control-dock">
      <div className="dock-primary">
        <button type="button" className={cx('btn btn-lg dock-main', primary.cls)} onClick={primary.onClick} disabled={primaryDisabled}>
          {primary.icon} {primary.label}
        </button>
        {(active || paused) ? (
          <button type="button" className="btn btn-ghost dock-end" onClick={onStop} title="结束本次提词并查看总结">
            <Square size={13} /> 结束
          </button>
        ) : null}
      </div>

      <div className={cx('dock-gauge', warm && 'is-warm', hot && 'is-hot')}>
        <div className="dock-gauge-top">
          <span className="dock-gauge-label">卡顿时长</span>
          <div className="dock-stall">
            <b>{fmtSeconds(stall, 1)}</b><em>s</em>
            <span>/ {threshold.toFixed(1)}s</span>
          </div>
          <span className={cx('dock-gauge-state', hot && 'is-hot', warm && 'is-warm')}>{gaugeState}</span>
        </div>
        <div className="dock-bar">
          <i className={cx(hot && 'is-hot', warm && 'is-warm')} style={{ width: `${ratio * 100}%` }} />
        </div>
        <div className="dock-slider-row">
          <span>修正阈值</span>
          <input
            type="range"
            className="range range-orange"
            min="1.0"
            max="2.5"
            step="0.1"
            value={threshold}
            onChange={(e) => updateConfig({ threshold: Number(e.target.value) })}
            aria-label="卡顿时长阈值"
          />
          <b>{threshold.toFixed(1)}s</b>
        </div>
      </div>

      <div className="dock-tools">
        <button
          type="button"
          className={cx('dock-tool', session.holding && 'is-on')}
          onClick={onHold}
          disabled={!active}
          title="我自己停一下：手动停顿期间不会触发耳语，再次开口自动恢复"
        >
          <Hand size={16} />
          <span>{session.holding ? '已停一下' : '我自己停一下'}</span>
        </button>
        <button type="button" className="dock-tool" onClick={onSkip} disabled={!active} title="跳到下一句（也可以直接说「跳过」）">
          <SkipForward size={16} />
          <span>跳过</span>
        </button>
        <button type="button" className="dock-tool" onClick={onRestart} disabled={!active} title="回到当前句开头重讲（也可以直接说「重来」）">
          <RotateCcw size={16} />
          <span>重来</span>
        </button>
      </div>
    </section>
  )
}