import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import {
  ArrowLeft, AudioLines, BookOpen, Check, Cpu, Eye, EyeOff, FastForward, Hand, Headphones, Info,
  Keyboard, Library, ListChecks, ListMusic, Loader2, MessageSquareText, Mic, MicOff,
  Pause, Pencil, Play, Repeat2, RotateCcw, Settings, SkipForward, Square,
  Wand2, X,
} from 'lucide-react'
import { Brand } from './Brand'
import SettingsSheet from './SettingsSheet'
import ScriptEditorModal from './ScriptEditorModal'
import SummaryModal from './SummaryModal'
import DefenseMode from './DefenseMode'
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
  hint_mode: 'resume_stop',
  hint_chars: 16,
  scene_mode: 'speech',
  speaker_enabled: true,
  speaker_threshold: 0.36,
}

// 旧版 Windows SAPI 音色 id：读取到旧缓存时迁移到新的神经语音
const LEGACY_VOICES = new Set(['huihui', 'kangkang', 'yaoyao'])
const HINT_MODES = ['resume_stop', 'fixed']
const SCENE_MODES = ['speech', 'defense', 'recite']

function normalizeHintMode(mode) {
  return HINT_MODES.includes(mode) ? mode : 'resume_stop'
}

function normalizeSceneMode(mode) {
  return SCENE_MODES.includes(mode) ? mode : 'speech'
}

function sceneModePatch(mode, current) {
  const patch = { scene_mode: normalizeSceneMode(mode) }
  if (patch.scene_mode === 'recite') {
    if (Number(current && current.threshold) > 1.6) patch.threshold = 1.5
    if (Number(current && current.repeat_limit) === 2) patch.repeat_limit = 3
  }
  return patch
}

function pickServerConfig(c) {
  return {
    threshold: Number(c.threshold) || 2.0,
    llm_mode: c.llm_mode || 'auto',
    voice: c.voice || 'xiaoya',
    speed: Number(c.speed) || 0,
    whisper_enabled: !!c.whisper_enabled,
    repeat_limit: Number(c.repeat_limit) || 2,
    hint_mode: normalizeHintMode(c.hint_mode),
    hint_chars: clamp(Math.round(Number(c.hint_chars) || 16), 1, 60),
    scene_mode: normalizeSceneMode(c.scene_mode),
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
      hint_mode: normalizeHintMode(obj.hint_mode),
      hint_chars: clamp(Math.round(Number(obj.hint_chars) || DEFAULT_CONFIG.hint_chars), 1, 60),
      scene_mode: normalizeSceneMode(obj.scene_mode),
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
    const cdRaw = Number(obj.startCountdown)
    return {
      autoWhisper: obj.autoWhisper !== false,
      demoMode: !!obj.demoMode,
      reciteVeil: obj.reciteVeil !== false,
      startCountdown: Number.isFinite(cdRaw) ? clamp(Math.round(cdRaw), 0, 10) : 3,
      whisperVolume: !Number.isNaN(vol) && vol >= 0 ? clamp(vol, 0, 1.0) : 0.85,
      whisperPan: pan,
      micDeviceId: typeof obj.micDeviceId === 'string' ? obj.micDeviceId : '',
      outputDeviceId: typeof obj.outputDeviceId === 'string' ? obj.outputDeviceId : '',
    }
  } catch (e) {
    return {
      autoWhisper: true,
      demoMode: false,
      reciteVeil: true,
      startCountdown: 3,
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
    // 延迟看板
    last_asr_ms: null, avg_asr_ms: null, last_align_ms: null, avg_align_ms: null,
    last_e2e_ms: null, avg_e2e_ms: null, last_play_ms: null, avg_play_ms: null,
    cpu_percent: null, alt_decodes: 0, phonetic_matches: 0, speaker_borderline: 0,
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
    hold_seconds: 0, whisper_pending: false, ready_for_prompt: false, perf: {},
  })
  const [resumeInfo, setResumeInfo] = useState(null)
  const [countdown, setCountdown] = useState(null)
  const [requesting, setRequesting] = useState(false)
  const [micError, setMicError] = useState('')
  const [micLevel, setMicLevel] = useState(0)
  const [summaryOpen, setSummaryOpen] = useState(false)
  const [settingsOpen, setSettingsOpen] = useState(false)
  const [editorOpen, setEditorOpen] = useState(false)
  const [drawer, setDrawer] = useState(null)
  const [shortcutsOpen, setShortcutsOpen] = useState(false)
  const [defense, setDefense] = useState(() => ({
    sid: '', phase: 'presentation', presenter: null,
    ended: false, endedInfo: null, autoNotice: '', startAt: 0,
    qaCards: [], qaPartial: '',
  }))

  const playerState = useWhisperPlayer()

  const wsRef = useRef(null)
  const captureRef = useRef(null)
  const configRef = useRef(config)
  const uiPrefsRef = useRef(uiPrefs)
  const startedRef = useRef(false)
  const pausedRef = useRef(false)
  const standbyRef = useRef(false)
  const finishedRef = useRef(false)
  const holdingRef = useRef(false)
  const sessionRef = useRef(session)
  const defenseRef = useRef(defense)
  const onMessageRef = useRef(null)
  const whisperRecvRef = useRef({ id: null, at: 0 })
  const lastVolumeRef = useRef(0.85)
  const countdownTimerRef = useRef(null)
  const countdownRunRef = useRef(0)
  const countdownVoiceRef = useRef({ gen: 0, seq: 0, cache: new Map(), current: null })

  useEffect(() => () => {
    countdownRunRef.current += 1
    if (countdownTimerRef.current) {
      clearTimeout(countdownTimerRef.current)
      countdownTimerRef.current = null
    }
  }, [])

  useEffect(() => { configRef.current = config }, [config])
  useEffect(() => {
    uiPrefsRef.current = uiPrefs
    whisperPlayer.setOutputOptions({
      volume: uiPrefs.whisperVolume,
      pan: uiPrefs.whisperPan,
      sinkId: uiPrefs.outputDeviceId,
    })
  }, [uiPrefs])
  useEffect(() => { sessionRef.current = session }, [session])
  useEffect(() => {
    defenseRef.current = defense
  }, [defense])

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

  // 提示音频真正开始播放时上报，用于“触发提示→开始播放”延迟统计
  useEffect(() => whisperPlayer.subscribe((st) => {
    if (!st || st.event !== 'start' || !st.id) return
    const rec = whisperRecvRef.current
    const clientMs = rec && rec.id === st.id ? Math.max(0, Math.round((st.at || performance.now()) - rec.at)) : null
    sendWs({ type: 'playback', whisper_id: st.id, client_ms: clientMs })
  }), [sendWs])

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
    standbyRef.current = !!s.voice_standby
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

  const playQaCard = useCallback((card, { manual = false } = {}) => {
    if (!card) return
    try {
      if (card.audio_url) {
        const rawVol = Number(uiPrefsRef.current.whisperVolume)
        const volume = Math.max(0.18, Math.min(1, (Number.isFinite(rawVol) && rawVol > 0 ? rawVol : 0.85) * 0.7))
        const p = whisperPlayer.playUrl(card.audio_url, {
          id: card.id, key: card.id, fallbackText: card.spoken || '', manual,
          options: { volume },
        })
        if (p && typeof p.catch === 'function') p.catch(() => {})
      } else if (manual || uiPrefsRef.current.autoWhisper !== false) {
        const p = whisperPlayer.play(
          { id: card.id, text: card.spoken || '', audio_url: '', audio_key: card.id },
          { manual },
        )
        if (p && typeof p.catch === 'function') p.catch(() => {})
      }
    } catch (e) { /* 浏览器阻止自动播放时保留文字提示卡 */ }
  }, [])

  onMessageRef.current = (msg) => {
    if (!msg || !msg.type) return
    switch (msg.type) {
      case 'session_state': {
        applyState(msg)
        break
      }
      case 'qa_partial': {
        const text = msg.text || ''
        setDefense((prev) => {
          if ((prev.qaPartial || '') === text) return prev
          const next = { ...prev, qaPartial: text }
          defenseRef.current = next
          return next
        })
        break
      }
      case 'qa_hint': {
        const card = { ...msg }
        delete card.type
        setDefense((prev) => {
          const exists = (prev.qaCards || []).some((c) => c.id === card.id)
          const qaCards = exists
            ? prev.qaCards.map((c) => (c.id === card.id ? card : c))
            : [...(prev.qaCards || []), card].slice(-30)
          const next = { ...prev, qaCards, qaPartial: '' }
          defenseRef.current = next
          return next
        })
        if (uiPrefsRef.current.autoWhisper !== false) playQaCard(card, { manual: false })
        break
      }
      case 'qa_hint_update': {
        const card = { ...msg }
        delete card.type
        setDefense((prev) => {
          const qaCards = (prev.qaCards || []).map((c) => (c.id === card.id ? { ...c, ...card } : c))
          const next = { ...prev, qaCards }
          defenseRef.current = next
          return next
        })
        break
      }
      case 'defense_state': {
        const nextPhase = msg.phase || ''
        setDefense((prev) => {
          const next = {
            ...prev,
            sid: msg.session_id || prev.sid,
            phase: nextPhase || prev.phase,
            presenter: (msg.presenter_voiceprint && msg.presenter_voiceprint.locked)
              ? msg.presenter_voiceprint : prev.presenter,
            autoNotice: msg.message || prev.autoNotice,
            ended: msg.ended ? true : prev.ended,
            endedInfo: msg.ended ? {
              session_id: msg.session_id,
              duration_ms: msg.duration_ms || 0,
              recording_status: msg.recording_status || {},
            } : prev.endedInfo,
            qaPartial: (msg.ended || (nextPhase && nextPhase !== prev.phase)) ? '' : prev.qaPartial,
          }
          defenseRef.current = next
          return next
        })
        if (msg.ended) {
          finishedRef.current = true
          stopCapture()
          whisperPlayer.stop()
        } else if (nextPhase === 'qa' || nextPhase === 'feedback') {
          whisperPlayer.stop()
          if (msg.message) notify(msg.message, 'ok')
          else notify('汇报结束，已进入答辩提问与点评环节（录音继续）', 'ok')
        }
        if (msg.error) notify(msg.error, 'error')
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
          perf: msg.perf || {},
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
        // 固定字数模式：自然接话/改口导致的自动前进不打断正在读完的提示（背诵模式随讲收起）
        const keepFixedWhisper = autoJump && configRef.current.scene_mode !== 'recite' && configRef.current.hint_mode === 'fixed' && whisperPlayer.playing
        if (autoJump && !keepFixedWhisper) {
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
          last_whisper: (autoJump && !keepFixedWhisper) ? null : prev.last_whisper,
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
          hint_mode: msg.hint_mode || 'resume_stop',
          scene_mode: msg.scene_mode || 'speech',
          hint_chars: msg.hint_chars,
          hint_units: msg.hint_units,
          recite_stage: msg.recite_stage,
          recite_label: msg.recite_label,
          recite_attempt: msg.recite_attempt,
          recite_max_attempts: msg.recite_max_attempts,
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
        whisperRecvRef.current = { id: msg.id, at: performance.now() }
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
        break
      }
      case 'resume': {
        const fixed = configRef.current.scene_mode !== 'recite' && configRef.current.hint_mode === 'fixed'
        const stillPlaying = fixed && whisperPlayer.playing
          && (!msg.whisper_id || whisperPlayer.currentId === msg.whisper_id)
        if (!stillPlaying) whisperPlayer.stop()
        if (stillPlaying) {
          // 固定字数模式：用户重新开口，但正在读的这一小段必须完整读完
          setSession((prev) => ({
            ...prev,
            whisper_pending: false,
            events: prependEvent(prev.events, msg.event),
            stats: msg.stats || prev.stats,
          }))
          break
        }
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
        const action = msg.action || msg.command || ''
        const wake = !!msg.wake
        if (msg.event) {
          setSession((prev) => ({
            ...prev,
            events: prependEvent(prev.events, msg.event),
            stats: msg.stats || prev.stats,
          }))
        }
        if (action === 'stop' || action === 'pause') {
          const reciteNow = normalizeSceneMode(configRef.current.scene_mode) === 'recite'
          const standby = msg.standby !== undefined ? !!msg.standby : (wake || reciteNow)
          standbyRef.current = standby
          pausedRef.current = true
          if (!standby) stopCapture()
          whisperPlayer.stop()
          if (!standby) setMicLevel(0)
          setSession((prev) => ({ ...prev, paused: true, whisper_pending: false }))
          notify(wake
            ? (standby ? '小爱同学：已暂停，说「小爱同学，继续」或「小爱同学，开始背诵」恢复' : '小爱同学：已暂停监听')
            : (standby ? '已暂停背诵，麦克风仍在待机：说「小爱同学，开始背诵」即可继续' : '已识别语音指令「停」，耳语已暂停'), 'ok')
        } else if (action === 'resume') {
          if (pausedRef.current) {
            if (standbyRef.current) {
              // 语音待机时麦克风没有关闭，无需重新请求权限，直接恢复跟踪
              standbyRef.current = false
              pausedRef.current = false
              setSession((prev) => ({ ...prev, paused: false }))
            } else {
              void resumeSession()
            }
          }
          notify('小爱同学：已恢复监听', 'ok')
        } else if (action === 'skip' || action === 'next') {
          standbyRef.current = false
          pausedRef.current = false
          setSession((prev) => (prev.paused ? { ...prev, paused: false } : prev))
          notify(wake ? '小爱同学：已切到下一句' : '已识别语音指令「跳过」', 'ok')
        } else if (action === 'prev') {
          standbyRef.current = false
          pausedRef.current = false
          setSession((prev) => (prev.paused ? { ...prev, paused: false } : prev))
          notify('小爱同学：已回到上一句', 'ok')
        } else if (action === 'restart' || action === 'restart_cue') {
          standbyRef.current = false
          pausedRef.current = false
          setSession((prev) => (prev.paused ? { ...prev, paused: false } : prev))
          notify(wake ? '小爱同学：已回到当前句开头' : '已识别语音指令「重来」', 'ok')
        } else if (action === 'restart_all') {
          standbyRef.current = false
          pausedRef.current = false
          setSession((prev) => (prev.paused ? { ...prev, paused: false } : prev))
          whisperPlayer.stop()
          setResumeInfo(null)
          notify('小爱同学：已从开头重新开始', 'ok')
        } else if (action === 'seek') {
          standbyRef.current = false
          pausedRef.current = false
          setSession((prev) => (prev.paused ? { ...prev, paused: false } : prev))
          whisperPlayer.stop()
          setResumeInfo(null)
          notify(`小爱同学：已定位到第 ${(msg.cue_index || 0) + 1} 句`, 'ok')
        } else if (action === 'seek_failed') {
          notify('小爱同学：没有找到这一句，请换个说法', 'info')
        } else if (action === 'hint') {
          standbyRef.current = false
          pausedRef.current = false
          setSession((prev) => (prev.paused ? { ...prev, paused: false } : prev))
          notify('小爱同学：正在准备提示…', 'ok')
        } else if (action === 'wake') {
          notify('小爱同学：我在，请说从哪里开始', 'ok')
        }
        break
      }
      case 'assistant': {
        if (msg.text && uiPrefsRef.current.autoWhisper) {
          try {
            whisperPlayer.play({
              id: `assistant-${msg.at || Date.now()}`,
              text: msg.text,
              audio_url: msg.audio_url || '',
              audio_key: msg.audio_key || '',
            })
          } catch (e) { /* ignore */ }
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

  // 暂停或完成时收好麦克风与播放
  useEffect(() => {
    if (session.paused) {
      // 小爱语音暂停时保持麦克风待机，只等服务端听唤醒指令；手动暂停才真正关麦
      // 答辩汇报结束进入提问/点评时后端会暂停提词对齐，但整场录音必须继续，不能关麦
      const defenseActive = normalizeSceneMode(configRef.current.scene_mode) === 'defense' && !defenseRef.current.ended
      if (!standbyRef.current && !defenseActive) {
        stopCapture()
        setMicLevel(0)
      }
      whisperPlayer.stop()
    }
  }, [session.paused, stopCapture])

  useEffect(() => {
    if (session.finished && session.started) {
      whisperPlayer.stop()
      // 答辩汇报阶段结束后不弹演讲总结，保留麦克风继续录音并进入答辩环节
      if (normalizeSceneMode(configRef.current.scene_mode) !== 'defense') {
        stopCapture()
        setSummaryOpen(true)
      }
    }
  }, [session.finished, session.started, stopCapture])

  // ---------- 音频块发送 ----------
  const handleChunk = useCallback((buf) => {
    const ws = wsRef.current
    if (!ws || ws.readyState !== WebSocket.OPEN) return
    const d = defenseRef.current
    const defenseRecording = normalizeSceneMode(configRef.current.scene_mode) === 'defense'
      && d.startAt > 0 && !d.ended
    if (!startedRef.current && !defenseRecording) return
    if (finishedRef.current && !defenseRecording) return
    if (pausedRef.current && !standbyRef.current && !defenseRecording) return
    if (uiPrefsRef.current.demoMode && !defenseRecording) return
    try { ws.send(buf) } catch (e) { /* ignore */ }
  }, [])

  // ---------- 控制动作 ----------
  const countdownLabel = useCallback((n, zh) => {
    if (!zh) return String(n)
    return ['零', '一', '二', '三', '四', '五', '六', '七', '八', '九', '十'][n] || String(n)
  }, [])

  const stopCountdownVoice = useCallback(() => {
    const v = countdownVoiceRef.current
    v.gen += 1
    v.seq += 1
    if (v.current) {
      try { v.current.pause(); v.current.currentTime = 0 } catch (e) { /* ignore */ }
      v.current = null
    }
    try { if ('speechSynthesis' in window) window.speechSynthesis.cancel() } catch (e) { /* ignore */ }
  }, [])

  const speakCountdownFallback = useCallback((label, zh, gen, seq) => {
    const v = countdownVoiceRef.current
    if (gen !== v.gen || seq !== v.seq) return
    try {
      if (!('speechSynthesis' in window)) return
      window.speechSynthesis.cancel()
      const u = new SpeechSynthesisUtterance(label)
      u.lang = zh ? 'zh-CN' : 'en-US'
      u.rate = 1.05
      u.volume = 1
      window.speechSynthesis.speak(u)
    } catch (e) { /* ignore */ }
  }, [])

  const speakCountdown = useCallback(async (label, gen, zh) => {
    const v = countdownVoiceRef.current
    if (gen !== v.gen) return
    // 每一拍独立序号：旧数字的异步取音/播放回来晚了就直接丢弃，避免串音、错位
    v.seq += 1
    const seq = v.seq
    if (v.current) {
      try { v.current.pause(); v.current.currentTime = 0 } catch (e) { /* ignore */ }
      v.current = null
    }
    try { if ('speechSynthesis' in window) window.speechSynthesis.cancel() } catch (e) { /* ignore */ }
    const cacheKey = `${zh ? 'zh' : 'en'}:${label}`
    let audio = v.cache.get(cacheKey)
    if (!audio) {
      try {
        const res = await api.ttsSay(label, configRef.current.voice || 'xiaoya', Number(configRef.current.speed) || 0, -2)
        if (gen !== v.gen || seq !== v.seq) return
        if (!res || !res.ok || !res.audio_url) throw new Error('tts unavailable')
        audio = new Audio(res.audio_url)
        audio.preload = 'auto'
        v.cache.set(cacheKey, audio)
      } catch (e) {
        if (gen === v.gen && seq === v.seq) speakCountdownFallback(label, zh, gen, seq)
        return
      }
    }
    if (gen !== v.gen || seq !== v.seq) return
    try {
      if (v.current && v.current !== audio) { v.current.pause(); v.current.currentTime = 0 }
      audio.currentTime = 0
      const rawVol = Number(uiPrefsRef.current.whisperVolume ?? 0.85)
      audio.volume = (!Number.isNaN(rawVol) && rawVol > 0.001) ? clamp(rawVol, 0, 1) : 0.85
      // 倒计时播报跟随输出设备（耳机），不支持 setSinkId 的浏览器保持系统默认输出
      const sinkId = String(uiPrefsRef.current.outputDeviceId || '')
      if (sinkId && typeof audio.setSinkId === 'function') {
        try { await audio.setSinkId(sinkId) } catch (e) { /* ignore */ }
      }
      if (gen !== v.gen || seq !== v.seq) return
      v.current = audio
      await audio.play()
    } catch (e) {
      if (gen === v.gen && seq === v.seq) speakCountdownFallback(label, zh, gen, seq)
    }
  }, [speakCountdownFallback])

  const prewarmCountdownVoice = useCallback((seconds, zh) => {
    const voice = configRef.current.voice || 'xiaoya'
    const speed = Number(configRef.current.speed) || 0
    const labels = []
    for (let n = seconds; n >= 1; n -= 1) labels.push(zh ? (['零', '一', '二', '三', '四', '五', '六', '七', '八', '九', '十'][n] || String(n)) : String(n))
    labels.push(zh ? '开始' : 'Start')
    labels.forEach((label) => {
      const key = `${zh ? 'zh' : 'en'}:${label}`
      if (countdownVoiceRef.current.cache.has(key)) return
      api.ttsSay(label, voice, speed, 3)
        .then((res) => {
          if (!res || !res.ok || !res.audio_url) return
          if (countdownVoiceRef.current.cache.has(key)) return
          const a = new Audio(res.audio_url)
          a.preload = 'auto'
          countdownVoiceRef.current.cache.set(key, a)
        })
        .catch(() => {})
    })
  }, [])

  const cancelCountdown = useCallback((silent = false) => {
    countdownRunRef.current += 1
    stopCountdownVoice()
    if (countdownTimerRef.current) {
      clearTimeout(countdownTimerRef.current)
      countdownTimerRef.current = null
    }
    setCountdown(null)
    setRequesting(false)
    if (!silent) notify('已取消倒计时', 'info')
  }, [notify, stopCountdownVoice])

  const launchSession = useCallback(async () => {
    setMicError('')
    setSummaryOpen(false)
    setResumeInfo(null)
    whisperPlayer.stop()
    if (!wsRef.current || wsRef.current.readyState !== WebSocket.OPEN) {
      notify('本地服务还没连上，请稍等一下再试', 'error')
      return
    }
    const isDefense = normalizeSceneMode(configRef.current.scene_mode) === 'defense'
    if (uiPrefsRef.current.demoMode) {
      if (isDefense) {
        notify('答辩模式需要真实麦克风录音，请先关闭演示模式再开始', 'info')
        return
      }
      startedRef.current = true
      finishedRef.current = false
      pausedRef.current = false
      standbyRef.current = false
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
      let ok = false
      if (isDefense) {
        const nextDefense = {
          sid: '', phase: 'presentation', presenter: null,
          ended: false, endedInfo: null, autoNotice: '', startAt: Date.now(),
          qaCards: [], qaPartial: '',
        }
        defenseRef.current = nextDefense
        setDefense(nextDefense)
        ok = sendWs({
          type: 'defense_session', action: 'start',
          recording_enabled: true, consent_ok: true,
          title: `${script.title} · 答辩`,
        })
      } else {
        ok = sendWs({ type: 'start', config: pickServerConfig(configRef.current) })
      }
      if (!ok) {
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
  }, [handleChunk, notify, sendWs, stopCapture, script.title])

  const startSession = useCallback(() => {
    if (countdownTimerRef.current) return
    if (!wsRef.current || wsRef.current.readyState !== WebSocket.OPEN) {
      notify('本地服务还没连上，请稍等一下再试', 'error')
      return
    }
    const seconds = clamp(Math.round(Number(uiPrefsRef.current.startCountdown ?? 3) || 0), 0, 10)
    if (seconds <= 0) {
      void launchSession()
      return
    }
    setMicError('')
    setSummaryOpen(false)
    setResumeInfo(null)
    whisperPlayer.stop()
    setRequesting(true)
    stopCountdownVoice()
    const run = ++countdownRunRef.current
    const voiceGen = countdownVoiceRef.current.gen
    const zh = String(configRef.current.voice || 'xiaoya') !== 'en_lessac'
    const step = (left) => {
      if (run !== countdownRunRef.current) return
      if (left <= 0) {
        countdownTimerRef.current = null
        setCountdown(null)
        setRequesting(false)
        void speakCountdown(zh ? '开始' : 'Start', voiceGen, zh)
        void launchSession()
        return
      }
      setCountdown({ remaining: left, total: seconds })
      void speakCountdown(zh ? countdownLabel(left, true) : String(left), voiceGen, zh)
      countdownTimerRef.current = setTimeout(() => step(left - 1), 1000)
    }
    // 先播当前拍（高优先级），其余数字 120ms 后再低优先级预热，避免预热请求排队把当前数字挤晚
    step(seconds)
    window.setTimeout(() => {
      if (run === countdownRunRef.current) prewarmCountdownVoice(seconds, zh)
    }, 120)
  }, [countdownLabel, launchSession, notify, prewarmCountdownVoice, speakCountdown, stopCountdownVoice])

  const pauseSession = useCallback(() => {
    const mode = normalizeSceneMode(configRef.current.scene_mode)
    if (mode === 'defense') {
      notify('答辩录音进行中，结束时请点「结束汇报」或按空格进入答辩环节', 'info')
      return
    }
    if (mode === 'recite') {
      // 背诵暂停不关麦：保持音频接收，随时可用「小爱同学，开始背诵 / 继续 / 从第 N 句开始」恢复
      standbyRef.current = true
      pausedRef.current = true
      whisperPlayer.stop()
      sendWs({ type: 'pause' })
      setSession((prev) => ({ ...prev, paused: true, whisper_pending: false }))
      notify('已暂停背诵，麦克风保持待机：说「小爱同学，开始背诵」即可继续', 'ok')
      return
    }
    standbyRef.current = false
    stopCapture()
    whisperPlayer.stop()
    pausedRef.current = true
    sendWs({ type: 'pause' })
    setSession((prev) => ({ ...prev, paused: true, whisper_pending: false }))
  }, [sendWs, stopCapture, notify])

  const resumeSession = useCallback(async () => {
    setMicError('')
    setResumeInfo(null)
    if (!wsRef.current || wsRef.current.readyState !== WebSocket.OPEN) {
      notify('本地服务还没连上，请稍等', 'error')
      return
    }
    const wasStandby = standbyRef.current
    standbyRef.current = false
    pausedRef.current = false
    setSession((prev) => ({ ...prev, paused: false }))
    sendWs({ type: 'resume' })
    if (uiPrefsRef.current.demoMode) return
    if (wasStandby && captureRef.current) return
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

  // Bluetooth headset media buttons are routed through the browser Media Session API.
  useEffect(() => {
    const mediaSession = navigator.mediaSession
    if (!mediaSession) return undefined

    const active = session.started && !session.finished
    const setHandler = (action, handler) => {
      try { mediaSession.setActionHandler(action, handler) } catch (e) { /* unsupported action */ }
    }

    if (!active) {
      mediaSession.playbackState = 'none'
      return undefined
    }

    if (typeof MediaMetadata !== 'undefined') {
      try {
        mediaSession.metadata = new MediaMetadata({
          title: script.title || '耳语提词',
          artist: 'EarWhisper',
        })
      } catch (e) { /* metadata is optional */ }
    }

    mediaSession.playbackState = session.paused ? 'paused' : 'playing'
    setHandler('pause', () => {
      if (startedRef.current && !pausedRef.current && !finishedRef.current) pauseSession()
    })
    setHandler('play', () => {
      if (startedRef.current && pausedRef.current && !finishedRef.current) void resumeSession()
    })

    return () => {
      setHandler('pause', null)
      setHandler('play', null)
      mediaSession.playbackState = 'none'
    }
  }, [pauseSession, resumeSession, script.title, session.finished, session.paused, session.started])

  const finishSession = useCallback(() => {
    standbyRef.current = false
    stopCapture()
    whisperPlayer.stop()
    sendWs({ type: 'stop' })
  }, [sendWs, stopCapture])

  const finishDefensePresentation = useCallback(() => {
    if (!sendWs({ type: 'defense_session', action: 'phase', phase: 'qa' })) {
      notify('本地服务未连接，暂时无法进入答辩环节', 'error')
      return
    }
    setDefense((prev) => {
      const next = { ...prev, phase: 'qa', autoNotice: '已结束汇报，进入答辩提问与点评环节（录音继续）' }
      defenseRef.current = next
      return next
    })
    whisperPlayer.stop()
    notify('已结束汇报，进入答辩提问与点评环节（录音继续）', 'ok')
  }, [sendWs, notify])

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

  const stepCue = useCallback((dir) => {
    whisperPlayer.stop()
    setResumeInfo(null)
    const ok = sendWs({ type: dir < 0 ? 'prev' : 'next' })
    if (!ok) notify('本地服务未连接，暂时无法切换句子', 'error')
  }, [sendWs, notify])

  const whisperMuted = (Number(uiPrefs.whisperVolume) || 0) <= 0.001
  useEffect(() => {
    if (!whisperMuted) lastVolumeRef.current = Number(uiPrefs.whisperVolume) || 0.85
  }, [whisperMuted, uiPrefs.whisperVolume])

  const toggleMute = useCallback(() => {
    if (whisperMuted) {
      const vol = lastVolumeRef.current > 0.001 ? lastVolumeRef.current : 0.85
      updateUiPrefs({ whisperVolume: vol })
      notify(`耳语已恢复 · 音量 ${Math.round(vol * 100)}%`, 'ok')
    } else {
      lastVolumeRef.current = Number(uiPrefsRef.current.whisperVolume) || 0.85
      updateUiPrefs({ whisperVolume: 0 })
      notify('耳语已静音，再按 M 恢复', 'ok')
    }
  }, [whisperMuted, updateUiPrefs, notify])

  const toggleFullscreen = useCallback(() => {
    try {
      if (document.fullscreenElement) {
        document.exitFullscreen?.()
      } else {
        document.documentElement.requestFullscreen?.()?.catch?.(() => notify('当前浏览器不允许进入全屏', 'error'))
      }
    } catch (e) {
      notify('当前浏览器不支持全屏切换', 'error')
    }
  }, [notify])

  const adjustThreshold = useCallback((delta) => {
    const cur = Number(configRef.current.threshold) || 2.0
    const next = clamp(Math.round((cur + delta) * 10) / 10, 1.0, 2.5)
    if (next === cur) {
      notify(delta < 0 ? '卡顿阈值已是最低 1.0s' : '卡顿阈值已是最高 2.5s', 'info')
      return
    }
    updateConfig({ threshold: next })
    notify(`卡顿阈值已调为 ${next.toFixed(1)}s`, 'ok')
  }, [updateConfig, notify])

  const switchSceneMode = useCallback((mode) => {
    const next = normalizeSceneMode(mode)
    const d = defenseRef.current
    if (d.startAt > 0 && !d.ended && next !== 'defense') {
      notify('答辩录制进行中，请先结束答辩再切换场景', 'info')
      return
    }
    if (next === normalizeSceneMode(configRef.current.scene_mode)) return
    if (countdownTimerRef.current) cancelCountdown(true)
    const patch = sceneModePatch(next, configRef.current)
    updateConfig(patch)
    notify(
      next === 'recite'
        ? '已切到背诵模式：卡顿时按「首字引子 → 完整句」提醒，按 B 可切回'
        : next === 'defense'
          ? '已切到答辩模式：一键全程录音，结束后自动转写、区分说话人并生成答辩纪要'
          : '已切到演讲提词模式',
      'ok',
    )
  }, [cancelCountdown, notify, updateConfig])

  // B 键三模式循环，与桌面端 switch_scene 逻辑保持一致：
  // 答辩中 或 背诵进行中 → 回到演讲；演讲 → 背诵；其余（背诵未开始）→ 答辩
  const cycleSceneMode = useCallback(() => {
    const cur = normalizeSceneMode(configRef.current.scene_mode)
    const active = startedRef.current && !finishedRef.current
    let next = 'defense'
    if (cur === 'defense' || (cur === 'recite' && active)) next = 'speech'
    else if (cur === 'speech') next = 'recite'
    switchSceneMode(next)
  }, [switchSceneMode])

  // ---------- 全局快捷键 ----------
  useEffect(() => {
    const onKeyDown = (e) => {
      if (e.isComposing || e.keyCode === 229) return
      const target = e.target
      const tag = target && target.tagName ? String(target.tagName).toLowerCase() : ''
      const editable = tag === 'input' || tag === 'textarea' || tag === 'select' || !!(target && target.isContentEditable)
      const key = e.key
      const mod = e.ctrlKey || e.metaKey

      if (key === 'Escape') {
        if (countdown != null) { e.preventDefault(); cancelCountdown(); return }
        if (shortcutsOpen) { e.preventDefault(); setShortcutsOpen(false); return }
        if (summaryOpen) { setSummaryOpen(false); return }
        if (editorOpen) { setEditorOpen(false); return }
        if (settingsOpen) { setSettingsOpen(false); return }
        if (drawer) { setDrawer(null); return }
        return
      }
      if (editorOpen || summaryOpen) return
      if (mod && key === ',') {
        e.preventDefault()
        if (shortcutsOpen) { setShortcutsOpen(false); setSettingsOpen(true) }
        else setSettingsOpen((v) => !v)
        return
      }
      if (editable) return

      if (shortcutsOpen) {
        if (key === '?') { e.preventDefault(); setShortcutsOpen(false) }
        return
      }
      if (settingsOpen || drawer) return

      if (mod && key === 'Enter') {
        e.preventDefault()
        if (normalizeSceneMode(configRef.current.scene_mode) === 'defense') {
          const d = defenseRef.current
          if (startedRef.current && !finishedRef.current && d.startAt > 0 && !d.ended && d.phase === 'presentation') {
            finishDefensePresentation()
          }
          return
        }
        if (startedRef.current && !finishedRef.current) {
          finishSession()
          notify('已结束本次提词', 'ok')
        }
        return
      }
      if (mod || e.altKey) return
      const curMode = normalizeSceneMode(configRef.current.scene_mode)

      if (key === '?') { e.preventDefault(); setShortcutsOpen(true); return }
      if (key === ' ' || e.code === 'Space') {
        e.preventDefault()
        if (requesting) return
        if (curMode === 'defense') {
          // 答辩模式：空格开始答辩录制 / 结束汇报进入答辩问答环节（再按 Ctrl+Enter 才彻底结束）
          const d = defenseRef.current
          if (d.ended || d.phase !== 'presentation') return
          if (!startedRef.current || finishedRef.current) {
            if (!d.startAt) startSession()
          } else if (startedRef.current && !finishedRef.current) {
            finishDefensePresentation()
          }
          return
        }
        if (!startedRef.current || finishedRef.current) startSession()
        else if (pausedRef.current) resumeSession()
        else pauseSession()
        return
      }
      if (e.repeat) return
      if (key === 'f' || key === 'F') { toggleFullscreen(); return }
      if (key === 'm' || key === 'M') { toggleMute(); return }
      if (key === 'b' || key === 'B') { cycleSceneMode(); return }
      if (key === 'd' || key === 'D') {
        switchSceneMode(curMode === 'defense' ? 'speech' : 'defense')
        return
      }
      // 以下按键在三种模式下通用（答辩汇报阶段同样可用：H 停顿、S 跳句、R 重讲、P 重播、←/→ 切句、[ ] 调阈值）
      if (key === '[') { adjustThreshold(-0.1); return }
      if (key === ']') { adjustThreshold(0.1); return }

      const active = startedRef.current && !pausedRef.current && !finishedRef.current
      if (key === 'h' || key === 'H') {
        if (active) toggleHold()
        return
      }
      if (key === 's' || key === 'S') {
        if (active) skipCue()
        return
      }
      if (key === 'r' || key === 'R') {
        if (active) restartCue()
        return
      }
      if (key === 'p' || key === 'P') {
        if (startedRef.current && !finishedRef.current) replayWhisper()
        return
      }
      if (key === 'ArrowLeft') {
        if (active) { e.preventDefault(); stepCue(-1) }
        return
      }
      if (key === 'ArrowRight') {
        if (active) { e.preventDefault(); stepCue(1) }
        return
      }
    }
    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  }, [
    countdown, cancelCountdown, shortcutsOpen, settingsOpen, editorOpen, summaryOpen, drawer, requesting,
    startSession, pauseSession, resumeSession, finishSession, finishDefensePresentation, toggleHold,
    skipCue, restartCue, stepCue, replayWhisper, toggleMute, toggleFullscreen,
    adjustThreshold, switchSceneMode, cycleSceneMode, notify,
  ])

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

  const rememberSpeaker = useCallback(() => {
    if (sendWs({ type: 'speaker_remember' })) {
      notify('正在重新记住你的声音，继续读约 2 秒即可', 'ok')
    } else {
      notify('本地服务未连接，暂时无法重新记住声音', 'error')
    }
  }, [sendWs, notify])

  // ---------- 派生状态 ----------
  const perfStats = useMemo(() => {
    const p = tick.perf || {}
    const s = session.stats || {}
    const pick = (key) => (p[key] !== undefined && p[key] !== null ? p[key] : s[key])
    return {
      ...s,
      last_asr_ms: pick('last_asr_ms'),
      last_align_ms: pick('last_align_ms'),
      last_play_ms: pick('last_play_ms'),
      cpu_percent: pick('cpu_percent'),
      alt_decodes: pick('alt_decodes') || 0,
      phonetic_matches: pick('phonetic_matches') || 0,
    }
  }, [session.stats, tick.perf])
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
  const defenseMode = normalizeSceneMode(config.scene_mode) === 'defense'
  const defensePanelOpen = defenseMode && (defense.phase === 'qa' || defense.phase === 'feedback' || defense.ended)
  const reciteMode = normalizeSceneMode(config.scene_mode) === 'recite'
  const reciteVeil = reciteMode && uiPrefs.reciteVeil !== false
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
      reciteMode={reciteMode}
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
        reciteMode={reciteMode}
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

      <PerfCard stats={perfStats} />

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
    <div className={cx('console', reciteMode && 'is-recite', reciteVeil && 'is-recite-veil')}>
      <header className="console-top">
        <div className="top-left">
          <Brand size={30} compact onClick={onHome} />
          <span className="top-divider" />
          <div className="top-title">
            <h1 title={script.title}>{script.title}</h1>
            <span className="top-sub">
              <i className="top-scene">{defenseMode ? '答辩' : reciteMode ? '背诵' : script.scene}</i>
              <span>{totalCues} 句</span>
              <span>约 {fmtDuration(script.estimated_seconds || 0)}</span>
            </span>
          </div>
          <button type="button" className="icon-btn top-edit" onClick={() => setEditorOpen(true)} title="编辑稿件" aria-label="编辑稿件">
            <Pencil size={15} />
          </button>
          <div className="top-mode-switch top-mode-tabs" role="tablist" aria-label="场景模式切换">
            <button type="button" role="tab" aria-selected={!defenseMode && !reciteMode}
              className={cx('top-mode-tab', !defenseMode && !reciteMode && 'is-on')}
              onClick={() => switchSceneMode('speech')} title="演讲提词模式（快捷键 B）">
              <AudioLines size={13} /> 演讲 <kbd className="icon-kbd">B</kbd>
            </button>
            <button type="button" role="tab" aria-selected={defenseMode}
              className={cx('top-mode-tab', defenseMode && 'is-on')}
              onClick={() => switchSceneMode('defense')} title="答辩模式：全程录音、离线转写与智能纪要（快捷键 D）">
              <Mic size={13} /> 答辩 <kbd className="icon-kbd">D</kbd>
            </button>
            <button type="button" role="tab" aria-selected={reciteMode}
              className={cx('top-mode-tab', reciteMode && 'is-on')}
              onClick={() => switchSceneMode('recite')} title="背诵助记模式（快捷键 B）">
              <BookOpen size={13} /> 背诵 <kbd className="icon-kbd">B</kbd>
            </button>
          </div>
        </div>

        <div className="top-right">
          <span className={cx('top-status', `tone-${defenseMode && (defense.startAt > 0 || statusMeta.tone !== 'idle') ? 'ok' : statusMeta.tone}`)}>
            <i /> {defenseMode
              ? (defense.phase === 'presentation'
                ? (statusMeta.text === '准备就绪' ? '答辩汇报 · 准备开始' : `答辩汇报 · ${statusMeta.text}`)
                : '答辩环节 · 录音中')
              : statusMeta.text}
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
          <button type="button" className="icon-btn top-shortcut-btn has-kbd" onClick={() => setShortcutsOpen(true)} title="快捷键（按 ? 查看）" aria-label="快捷键">
            <Keyboard size={18} />
            <kbd className="icon-kbd">?</kbd>
          </button>
          <button type="button" className="icon-btn has-kbd" onClick={() => setSettingsOpen(true)} title="设置（Ctrl/⌘ + ,）" aria-label="设置">
            <Settings size={18} />
            <kbd className="icon-kbd icon-kbd-wide">Ctrl,</kbd>
          </button>
          <button type="button" className="btn btn-sm btn-ghost top-library" onClick={onBackToLibrary} title="返回稿本库">
            <Library size={15} /> 稿本库
          </button>
        </div>
      </header>

      {defensePanelOpen ? (
        <main className="console-main defense-main">
          <DefenseMode
            script={script}
            onToast={notify}
            attached
            attachedPhase={defense.phase}
            attachedSid={defense.sid}
            attachedEnded={defense.ended}
            attachedEndedInfo={defense.endedInfo}
            attachedPresenter={defense.presenter}
            attachedStartedAtMs={defense.startAt}
            attachedAutoNotice={defense.autoNotice}
            attachedLevel={micLevel}
            attachedLastWhisper={session.last_whisper}
            attachedCues={cues}
            attachedAlign={session.align}
            attachedQaCards={defense.qaCards}
            attachedQaPartial={defense.qaPartial}
            onAttachedQaReplay={(card) => playQaCard(card, { manual: true })}
            onAttachedPhase={(p) => {
              if (sendWs({ type: 'defense_session', action: 'phase', phase: p })) {
                setDefense((prev) => ({ ...prev, phase: p }))
              } else {
                notify('本地服务未连接，暂时无法切换答辩阶段', 'error')
              }
            }}
            onAttachedEnd={() => {
              if (!sendWs({ type: 'defense_session', action: 'end' })) {
                notify('本地服务未连接，无法结束答辩录音', 'error')
              }
            }}
            onAttachedRestart={() => {
              setDefense({
                sid: '', phase: 'presentation', presenter: null,
                ended: false, endedInfo: null, autoNotice: '', startAt: 0,
                qaCards: [], qaPartial: '',
              })
              startSession()
            }}
          />
        </main>
      ) : (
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
            reciteMode={reciteMode}
            defenseMode={defenseMode}
            veil={reciteVeil}
            onToggleVeil={() => updateUiPrefs({ reciteVeil: !reciteVeil })}
          />

          {countdown ? (
            <div className="countdown-overlay" role="status" aria-live="assertive">
              <div className="countdown-card">
                <span className="countdown-kicker">{uiPrefs.demoMode ? '演示模式 · 准备开讲' : '准备开讲'}</span>
                <div className="countdown-number">{countdown.remaining}</div>
                <b className="countdown-title">倒计时结束后自动开始</b>
                <p>共 {countdown.total} 秒 · 按 <kbd>Esc</kbd> 可取消</p>
                <button type="button" className="btn btn-sm btn-soft" onClick={() => cancelCountdown()}>取消倒计时</button>
              </div>
            </div>
          ) : null}

          {uiPrefs.demoMode ? (
            <DemoStrip
              active={active}
              cueIndex={cueIndex}
              totalCues={totalCues}
              reciteMode={reciteMode}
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
            reciteMode={reciteMode}
            defenseMode={defenseMode}
            onStart={() => startSession()}
            onPause={pauseSession}
            onResume={resumeSession}
            onStop={defenseMode ? finishDefensePresentation : finishSession}
            onHold={toggleHold}
            onSkip={skipCue}
            onRestart={restartCue}
          />
        </section>

        <div className="col-right">{rightPanel}</div>
      </main>
      )}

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
          onRememberSpeaker={rememberSpeaker}
          perfStats={perfStats}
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
          onClose={() => setSummaryOpen(false)}
        />
      ) : null}

      {shortcutsOpen ? <ShortcutHelp onClose={() => setShortcutsOpen(false)} /> : null}
    </div>
  )
}

// ------------------------------------------------------------------ 快捷键说明面板
const SHORTCUT_GROUPS = [
  {
    title: '提词控制',
    items: [
      { keys: ['空格'], label: '开始提词 / 暂停 / 继续（答辩模式：开始录制 / 结束汇报）' },
      { keys: ['S'], label: '跳过当前句' },
      { keys: ['R'], label: '回到当前句开头重讲' },
      { keys: ['←', '→'], label: '上一句 / 下一句' },
      { keys: ['H'], label: '我自己停一下（暂停耳语，再按恢复）' },
      { keys: ['B'], label: '三模式循环：演讲 → 背诵 → 答辩（与桌面端一致）' },
      { keys: ['D'], label: '快速进入 / 退出答辩模式' },
      { keys: ['Ctrl/⌘', 'Enter'], label: '结束本次提词并查看总结（答辩模式：结束整场答辩）' },
    ],
  },
  {
    title: '耳语与调试',
    items: [
      { keys: ['P'], label: '重播上一条耳语' },
      { keys: ['M'], label: '耳语静音 / 恢复' },
      { keys: ['['], label: '卡顿阈值 −0.1 秒（更敏感）' },
      { keys: [']'], label: '卡顿阈值 +0.1 秒（更克制）' },
      { keys: ['F'], label: '全屏 / 退出全屏' },
    ],
  },
  {
    title: '界面',
    items: [
      { keys: ['Ctrl/⌘', ','], label: '打开 / 关闭设置' },
      { keys: ['?'], label: '打开 / 关闭本快捷键面板' },
      { keys: ['Esc'], label: '关闭弹窗 / 抽屉 / 面板' },
    ],
  },
]

function ShortcutHelp({ onClose }) {
  return (
    <div className="modal-overlay shortcut-overlay" onMouseDown={(e) => { if (e.target === e.currentTarget) onClose() }}>
      <div className="shortcut-modal" role="dialog" aria-label="快捷键">
        <header className="shortcut-head">
          <div>
            <span className="panel-kicker">KEYBOARD SHORTCUTS</span>
            <h2><Keyboard size={20} /> 快捷键</h2>
          </div>
          <button type="button" className="icon-btn" onClick={onClose} aria-label="关闭快捷键面板">
            <X size={18} />
          </button>
        </header>
        <div className="shortcut-body">
          {SHORTCUT_GROUPS.map((group) => (
            <section className="shortcut-group" key={group.title}>
              <h3>{group.title}</h3>
              <ul>
                {group.items.map((item) => (
                  <li key={item.label}>
                    <span className="shortcut-keys">
                      {item.keys.map((k, i) => (
                        <span key={`${k}-${i}`} className="shortcut-key-wrap">
                          {i > 0 && item.keys.length === 2 && item.keys[0] === 'Ctrl/⌘' ? <em>+</em> : null}
                          {i > 0 && item.keys.length === 2 && item.keys[0] !== 'Ctrl/⌘' ? <em>/</em> : null}
                          <kbd>{k}</kbd>
                        </span>
                      ))}
                    </span>
                    <span className="shortcut-label">{item.label}</span>
                  </li>
                ))}
              </ul>
            </section>
          ))}
        </div>
        <footer className="shortcut-foot">
          <span className="shortcut-tip">输入框聚焦、设置/编辑弹窗打开时不会误触发。语音助手唤醒词「小爱同学」，可说：重新开始、从第二段开始、从关键词开始、提示一下、下一句、上一句、暂停。</span>
          <button type="button" className="btn btn-sm btn-primary" onClick={onClose}>知道了</button>
        </footer>
      </div>
    </div>
  )
}

// ------------------------------------------------------------------ 延迟与性能看板
function PerfCard({ stats }) {
  const ms = (v) => (v == null ? '—' : `${Math.round(Number(v))} ms`)
  const cpu = stats.cpu_percent == null ? '—' : `${Number(stats.cpu_percent).toFixed(0)}%`
  const rows = [
    { label: '音频采集 → ASR', value: ms(stats.last_asr_ms), avg: stats.avg_asr_ms != null ? `均 ${Math.round(stats.avg_asr_ms)}` : '' },
    { label: '识别 → 对齐/光标', value: ms(stats.last_align_ms), avg: stats.avg_align_ms != null ? `均 ${Math.round(stats.avg_align_ms)}` : '' },
    { label: '收音 → 对齐（端到端）', value: ms(stats.last_e2e_ms), avg: stats.avg_e2e_ms != null ? `均 ${Math.round(stats.avg_e2e_ms)}` : '' },
    { label: '触发提示 → 开始播放', value: ms(stats.last_play_ms), avg: stats.avg_play_ms != null ? `均 ${Math.round(stats.avg_play_ms)}` : '' },
  ]
  return (
    <section className="perf-card">
      <header className="perf-head">
        <span><Cpu size={14} /> 延迟看板</span>
        <span className="perf-cpu">进程 CPU <b>{cpu}</b></span>
      </header>
      <div className="perf-list">
        {rows.map((r) => (
          <div className="perf-row" key={r.label}>
            <span>{r.label}</span>
            <b>{r.value}</b>
            <em>{r.avg}</em>
          </div>
        ))}
      </div>
      <footer className="perf-foot">
        <span>双引擎备路解码 {stats.alt_decodes || 0} 次</span>
        <span>音素推进 {stats.phonetic_matches || 0} 次</span>
        {stats.speaker_borderline ? <span>声纹擦边放行 {stats.speaker_borderline} 次</span> : null}
      </footer>
    </section>
  )
}

function fmtClockDuration(seconds) {
  const s = Math.max(0, Math.round(Number(seconds) || 0))
  const m = Math.floor(s / 60)
  const r = s % 60
  return `${String(m).padStart(2, '0')}:${String(r).padStart(2, '0')}`
}

// ------------------------------------------------------------------ 左侧提词稿
function CueList({ script, cueIndex, pos, overall, interactive, reciteMode, onSeek }) {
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
          <span className="panel-kicker">{reciteMode ? '背诵稿' : '提词稿'}</span>
          <h3>{script.cues.length} 句 · 按段落</h3>
        </div>
        <span className="cue-head-badge">{Math.round((overall || 0) * 100)}%</span>
      </header>
      <div className="cue-scroll" ref={scrollRef}>{nodes}</div>
      <footer className="cue-foot">
        {reciteMode
          ? '遮住稿件时按记忆背诵；需要看稿可点舞台右上角「显示稿件」'
          : (interactive ? '点任意一句，可直接从那里接着提' : '开始提词后，可以点句子手动定位')}
      </footer>
    </aside>
  )
}

// ------------------------------------------------------------------ 中央舞台
function StageCard({
  script, session, cue, prevCue, nextCue, cueIndex, consumedNorm, totalCues,
  status, demoMode, micError, onRetryMic, onUseDemo, onStart, requesting,
  reciteMode, defenseMode, veil, onToggleVeil,
}) {
  const pct = Math.round((session.align.overall_progress || 0) * 100)

  if (session.finished && session.started) {
    if (defenseMode) {
      return (
        <section className="stage-card stage-complete">
          <div className="stage-complete-inner">
            <div className="stage-complete-mark"><Check size={30} /></div>
            <span className="section-kicker">PRESENTATION FINISHED</span>
            <h2>汇报结束，<em>进入答辩环节。</em></h2>
            <p>录音不中断，正在切换到答辩提问、老师点评与智能纪要模块…</p>
          </div>
        </section>
      )
    }
    return (
      <section className="stage-card stage-complete">
        <div className="stage-complete-inner">
          <div className="stage-complete-mark"><Check size={30} /></div>
          <span className="section-kicker">ALL CUES DELIVERED</span>
          <h2>{reciteMode ? '背完了，' : '讲完了，'}<em>{reciteMode ? '记忆属于你。' : '掌声属于你。'}</em></h2>
          <p>{reciteMode ? '最后一句已经背完，耳语自动收起。' : '稿子的最后一句已经讲完，耳语自动收起。'}</p>
          <div className="stage-complete-actions">
            <button type="button" className="btn btn-primary btn-lg" onClick={onStart} disabled={requesting}>
              {requesting ? <Loader2 size={17} className="spin" /> : <RotateCcw size={17} />} {reciteMode ? '再背一次' : '再讲一次'}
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
    ? (reciteMode ? '正在听你背 · 记住的部分自动跟上' : '正在聆听 · 没有卡顿，耳语不出声')
    : status === 'adjusting'
      ? '识别到你在换说法，先不打扰'
      : status === 'stalling'
        ? (session.holding ? '手动停顿中，不会触发耳语' : (reciteMode ? '卡住了？正在数停顿，马上给你一点提示…' : '没听到新词，正在数卡顿时长…'))
        : status === 'thinking'
          ? (reciteMode ? '正在准备背诵提示…' : '到阈值了，正在组织下一句')
          : status === 'whispering'
            ? (reciteMode ? '耳语已送达，顺着引子往下接' : '耳语已送达，等你接上')
            : status === 'holding'
              ? '你自己按了停一下，不会被提示'
              : status === 'paused'
                ? (reciteMode ? '已暂停背诵，仍可语音待命：说「小爱同学，开始背诵」' : '已暂停：评委提问时可以放心聊')
                : '准备就绪'

  return (
    <section className={cx('stage-card', reciteMode && 'is-recite', veil && 'is-veil')}>
      <header className="stage-head">
        <div className="stage-head-left">
          <span className="stage-kicker">{reciteMode ? '背诵助记' : script.scene} · 提词台 {demoMode ? '· 演示模式' : ''}</span>
          <h2 className="stage-script-title" title={script.title}>{script.title}</h2>
        </div>
        <div className="stage-head-right">
          {reciteMode ? (
            <button
              type="button"
              className={cx('stage-veil-btn', veil && 'is-on')}
              onClick={onToggleVeil}
              title={veil ? '临时显示稿件' : '遮住稿件，按记忆背诵'}
            >
              {veil ? <Eye size={14} /> : <EyeOff size={14} />}
              <span>{veil ? '显示稿件' : '遮住稿件'}</span>
            </button>
          ) : null}
          <div className="stage-count"><b>{String(cueIndex + 1).padStart(2, '0')}</b><span>/ {totalCues} 句</span></div>
          <div className="stage-overall">
            <span>{reciteMode ? '背诵进度' : '整体进度'} <b>{pct}%</b></span>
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

      <div className={cx('stage-body', veil && 'is-veiled')}>
        {veil ? (
          <div className="stage-veil-mask">
            <span className="stage-veil-icon"><EyeOff size={20} /></span>
            <b>稿件已遮住</b>
            <span>按记忆往下背，卡顿时耳朵里会先给一点引子</span>
          </div>
        ) : null}
        <div className={cx('stage-prev', !prevCue && 'is-empty')}>
          <span className="stage-label">上一句</span>
          <p>{prevCue ? prevCue.text : '这是开场第一句，从你开口的那刻开始跟读。'}</p>
        </div>

        <div className="stage-cur">
          <span className="stage-label strong">
            <i className="stage-label-dot" /> {reciteMode ? '正在背诵' : '正在跟读'}
            <span className="stage-label-count">已{reciteMode ? '背' : '讲'} {consumedNorm} / {normLen} 字</span>
          </span>
          <p className="stage-cur-text">{spans}</p>
        </div>

        <div className="stage-next">
          <span className="stage-label">
            {nextCue
              ? (reciteMode ? '下一句 · 忘记时先由耳朵提醒，不用翻书' : '下一句 · 只有卡壳时才会从耳机里提醒')
              : (reciteMode ? '最后一句 · 背完就结束本场' : '最后一句 · 讲完就结束本场')}
          </span>
          <p>{nextCue ? nextCue.text : (reciteMode ? '背完当前这句，本次背诵就完成了。' : '讲完当前这句，本次提词就完成了。')}</p>
        </div>
      </div>

      <footer className="stage-foot">
        <span className={cx('stage-live-hint', (status === 'speaking' || status === 'tracking') && 'is-on')}>
          <i /> {statusHint}
        </span>
        {!session.started ? (
          <span className="stage-foot-tip">
            {defenseMode
              ? '戴好耳机，点「开始答辩」；汇报阶段与演讲模式一样的提词器，讲完自动进入答辩提问、纪要与复盘。'
              : (reciteMode ? '遮好稿件，点「开始背诵」；忘记时不用翻书，停住就会轻声提醒。' : '戴好耳机，点「开始提词」；不用盯着屏幕，正常讲就好。')}
          </span>
        ) : (
          <span className="stage-foot-tip">
            {defenseMode
              ? '汇报阶段正常看题词；讲完最后一句或说出「我的汇报到此结束」会自动进入答辩环节，录音不中断。'
              : (reciteMode ? '按记忆往下背；停住超过阈值，耳朵里会按「首字引子 → 完整句」提醒' : '听到新词就继续跟读；超过阈值没匹配到，耳朵里才会轻轻补一句')}
          </span>
        )}
      </footer>
    </section>
  )
}

// ------------------------------------------------------------------ 演示注入条
function DemoStrip({ active, cueIndex, totalCues, reciteMode, onSpeak, onJump, onParaphrase, onVoice }) {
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
        <span className="demo-voice-label">普通指令</span>
        <span className="demo-voice-group">
          <button type="button" className="demo-chip" onClick={() => onVoice('跳过')} disabled={!active}>「跳过」</button>
          <button type="button" className="demo-chip" onClick={() => onVoice('重来')} disabled={!active}>「重来」</button>
          <button type="button" className="demo-chip" onClick={() => onVoice('停')} disabled={!active}>「停」</button>
        </span>
        {reciteMode && (
          <>
            <span className="demo-voice-label">小爱同学（背诵模式）</span>
            <span className="demo-voice-group">
              <button type="button" className="demo-chip" onClick={() => onVoice('小爱同学，提示一下')} disabled={!active}>「提示一下」</button>
              <button type="button" className="demo-chip" onClick={() => onVoice('小爱同学，重新开始')} disabled={!active}>「重新开始」</button>
              <button type="button" className="demo-chip" onClick={() => onVoice('小爱同学，从第三段开始')} disabled={!active}>「从第三段开始」</button>
            </span>
          </>
        )}
      </div>
    </section>
  )
}

// ------------------------------------------------------------------ 右侧耳返卡
function WhisperCard({ session, status, threshold, resumeInfo, playerState, reciteMode, onReplay }) {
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
    if (last.hint_mode === 'recite') {
      const attempt = last.recite_attempt ? ` · 第 ${last.recite_attempt}/${last.recite_max_attempts || 2} 次` : ''
      sourceLabel = `背诵提示 · ${last.recite_label || '原句直提'}${attempt}`
    } else if (last.hint_mode === 'fixed') sourceLabel = `固定 ${last.hint_chars || 16} 字提示`
    else if (last.hint_mode === 'next_words') sourceLabel = `接下来 ${last.hint_units || last.hint_chars || 16} 词提示`
    else if (last.hint_mode === 'word_by_word') sourceLabel = `逐词提示 · 每次 ${last.hint_units || 2} 词`
    else if (last.hint_mode === 'adaptive') sourceLabel = `语速自适应 · ${last.hint_units || last.hint_chars || 16} 词`
    else if (last.provider === 'llm') sourceLabel = `Qwen 智能提句${last.model ? ` · ${last.model}` : ''}`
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
          <h3>{reciteMode ? '背不出来？耳朵替你翻书' : '平时闭麦，不打扰'}</h3>
          <p>
            {reciteMode
              ? <>点「开始背诵」正常背。忘记或卡住超过 <b>{threshold.toFixed(1)} 秒</b>，耳朵里会先给首字引子，还想不起再补完整句。</>
              : <>戴上耳机，点「开始提词」正常讲。只有你停住超过 <b>{threshold.toFixed(1)} 秒</b>，这里才会轻轻提醒下一句。</>}
          </p>
        </div>
      ) : null}

      {mode === 'listening' ? (
        <div className="whisper-body">
          <h3>{reciteMode ? '正在听你背…' : '正在听你说…'}</h3>
          <p>
            {reciteMode
              ? <>背到哪，跟到哪。记住的部分不会出声；卡顿超过 <b>{threshold.toFixed(1)} 秒</b>，按「首字引子 → 完整句」提醒。</>
              : <>讲到哪，跟到哪。没有卡顿，耳朵里就是安静的。当前阈值 <b>{threshold.toFixed(1)} 秒</b>。</>}
          </p>
        </div>
      ) : null}

      {mode === 'thinking' ? (
        <div className="whisper-body">
          <h3>{reciteMode ? '正在准备背诵提示' : '正在组织下一句'}<span className="whisper-dots"><i /><i /><i /></span></h3>
          <p>{reciteMode ? '从你卡住的位置往后取原稿，先给一小段引子，再按需补全。' : '从原稿截取紧接其后的文字，并合成耳语音频。通常不到 1 秒。'}</p>
        </div>
      ) : null}

      {mode === 'whisper' && last ? (
        <div className="whisper-body whisper-live">
          <span className="whisper-eyebrow">
            {reciteMode
              ? (last.is_repeat ? '仍没想起，耳机里补充提示' : '耳机里轻轻提醒')
              : (last.is_repeat ? '耳机里再次轻轻传来' : '耳机里轻轻传来')}
          </span>
          <p className="whisper-text">“{last.text}”</p>
          <div className="whisper-tags">
            <span className="whisper-source">{sourceLabel}</span>
            <span className="whisper-metrics">
              {last.is_repeat
                ? `${reciteMode ? '仍没想起' : '仍没接上'} · 再提醒 ${last.decision_ms} ms`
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
              <kbd className="btn-kbd btn-kbd-inline">P</kbd>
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
          <h3>{reciteMode ? '已接上 · 耳语后' : '已接上 · 耳语后'} {fmtSeconds((resumeInfo.resumed_after_ms || 0) / 1000)} 秒恢复{reciteMode ? '背诵' : '讲述'}</h3>
          <p>你重新开口的那一刻，耳语自动收起，不抢话。</p>
          <div className="whisper-resume-meta">
            此次停顿共 {fmtSeconds((resumeInfo.total_stall_ms || 0) / 1000)} 秒 · 已继续{reciteMode ? '往下背' : '跟读'}
          </div>
        </div>
      ) : null}

      {mode === 'paused' ? (
        <div className="whisper-body">
          <h3>{reciteMode ? '已暂停背诵，放心休息' : '已暂停，放心聊'}</h3>
          <p>{reciteMode ? '点「继续背诵」或按空格，会从刚才卡住的位置接着来。' : '评委提问或临时交流时不会提词。点「继续提词」，从刚才的位置接着讲。'}</p>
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
          <p>{reciteMode ? '本次背诵完成。可以点「再背一次」巩固一遍，或者回稿本库换一篇材料。' : '本次演讲完成。可以点「再讲一次」再来一遍，或者回稿本库换一篇稿子。'}</p>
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
  session, config, updateConfig, stall, status, requesting, conn, reciteMode, defenseMode,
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
  if (finished) primary = { label: defenseMode ? '汇报已结束' : (reciteMode ? '再背一次' : '再讲一次'), icon: <RotateCcw size={17} />, onClick: onStart, cls: 'btn-primary' }
  else if (paused) primary = { label: requesting ? '正在开启麦克风…' : (reciteMode ? '继续背诵' : '继续提词'), icon: requesting ? <Loader2 size={17} className="spin" /> : <Play size={17} />, onClick: onResume, cls: 'btn-primary' }
  else if (active) primary = defenseMode
    ? { label: '结束汇报 · 进入答辩', icon: <Check size={17} />, onClick: onStop, cls: 'btn-dark' }
    : { label: '暂停', icon: <Pause size={17} />, onClick: onPause, cls: 'btn-dark' }
  else primary = {
    label: requesting ? '正在开启麦克风…' : (!connected ? '连接本地服务中…' : (defenseMode ? '开始答辩' : (reciteMode ? '开始背诵' : '开始提词'))),
    icon: requesting ? <Loader2 size={17} className="spin" /> : <Mic size={17} />,
    onClick: onStart,
    cls: 'btn-primary',
  }
  const primaryDisabled = requesting || !connected || (finished && defenseMode)

  const gaugeState = !active
    ? (finished ? '本场已结束' : '待机')
    : session.holding
      ? '手动停一下'
      : hot ? (reciteMode ? '正在准备提醒' : '已触发耳语') : warm ? '快到了' : '闭麦监听'

  return (
    <section className="control-dock">
      <div className="dock-primary">
        <button type="button" className={cx('btn btn-lg dock-main', primary.cls)} onClick={primary.onClick} disabled={primaryDisabled} title="快捷键：空格">
          {primary.icon} {primary.label}
          <kbd className="btn-kbd btn-kbd-inline">空格</kbd>
        </button>
        {(active || paused) && !defenseMode ? (
          <button type="button" className="btn btn-ghost dock-end" onClick={onStop} title={`结束本次${reciteMode ? '背诵' : '提词'}并查看总结（Ctrl/⌘ + Enter）`}>
            <Square size={13} /> 结束
            <kbd className="btn-kbd btn-kbd-inline">Ctrl↵</kbd>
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
          title="我自己停一下：手动停顿期间不会触发耳语，再次开口自动恢复（H）"
        >
          <Hand size={16} />
          <span>{session.holding ? '已停一下' : '我自己停一下'}</span>
          <kbd className="btn-kbd btn-kbd-corner">H</kbd>
        </button>
        <button type="button" className="dock-tool" onClick={onSkip} disabled={!active} title="跳到下一句（也可以直接说「跳过」，快捷键 S）">
          <SkipForward size={16} />
          <span>跳过</span>
          <kbd className="btn-kbd btn-kbd-corner">S</kbd>
        </button>
        <button type="button" className="dock-tool" onClick={onRestart} disabled={!active} title="回到当前句开头重讲（也可以直接说「重来」，快捷键 R）">
          <RotateCcw size={16} />
          <span>重来</span>
          <kbd className="btn-kbd btn-kbd-corner">R</kbd>
        </button>
      </div>
    </section>
  )
}