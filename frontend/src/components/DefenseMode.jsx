import { useCallback, useEffect, useRef, useState } from 'react'
import {
  AlertTriangle, CheckCircle2, Clock3, FileAudio, History, Loader2, Mic, RefreshCw,
  ShieldCheck, Sparkles, Square, UploadCloud, Users,
} from 'lucide-react'
import { api, wsUrl } from '../lib/api'
import { AudioCapture } from '../lib/audio'
import TranscriptWorkbench from './TranscriptWorkbench'

const PHASES = [
  { id: 'presentation', label: '汇报' },
  { id: 'qa', label: '提问' },
  { id: 'feedback', label: '点评' },
]

const PIPELINE_STEPS = [
  { key: 'transcribing', label: '离线语音转文字' },
  { key: 'speaker', label: '声纹区分发言者' },
  { key: 'reviewing', label: '生成证据复盘' },
  { key: 'minutes', label: '大模型纠错润色' },
]

function fmtClock(ms) {
  const s = Math.max(0, Math.floor((Number(ms) || 0) / 1000))
  const m = Math.floor(s / 60)
  const ss = s % 60
  return `${String(m).padStart(2, '0')}:${String(ss).padStart(2, '0')}`
}

function fmtDate(ts) {
  if (!ts) return '—'
  const d = new Date(ts * 1000)
  return `${d.getMonth() + 1}/${d.getDate()} ${String(d.getHours()).padStart(2, '0')}:${String(d.getMinutes()).padStart(2, '0')}`
}

function sleep(ms) {
  return new Promise((resolve) => window.setTimeout(resolve, ms))
}

export default function DefenseMode({
  script, onToast,
  micDeviceId = '',
  attached = false,
  attachedPhase = 'presentation',
  attachedSid = '',
  attachedEnded = false,
  attachedEndedInfo = null,
  attachedPresenter = null,
  attachedStartedAtMs = 0,
  attachedAutoNotice = '',
  attachedLevel = 0,
  attachedLastWhisper = null,
  attachedCues = [],
  attachedAlign = null,
  onAttachedPhase,
  onAttachedEnd,
  onAttachedRestart,
}) {
  const [phase, setPhase] = useState('idle') // idle | recording | ending | ended
  const [elapsedMs, setElapsedMs] = useState(0)
  const [level, setLevel] = useState(0)
  const [consent, setConsent] = useState(true)
  const [activeSid, setActiveSid] = useState('')
  const [activePhase, setActivePhase] = useState('presentation')
  const [endedInfo, setEndedInfo] = useState(null)
  const [pipeline, setPipeline] = useState({ stage: '', progress: 0, error: '', runId: '', sid: '' })
  const [sessions, setSessions] = useState([])
  const [workbench, setWorkbench] = useState({ open: false, sid: '' })
  const [err, setErr] = useState('')
  const [capInfo, setCapInfo] = useState(null)
  const [cues, setCues] = useState([])
  const [alignInfo, setAlignInfo] = useState({ cue_index: 0, overall_progress: 0, pos: 0 })
  const [presenterInfo, setPresenterInfo] = useState(null)
  const [lastWhisper, setLastWhisper] = useState(null)
  const [autoNotice, setAutoNotice] = useState('')
  const [attachedElapsed, setAttachedElapsed] = useState(0)
  const [attachedStopping, setAttachedStopping] = useState(false)
  const [historyOpen, setHistoryOpen] = useState(false)

  useEffect(() => {
    if (!attached) return undefined
    if (attachedEnded) {
      setAttachedStopping(false)
      return undefined
    }
    const update = () => {
      if (attachedStartedAtMs > 0) setAttachedElapsed(Math.max(0, Date.now() - attachedStartedAtMs))
    }
    update()
    const t = window.setInterval(update, 250)
    return () => window.clearInterval(t)
  }, [attached, attachedEnded, attachedStartedAtMs])

  useEffect(() => {
    if (attachedEnded) setAttachedStopping(false)
  }, [attachedEnded])

  const wsRef = useRef(null)
  const capRef = useRef(null)
  const timerRef = useRef(null)
  const startedAtRef = useRef(0)
  const activeSidRef = useRef('')
  const phaseRef = useRef('idle')
  const endedRef = useRef(false)
  const aliveRef = useRef(true)
  const whisperAudioRef = useRef(null)
  const autoNoticeTimerRef = useRef(null)

  useEffect(() => {
    activeSidRef.current = activeSid
  }, [activeSid])
  useEffect(() => {
    phaseRef.current = phase
  }, [phase])

  const refreshSessions = useCallback(async () => {
    try {
      const r = await api.defenseSessions()
      setSessions(r.sessions || [])
    } catch (e) { /* 历史列表失败不阻断录音 */ }
  }, [])

  useEffect(() => {
    aliveRef.current = true
    refreshSessions()
    api.offlineCapability().then(setCapInfo).catch(() => setCapInfo(null))
    return () => {
      aliveRef.current = false
      if (timerRef.current) window.clearInterval(timerRef.current)
      if (autoNoticeTimerRef.current) window.clearTimeout(autoNoticeTimerRef.current)
      if (whisperAudioRef.current) { try { whisperAudioRef.current.pause() } catch (e) { /* ignore */ } whisperAudioRef.current = null }
      if (capRef.current) { try { capRef.current.stop() } catch (e) { /* ignore */ } }
      if (wsRef.current) { try { wsRef.current.close() } catch (e) { /* ignore */ } }
    }
  }, [refreshSessions])

  const ensureWs = useCallback(() => new Promise((resolve, reject) => {
    const cur = wsRef.current
    if (cur && cur.readyState === WebSocket.OPEN) { resolve(cur); return }
    if (cur && cur.readyState === WebSocket.CONNECTING) {
      cur.addEventListener('open', () => resolve(cur), { once: true })
      cur.addEventListener('error', () => reject(new Error('WebSocket 连接失败')), { once: true })
      return
    }
    const ws = new WebSocket(wsUrl(script.id))
    wsRef.current = ws
    const failTimer = window.setTimeout(() => reject(new Error('WebSocket 连接超时')), 6000)
    ws.onopen = () => { window.clearTimeout(failTimer); resolve(ws) }
    ws.onerror = () => { window.clearTimeout(failTimer); reject(new Error('WebSocket 连接失败')) }
    ws.onclose = () => {
      if (aliveRef.current && phaseRef.current === 'recording') {
        setErr('与后端的连接已断开；录音已保存在本地临时分段，可重新连接后继续或结束会话')
      }
    }
    ws.onmessage = (ev) => {
      try {
        const msg = JSON.parse(ev.data)
        if (msg.type === 'session_state') {
          if (Array.isArray(msg.cues)) setCues(msg.cues)
          if (msg.align) setAlignInfo(msg.align)
        } else if (msg.type === 'align') {
          setAlignInfo({
            pos: msg.pos, cue_index: msg.cue_index, cue_offset: msg.cue_offset,
            cue_progress: msg.cue_progress, overall_progress: msg.overall_progress,
            finished: msg.finished,
          })
        } else if (msg.type === 'whisper') {
          const w = { id: msg.id, text: msg.text || '', audio_url: msg.audio_url || '', cue_index: msg.cue_index, is_repeat: msg.is_repeat }
          setLastWhisper(w)
          if (w.audio_url && aliveRef.current) {
            try {
              if (whisperAudioRef.current) whisperAudioRef.current.pause()
              const audio = new Audio(w.audio_url)
              whisperAudioRef.current = audio
              audio.play().catch(() => {})
            } catch (e) { /* 浏览器阻止自动播放时保留文字提示 */ }
          }
        } else if (msg.type === 'whisper_cancel' || msg.type === 'end_phrase_kws' || msg.type === 'end_phrase_detected') {
          if (whisperAudioRef.current) { try { whisperAudioRef.current.pause() } catch (e) { /* ignore */ } }
          if (msg.type === 'end_phrase_kws' && onToast) onToast('KWS 已识别结束口令，立即停播并切入答辩问答')
        } else if (msg.type === 'defense_state') {
          if (msg.session_id) setActiveSid(msg.session_id)
          if (msg.phase) setActivePhase(msg.phase)
          if (msg.presenter_voiceprint && msg.presenter_voiceprint.locked) setPresenterInfo(msg.presenter_voiceprint)
          if (msg.auto && msg.message) {
            setAutoNotice(msg.message)
            if (autoNoticeTimerRef.current) window.clearTimeout(autoNoticeTimerRef.current)
            autoNoticeTimerRef.current = window.setTimeout(() => setAutoNotice(''), 6000)
            if (onToast) onToast(msg.message)
          }
          if (msg.ended) {
            if (endedRef.current) return
            endedRef.current = true
            setPhase('ended')
            setEndedInfo({
              session_id: msg.session_id,
              duration_ms: msg.duration_ms || 0,
              recording_status: msg.recording_status || {},
            })
            setElapsedMs(msg.duration_ms || 0)
            if (whisperAudioRef.current) { try { whisperAudioRef.current.pause() } catch (e) { /* ignore */ } whisperAudioRef.current = null }
            if (capRef.current) { try { capRef.current.stop() } catch (e) { /* ignore */ } capRef.current = null }
            if (timerRef.current) { window.clearInterval(timerRef.current); timerRef.current = null }
            runPipelineRef.current?.(msg.session_id)
          }
          if (msg.error) setErr(msg.error)
        } else if (msg.type === 'error') {
          setErr(msg.message || '后端返回错误')
        }
      } catch (e) { /* ignore malformed */ }
    }
  }), [script.id, onToast])

  const runPipeline = useCallback(async (sid) => {
    if (!sid) return
    setPipeline({ stage: 'transcribing', progress: 0, error: '', runId: '', sid })
    try {
      let job = await api.offlineTranscribe(sid)
      while (job && ['queued', 'processing'].includes(job.status)) {
        if (!aliveRef.current) return
        setPipeline((p) => ({ ...p, stage: job.stage || 'transcribing', progress: job.progress || 0 }))
        await sleep(900)
        job = await api.offlineJob(job.job_id)
      }
      if (!job || job.status !== 'completed') {
        throw new Error((job && (job.error_message || job.error_code)) || '离线转写未完成')
      }
      if (!aliveRef.current) return
      setPipeline((p) => ({ ...p, stage: 'speaker', progress: 0.85 }))
      const tr = await api.offlineTranscript(sid, job.run_id || '')
      const rid = tr.selected_run_id || job.run_id
      if (!rid) throw new Error('转写完成但没有生成版本')
      setPipeline((p) => ({ ...p, stage: 'reviewing', progress: 0.92, runId: rid }))
      try { await api.offlineGenerateReview(rid) } catch (e) { /* 规则复盘失败不阻断纪要 */ }
      if (!aliveRef.current) return
      setPipeline((p) => ({ ...p, stage: 'minutes', progress: 0.96, runId: rid }))
      await api.offlineGenerateMinutes(rid, false)
      if (!aliveRef.current) return
      setPipeline({ stage: 'done', progress: 1, error: '', runId: rid, sid })
      refreshSessions()
    } catch (e) {
      if (!aliveRef.current) return
      setPipeline({ stage: 'error', progress: 0, error: e.message || '离线处理失败', runId: '', sid })
    }
  }, [refreshSessions])

  const runPipelineRef = useRef(null)
  useEffect(() => { runPipelineRef.current = runPipeline }, [runPipeline])

  const attachedPipelineRef = useRef('')
  useEffect(() => {
    if (!attached || !attachedEnded) return
    const sid = (attachedEndedInfo && attachedEndedInfo.session_id) || attachedSid
    if (!sid || attachedPipelineRef.current === sid) return
    attachedPipelineRef.current = sid
    runPipelineRef.current?.(sid)
  }, [attached, attachedEnded, attachedEndedInfo, attachedSid])

  const start = async () => {
    setErr('')
    if (!consent) { setErr('请先勾选“已获得现场录音授权”再开始答辩'); return }
    try {
      let effectiveMicId = micDeviceId || ''
      if (!effectiveMicId) {
        try {
          const saved = JSON.parse(localStorage.getItem('ear_ui') || '{}')
          if (saved && typeof saved.micDeviceId === 'string') effectiveMicId = saved.micDeviceId
        } catch (e) { /* ignore */ }
      }
      const stream = await AudioCapture.requestStream(effectiveMicId)
      const ws = await ensureWs()
      endedRef.current = false
      setEndedInfo(null)
      setPipeline({ stage: '', progress: 0, error: '', runId: '', sid: '' })
      setElapsedMs(0)
      setActivePhase('presentation')
      setAlignInfo({ cue_index: 0, overall_progress: 0, pos: 0 })
      setPresenterInfo(null)
      setLastWhisper(null)
      setAutoNotice('')
      const cap = new AudioCapture({
        onChunk: (buf) => {
          const sock = wsRef.current
          if (sock && sock.readyState === WebSocket.OPEN) sock.send(buf)
        },
        onLevel: (lv) => setLevel(lv),
      })
      await cap.start(stream)
      capRef.current = cap
      ws.send(JSON.stringify({
        type: 'defense_session', action: 'start',
        recording_enabled: true, consent_ok: true,
        title: `${script.title} · 答辩`,
      }))
      startedAtRef.current = performance.now()
      setPhase('recording')
      if (timerRef.current) window.clearInterval(timerRef.current)
      timerRef.current = window.setInterval(() => {
        setElapsedMs(performance.now() - startedAtRef.current)
      }, 200)
    } catch (e) {
      setErr(e.message || '无法开始录音，请检查麦克风权限')
    }
  }

  const stop = async () => {
    if (phase !== 'recording') return
    setErr('')
    setPhase('ending')
    if (capRef.current) { try { capRef.current.stop() } catch (e) { /* ignore */ } capRef.current = null }
    setLevel(0)
    if (timerRef.current) { window.clearInterval(timerRef.current); timerRef.current = null }
    try {
      const ws = wsRef.current
      if (!ws || ws.readyState !== WebSocket.OPEN) throw new Error('后端连接已断开，无法结束当前答辩会话')
      ws.send(JSON.stringify({ type: 'defense_session', action: 'end' }))
    } catch (e) {
      setErr(e.message || '结束答辩失败')
      setPhase('recording')
    }
  }

  const setPhaseMode = (p) => {
    setActivePhase(p)
    if (attached) {
      if (onAttachedPhase) onAttachedPhase(p)
      return
    }
    const ws = wsRef.current
    if (phase === 'recording' && ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify({ type: 'defense_session', action: 'phase', phase: p }))
    }
  }

  const openWorkbench = (sid) => setWorkbench({ open: true, sid: sid || '' })

  const effPhase = attached
    ? (attachedEnded ? 'ended' : (attachedStopping ? 'ending' : 'recording'))
    : phase
  const effActiveSid = attached ? (attachedSid || (attachedEndedInfo && attachedEndedInfo.session_id) || '') : activeSid
  const effActivePhase = attached ? (attachedPhase || 'presentation') : activePhase
  const effEndedInfo = attached ? attachedEndedInfo : endedInfo
  const effElapsed = attached
    ? (attachedEnded ? ((attachedEndedInfo && attachedEndedInfo.duration_ms) || attachedElapsed) : attachedElapsed)
    : elapsedMs
  const effLevel = attached ? attachedLevel : level
  const effPresenter = attached ? attachedPresenter : presenterInfo
  const effLastWhisper = attached ? attachedLastWhisper : lastWhisper
  const effAutoNotice = attached ? attachedAutoNotice : autoNotice

  const running = effPhase === 'recording'
  const stepIndex = PIPELINE_STEPS.findIndex((s) => s.key === pipeline.stage)
  const pipelineBusy = ['transcribing', 'speaker', 'reviewing', 'minutes', 'starting', 'loading', 'vad', 'loading_models', 'asr', 'punc'].includes(pipeline.stage)
  const cueList = attached
    ? ((attachedCues && attachedCues.length) ? attachedCues : (script?.cues || []))
    : (cues.length ? cues : (script?.cues || []))
  const effAlign = attached ? (attachedAlign || {}) : alignInfo
  const activeCueIndex = Math.max(0, Math.min(Math.max(0, cueList.length - 1), Number(effAlign?.cue_index) || 0))
  const currentCue = cueList[activeCueIndex]
  const nextCue = cueList[activeCueIndex + 1]
  const overallPct = Math.max(0, Math.min(100, Math.round((Number(effAlign?.overall_progress) || 0) * 100)))

  return (
    <div className="defense-mode defense-compact">
      <header className="defense-bar">
        <div className="defense-bar-title">
          <span className="defense-bar-icon"><ShieldCheck size={18} /></span>
          <div>
            <h2>{attached ? '答辩环节 · 提问与点评' : '答辩模式'}</h2>
            <p>{script?.title || '未选择答辩稿'}{attached ? ' · 汇报已结束，录音继续，结束后自动生成纪要' : ' · 汇报阶段与演讲共用同一套提词台'}</p>
          </div>
        </div>
        <div className="defense-bar-actions">
          {effPresenter && effPresenter.locked ? (
            <span className="defense-vp-chip is-locked"><ShieldCheck size={12} /> 主讲人声纹已建模</span>
          ) : running ? (
            <span className="defense-vp-chip"><Loader2 size={12} className="spin" /> 主讲人声纹建模中</span>
          ) : null}
          <button type="button" className="btn btn-sm btn-ghost" onClick={() => setHistoryOpen((v) => !v)}>
            <History size={14} /> 历史记录{sessions.length ? ` (${sessions.length})` : ''}
          </button>
          <button type="button" className="btn btn-sm btn-ghost" onClick={() => openWorkbench(effActiveSid || (effEndedInfo && effEndedInfo.session_id) || '')}>
            <FileAudio size={14} /> 纪要工作台
          </button>
        </div>
      </header>

      {err ? <div className="defense-alert"><AlertTriangle size={15} /> {err}</div> : null}
      {effAutoNotice ? <div className="defense-auto-notice" role="status"><Sparkles size={15} /> {effAutoNotice}</div> : null}

      <section className={`defense-console ${running ? 'is-recording' : ''}`}>
        <div className="defense-console-head">
          <div className="defense-status-line">
            <span className={`defense-dot ${running ? 'is-on' : ''}`} />
            <b>{running ? (effActivePhase === 'presentation' ? '正在录音 · 汇报中' : effActivePhase === 'feedback' ? '正在录音 · 老师点评' : '正在录音 · 老师提问') : effPhase === 'ending' ? '正在保存录音…' : effPhase === 'ended' ? '答辩录音已结束' : '准备开始答辩'}</b>
            <span className="defense-timer"><Clock3 size={15} /> {fmtClock(effElapsed)}</span>
          </div>
          {running ? (
            <div className="defense-phase-row">
              {PHASES.map((p) => (
                <button key={p.id} type="button" className={`defense-phase-btn ${effActivePhase === p.id ? 'is-on' : ''}`}
                  onClick={() => setPhaseMode(p.id)}>{p.label}</button>
              ))}
            </div>
          ) : null}
        </div>

        {running ? <div className="defense-level"><i style={{ width: `${Math.round((effLevel || 0) * 100)}%` }} /></div> : null}

        {!running && !attached && effPhase !== 'ended' ? (
          <div className="defense-consent-row">
            <label className="defense-consent">
              <input type="checkbox" checked={consent} onChange={(e) => setConsent(e.target.checked)} />
              已获得现场录音授权，仅在本机录音并用于本次答辩复盘
            </label>
            {capInfo && !capInfo.available ? (
              <span className="defense-cap-warn"><AlertTriangle size={13} /> 离线转写不可用：{capInfo.message || capInfo.code}</span>
            ) : (
              <span className="defense-cap-ok"><CheckCircle2 size={13} /> 本地离线转写与声纹就绪 · 仅保存在本机</span>
            )}
          </div>
        ) : null}

        <div className="defense-controls">
          {running ? (
            attached ? (
              <button type="button" className="btn defense-btn-stop" disabled={attachedStopping}
                onClick={() => { setAttachedStopping(true); if (onAttachedEnd) onAttachedEnd() }}>
                {attachedStopping ? <Loader2 size={16} className="spin" /> : <Square size={16} fill="currentColor" />}
                {attachedStopping ? '正在保存答辩录音…' : '结束答辩并生成纪要'}
              </button>
            ) : (
              <button type="button" className="btn defense-btn-stop" onClick={stop} disabled={phase === 'ending'}>
                <Square size={16} fill="currentColor" /> 结束答辩并生成纪要
              </button>
            )
          ) : effPhase === 'ending' ? (
            <button type="button" className="btn defense-btn-start" disabled><Loader2 size={16} className="spin" /> 正在保存录音…</button>
          ) : attached ? (
            <button type="button" className="btn defense-btn-start" onClick={() => { if (onAttachedRestart) onAttachedRestart() }}>
              <Mic size={17} /> 再来一场答辩
            </button>
          ) : (
            <button type="button" className="btn defense-btn-start" onClick={start}>
              <Mic size={17} /> {phase === 'ended' ? '开始下一场答辩' : '开始答辩录音'}
            </button>
          )}
          {running && attached ? <span className="defense-control-tip">可随时切换上方阶段；录音与汇报阶段连续不中断</span> : null}
        </div>

        {!running && effPhase !== 'ended' ? (
          <div className="defense-flow-mini">
            {PIPELINE_STEPS.map((s, i) => <span key={s.key}><i>{i + 1}</i>{s.label.replace('离线', '').replace('生成证据', '').replace('大模型', '模型')}</span>)}
          </div>
        ) : null}
      </section>

      {attached && running ? (
        <div className="defense-qa-strip">
          <Users size={15} />
          <span>答辩提问与点评进行中：系统会按汇报阶段逐步建模的主讲人声纹，自动确认<b>主讲人（学生）</b>与<b>评委（教师）</b>，结束后分别写入纪要与转写记录。</span>
        </div>
      ) : null}

      {running && !attached && effActivePhase === 'presentation' ? (
        <section className="defense-script-card defense-script-mini">
          <div className="defense-script-head">
            <h4><FileAudio size={15} /> 演讲稿 · 同步提词</h4>
            <span className="tw-muted">进度 {overallPct}%</span>
          </div>
          <div className="defense-script-body">
            <div className="defense-cue-now">
              <span className="defense-cue-tag">当前句 · 第 {activeCueIndex + 1}/{Math.max(1, cueList.length)} 句</span>
              <p>{currentCue?.text || '等待开始汇报…'}</p>
            </div>
            {nextCue ? <div className="defense-cue-next"><span>下一句</span><p>{nextCue.text}</p></div> : null}
            {lastWhisper?.text ? <div className="defense-whisper-live"><span><Sparkles size={13} /> 耳返提词</span><p>{lastWhisper.text}</p></div> : null}
          </div>
        </section>
      ) : null}

      {effPhase === 'ended' && effEndedInfo ? (
        <section className="defense-result-card defense-result-compact">
          <div className="defense-result-head">
            <div>
              <h3><CheckCircle2 size={18} /> 录音已保存 · {fmtClock(effEndedInfo.duration_ms)}</h3>
              <p className="tw-muted">会话 {effEndedInfo.session_id} · 本地文件 recording.wav</p>
            </div>
            <button type="button" className="btn btn-sm btn-dark" onClick={() => openWorkbench(effEndedInfo.session_id)}>
              <Users size={14} /> 打开答辩复盘工作台
            </button>
          </div>
          <div className="defense-pipeline">
            {PIPELINE_STEPS.map((s, i) => {
              const done = pipeline.stage === 'done' || (stepIndex > i && stepIndex >= 0)
              const active = pipeline.stage === s.key || (s.key === 'transcribing' && ['starting', 'loading', 'vad', 'loading_models', 'asr', 'punc'].includes(pipeline.stage))
              return (
                <div key={s.key} className={`defense-step ${done ? 'is-done' : ''} ${active ? 'is-active' : ''}`}>
                  <span className="defense-step-icon">{done ? <CheckCircle2 size={15} /> : active ? <Loader2 size={15} className="spin" /> : i + 1}</span>
                  <span>{s.label}</span>
                </div>
              )
            })}
          </div>
          {pipelineBusy ? (
            <div className="defense-progress">
              <div className="tw-progress"><i style={{ width: `${Math.round((pipeline.progress || 0) * 100)}%` }} /></div>
              <span className="tw-muted">正在自动处理：{pipeline.stage === 'minutes' ? '正在调用本地大模型校正术语并生成结构化纪要…' : '请稍候，原始录音已安全保存'}</span>
            </div>
          ) : null}
          {pipeline.stage === 'done' ? (
            <div className="defense-done-row">
              <span><CheckCircle2 size={15} /> 离线转写、声纹区分与智能答辩纪要已生成</span>
              <button type="button" className="btn btn-sm btn-primary" onClick={() => openWorkbench(effEndedInfo.session_id)}>查看答辩纪要</button>
            </div>
          ) : null}
          {pipeline.stage === 'error' ? (
            <div className="defense-pipeline-err">
              <span><AlertTriangle size={14} /> 自动处理未完成：{pipeline.error}</span>
              <button type="button" className="btn btn-sm btn-ghost" onClick={() => runPipeline(effEndedInfo.session_id)}>
                <RefreshCw size={13} /> 重试离线处理
              </button>
            </div>
          ) : null}
        </section>
      ) : null}

      {historyOpen ? (
        <section className="defense-history defense-history-compact">
          <div className="defense-history-head">
            <h4><History size={16} /> 历史答辩记录</h4>
            <button type="button" className="btn btn-sm btn-ghost" onClick={refreshSessions}><RefreshCw size={13} /> 刷新</button>
          </div>
          {!sessions.length ? (
            <div className="defense-history-empty">还没有答辩记录，结束第一场答辩后会自动出现在这里。</div>
          ) : (
            <div className="defense-history-list">
              {sessions.map((s) => (
                <div key={s.session_id} className="defense-history-item">
                  <div className="defense-history-info">
                    <b>{s.title || '未命名答辩'}</b>
                    <span className="tw-muted">{fmtDate(s.created_at)} · {fmtClock(s.duration_ms || 0)} · {s.session_status}</span>
                  </div>
                  <div className="defense-history-actions">
                    {s.recording_status === 'completed' || s.recording_status === 'disabled' ? (
                      <a className="btn btn-sm btn-ghost" href={api.defenseAudioUrl(s.session_id)} download>下载 WAV</a>
                    ) : null}
                    <button type="button" className="btn btn-sm btn-primary" onClick={() => openWorkbench(s.session_id)}>
                      <UploadCloud size={13} /> 转写 / 复盘 / 纪要
                    </button>
                  </div>
                </div>
              ))}
            </div>
          )}
        </section>
      ) : null}

      {workbench.open ? (
        <TranscriptWorkbench
          initialSessionId={workbench.sid}
          onClose={() => { setWorkbench({ open: false, sid: '' }); refreshSessions(); if (onToast) onToast('已返回答辩模式') }}
          onSessionDeleted={(sid, deleteAudio) => {
            if (deleteAudio && (effActiveSid === sid || (effEndedInfo && effEndedInfo.session_id === sid))) {
              setActiveSid('')
              setEndedInfo(null)
              setPhase('idle')
            }
            refreshSessions()
          }}
        />
      ) : null}
    </div>
  )
}
