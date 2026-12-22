import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import {
  AlertTriangle, ChevronRight, Download, FileAudio, FileText, Loader2, RefreshCw,
  RotateCcw, Search, Trash2, X, XCircle, PlayCircle, Cpu, Check,
} from 'lucide-react'
import { api } from '../lib/api'
import { fmtMs } from '../lib/format'
import TranscriptSegment from './TranscriptSegment'
import SpeakerPanel from './SpeakerPanel'
import ReviewPanel from './ReviewPanel'

const STAGE_LABELS = {
  queued: '排队中', waiting_realtime: '实时答辩优先 · 排队等待', starting: '启动离线 worker',
  loading: '读取并校验录音', vad: 'VAD 语音分段', loading_models: '加载本地模型',
  asr: '语音识别（Paraformer）', punc: '标点/术语校正（交由大模型）', speaker: '声纹嵌入与说话人聚类',
  done: '已完成', paused_for_realtime: '已暂停：让出 CPU 给实时答辩',
  resuming_after_realtime: '实时答辩结束，恢复处理', failed: '失败', cancelled: '已取消',
}

const ROLE_LABELS = { unknown: '待自动确认', student: '学生', teacher: '教师', other: '其他' }

function fmtTime(ts) {
  if (!ts) return '—'
  const d = new Date(ts * 1000)
  return `${d.getMonth() + 1}/${d.getDate()} ${String(d.getHours()).padStart(2, '0')}:${String(d.getMinutes()).padStart(2, '0')}`
}

function downloadBlob(blob, name) {
  const url = URL.createObjectURL(blob)
  const a = document.createElement('a')
  a.href = url
  a.download = name
  document.body.appendChild(a)
  a.click()
  a.remove()
  setTimeout(() => URL.revokeObjectURL(url), 3000)
}

export default function TranscriptWorkbench({ initialSessionId = '', onClose, onSessionDeleted }) {
  const [sessions, setSessions] = useState([])
  const [cap, setCap] = useState(null)
  const [sessionId, setSessionId] = useState(initialSessionId || '')
  const [data, setData] = useState(null)
  const [runId, setRunId] = useState('')
  const [loading, setLoading] = useState(false)
  const [job, setJob] = useState(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [notice, setNotice] = useState('')
  const [filter, setFilter] = useState({ speaker: 'all', role: 'all', flagged: false, edited: false, q: '' })
  const [playingId, setPlayingId] = useState('')
  const [currentMs, setCurrentMs] = useState(0)
  const [terms, setTerms] = useState([])
  const [termSources, setTermSources] = useState([])
  const [termDraft, setTermDraft] = useState({ term: '', aliases: '', domain: '' })
  const [correctionStatus, setCorrectionStatus] = useState(null)
  const audioRef = useRef(null)

  const refreshTerms = useCallback(async () => {
    try { const r = await api.termsList(); setTerms(r.terms || []); setTermSources(r.sources || []) } catch (e) { /* 术语库加载失败不阻断工作台 */ }
  }, [])

  const refreshSessions = useCallback(async () => {
    try {
      const r = await api.defenseSessions()
      const list = r.sessions || []
      setSessions(list)
      return list
    } catch (e) {
      setError(e.message || '会话列表加载失败')
      return []
    }
  }, [])

  const loadTranscript = useCallback(async (sid, rid = '') => {
    if (!sid) { setData(null); return }
    setLoading(true)
    try {
      const res = await api.offlineTranscript(sid, rid)
      setData(res)
      setRunId(res.selected_run_id || '')
      const lj = res.latest_job
      if (lj && (['queued', 'processing'].includes(lj.status) || res.runs.length === 0)) setJob(lj)
      else setJob(null)
      setError('')
    } catch (e) {
      setError(e.message || '转写数据加载失败')
      setData(null)
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => {
    let alive = true
    refreshSessions().then((list) => {
      if (alive && !initialSessionId && list.length > 0) {
        const firstId = list[0].session_id
        setSessionId(firstId)
        loadTranscript(firstId)
      }
    })
    refreshTerms()
    api.offlineCapability().then(setCap).catch(() => setCap({ available: false, message: '能力状态查询失败' }))
    api.correctionStatus().then(setCorrectionStatus).catch(() => setCorrectionStatus(null))
    if (initialSessionId) loadTranscript(initialSessionId)
    return () => { alive = false }
  }, []) // eslint-disable-line react-hooks/exhaustive-deps

  // 进行中的任务轮询
  const jobActive = job && ['queued', 'processing'].includes(job.status)
  useEffect(() => {
    if (!jobActive || !job || !sessionId) return undefined
    let alive = true
    let timer = null
    const tick = async () => {
      try {
        const j = await api.offlineJob(job.job_id)
        if (!alive) return
        setJob(j)
        if (j.status === 'completed') {
          setNotice('离线转写完成，已生成新版本')
          await loadTranscript(sessionId, j.run_id || '')
          return
        }
        if (['failed', 'cancelled'].includes(j.status)) {
          await loadTranscript(sessionId)
          return
        }
      } catch (e) { /* 单次轮询失败继续重试 */ }
      if (alive) timer = setTimeout(tick, 900)
    }
    timer = setTimeout(tick, 500)
    return () => { alive = false; if (timer) clearTimeout(timer) }
  }, [job?.job_id, job?.status, jobActive, sessionId, loadTranscript])

  const selectSession = (sid) => {
    setSessionId(sid); setRunId(''); setJob(null); setError(''); setNotice(''); setData(null)
    setPlayingId('')
    loadTranscript(sid)
  }

  const startTranscribe = async (force = false) => {
    if (!sessionId) return
    setError(''); setNotice(''); setBusy(true)
    try {
      const j = await api.offlineTranscribe(sessionId, force)
      setJob(j)
      if (j.deduplicated && j.status === 'completed') {
        setNotice('已有相同音频与模型版本的转写结果，直接返回原任务（未重复推理）')
        await loadTranscript(sessionId, j.run_id || '')
      } else if (j.deduplicated) {
        setNotice('已有任务进行中，已返回原任务')
      }
      refreshSessions()
    } catch (e) {
      setError(e.message || '提交离线转写失败')
      if (e.code === 'model_unavailable') api.offlineCapability().then(setCap).catch(() => {})
    } finally { setBusy(false) }
  }

  const cancelJob = async () => {
    if (!job) return
    setBusy(true); setError('')
    try { setJob(await api.offlineCancelJob(job.job_id)) } catch (e) { setError(e.message) } finally { setBusy(false) }
  }

  const retryJob = async () => {
    if (!job) return
    setBusy(true); setError(''); setNotice('')
    try {
      const j = await api.offlineRetryJob(job.job_id)
      setJob(j); refreshSessions()
    } catch (e) { setError(e.message) } finally { setBusy(false) }
  }

  const runAction = async (fn, okMsg) => {
    setBusy(true); setError('')
    try { await fn(); setNotice(okMsg); await loadTranscript(sessionId, runId) } catch (e) { setError(e.message || '操作失败') } finally { setBusy(false) }
  }

  const editSegment = (seg, patch) => runAction(
    () => api.offlineEditSegment(runId, seg.segment_id, patch), '已保存人工修订')
  const undoSegment = (seg) => runAction(
    () => api.offlineUndoSegment(runId, seg.segment_id), '已撤销该分段最近一次修订')
  const renameSpeaker = (cid, name) => runAction(
    () => api.offlineEditSpeaker(runId, cid, { display_name: name }), '已重命名说话人')
  const mergeSpeaker = (cid, target) => runAction(
    () => api.offlineEditSpeaker(runId, cid, { merged_into: target }), '已合并说话人簇')
  const undoSpeaker = (cid) => runAction(
    () => api.offlineUndoSpeaker(runId, cid), '已撤销说话人最近一次修订')
  const generateSuggestions = () => runAction(
    () => api.offlineGenerateSuggestions(runId), '已生成纠错建议（仅候选，未自动修改模型原文）')
  const acceptSuggestion = (sug) => {
    const payload = {}
    if (sug.requires_fact_change_confirmation) {
      const msg = `${sug.fact_change_warning || '该建议可能改变事实含义，确认前请核对原始录音。'}\n\n确定已核对原声并接受该高风险建议吗？系统不会自动应用。`
      if (!window.confirm(msg)) return
      payload.confirm_fact_change = true
    }
    return runAction(
      () => api.offlineAcceptSuggestion(sug.suggestion_id, payload), '已接受建议并写入人工修订记录')
  }
  const rejectSuggestion = (sug) => runAction(
    () => api.offlineRejectSuggestion(sug.suggestion_id), '已拒绝该建议')
  const undoSuggestion = (sug) => runAction(
    () => api.offlineUndoSuggestion(sug.suggestion_id), '已撤销接受，恢复待确认状态')
  const addTerm = async () => {
    if (!termDraft.term.trim()) return
    setBusy(true); setError(''); setNotice('')
    try {
      const aliases = termDraft.aliases.split(/[,，、]/).map((x) => x.trim()).filter(Boolean)
      await api.offlineAddTerm({ term: termDraft.term.trim(), aliases, domain: termDraft.domain.trim() })
      setTermDraft({ term: '', aliases: '', domain: '' })
      setNotice('已写入手工术语（来源：manual）')
      await refreshTerms()
    } catch (e) { setError(e.message || '添加术语失败') } finally { setBusy(false) }
  }
  const toggleTerm = async (term) => {
    setBusy(true); setError('')
    try { await api.offlineUpdateTerm(term.term_id, { enabled: !term.enabled }); await refreshTerms() } catch (e) { setError(e.message || '更新术语失败') } finally { setBusy(false) }
  }

  const exportRun = async (format) => {
    setError('')
    try {
      const blob = await api.offlineExport(runId, format)
      downloadBlob(blob, `earwhisper_${sessionId}_${runId}.${format === 'md' ? 'md' : 'json'}`)
      setNotice(`已导出 ${format.toUpperCase()}`)
    } catch (e) { setError(e.message || '导出失败') }
  }

  const deleteSession = async (deleteAudio) => {
    const msg = deleteAudio
      ? '将删除该会话的录音 WAV、实时记录、离线转写版本与人工修订，且无法恢复。确定继续？'
      : '仅移除会话记录与离线转写数据；录音 WAV 文件将保留在磁盘上。确定继续？'
    if (!window.confirm(msg)) return
    setBusy(true); setError('')
    try {
      await api.deleteDefenseSession(sessionId, deleteAudio)
      setData(null); setRunId(''); setJob(null); setNotice(deleteAudio ? '已删除会话与录音' : '已移除记录（保留录音文件）')
      await refreshSessions()
      if (onSessionDeleted) onSessionDeleted(sessionId, deleteAudio)
    } catch (e) { setError(e.message || '删除失败') } finally { setBusy(false) }
  }

  const detail = data && data.run
  const run = detail && detail.run
  const speakers = (detail && detail.speakers) || []
  const segments = (detail && detail.segments) || []
  const activeSpeakers = useMemo(() => speakers.filter((s) => !s.is_merged), [speakers])
  const filtered = useMemo(() => segments.filter((s) => {
    if (filter.speaker !== 'all' && (s.speaker_cluster || 'none') !== filter.speaker) return false
    if (filter.role !== 'all' && s.role !== filter.role) return false
    if (filter.flagged && !(s.quality_flags || []).length) return false
    if (filter.edited && !(s.edited_fields || []).length) return false
    if (filter.q.trim() && !(`${s.text} ${s.raw_text}`.toLowerCase().includes(filter.q.trim().toLowerCase()))) return false
    return true
  }), [segments, filter])

  const playSegment = (seg) => {
    const a = audioRef.current
    if (!a) return
    if (playingId === seg.segment_id && !a.paused) { a.pause(); setPlayingId(''); return }
    a.currentTime = Math.max(0, (seg.wav_start_ms || 0) / 1000)
    setPlayingId(seg.segment_id)
    a.play().catch(() => { setPlayingId(''); setError('音频播放失败，请确认录音文件存在') })
  }

  const onTimeUpdate = () => {
    const a = audioRef.current
    if (!a) return
    const ms = a.currentTime * 1000
    setCurrentMs(ms)
    if (!playingId) return
    const seg = segments.find((s) => s.segment_id === playingId)
    if (seg && ms >= (seg.wav_end_ms || 0)) { a.pause(); setPlayingId('') }
  }

  const summary = (run && run.summary) || {}
  const audioMeta = summary.audio || {}
  const quality = summary.quality || {}
  const timings = summary.timings || {}
  const selectedSession = sessions.find((s) => s.session_id === sessionId)
  const jobRunning = job && ['queued', 'processing'].includes(job.status)

  return (
    <div className="tw-overlay" onMouseDown={(e) => { if (e.target === e.currentTarget && onClose) onClose() }}>
      <div className="tw-modal" role="dialog" aria-label="转写工作台">
        <header className="tw-head">
          <div className="tw-head-left">
            <FileAudio size={19} />
            <h2>转写工作台</h2>
            <span className="tw-sub">离线转写 · 回听对齐 · 说话人核对 · 人工修订</span>
          </div>
          <div className="tw-head-right">
            {cap && cap.fake_adapter ? <span className="tw-badge tw-badge-fake">测试替身适配器 · 非真实模型结果</span> : null}
            {cap && !cap.available ? <span className="tw-badge tw-badge-err"><XCircle size={12} /> 离线模型不可用</span> : null}
            {cap && cap.available && !cap.fake_adapter ? <span className="tw-badge tw-badge-ok"><Cpu size={12} /> 本地模型就绪</span> : null}
            <button type="button" className="icon-btn" onClick={onClose} aria-label="关闭转写工作台"><X size={18} /></button>
          </div>
        </header>

        {error ? <div className="tw-banner tw-banner-err"><AlertTriangle size={14} /> {error} <button type="button" className="tw-link" onClick={() => setError('')}>关闭</button></div> : null}
        {notice ? <div className="tw-banner tw-banner-ok">{notice} <button type="button" className="tw-link" onClick={() => setNotice('')}>关闭</button></div> : null}
        {cap && !cap.available ? (
          <div className="tw-banner tw-banner-err">
            <AlertTriangle size={14} /> {cap.message || '离线模型不可用'}
            <span className="tw-muted">（模型清单：{Object.entries(cap.models || {}).map(([k, v]) => `${k}:${v.exists ? '已就绪' : '缺失'}`).join(' · ')}）</span>
          </div>
        ) : null}

        <div className="tw-body">
          <aside className="tw-side">
            <div className="tw-side-head">
              <b>答辩记录</b>
              <button type="button" className="icon-btn" onClick={refreshSessions} title="刷新会话列表"><RefreshCw size={14} /></button>
            </div>
            {sessions.length === 0 ? <div className="tw-empty">暂无答辩会话记录。<br />完成一次答辩会话后可在此回听与转写。</div> : null}
            <div className="tw-session-list">
              {sessions.map((s) => (
                <button key={s.session_id} type="button"
                  className={`tw-session-item ${s.session_id === sessionId ? 'is-active' : ''}`}
                  onClick={() => selectSession(s.session_id)}>
                  <span className="tw-session-title">{s.title || '未命名答辩'}</span>
                  <span className="tw-session-meta">
                    <span>{fmtTime(s.created_at)}</span>
                    <span>{Math.round((s.duration_ms || 0) / 1000)}s</span>
                    <span className={`tw-status tw-status-${s.offline_status || 'not_requested'}`}>
                      {s.offline_status === 'completed' ? '已转写' : s.offline_status === 'processing' ? '转写中'
                        : s.offline_status === 'queued' ? '排队中' : s.offline_status === 'failed' ? '失败'
                          : s.offline_status === 'cancelled' ? '已取消' : '未转写'}
                    </span>
                  </span>
                  <span className="tw-session-meta">
                    <span>录音：{s.recording_status === 'completed' ? '已保存' : s.recording_status === 'interrupted' ? '中断（有残留）' : s.recording_status === 'disabled' ? '未开启' : s.recording_status}</span>
                    <span>会话：{s.session_status}</span>
                  </span>
                </button>
              ))}
            </div>
          </aside>

          <main className="tw-main">
            {!sessionId ? (
              <div className="tw-empty tw-empty-main"><FileText size={28} /><p>从左侧选择一条答辩记录，即可回听录音、离线转写并核对说话人。</p></div>
            ) : null}
            {sessionId && (
              <>
                <section className="tw-session-head">
                  <div>
                    <h3>{selectedSession ? selectedSession.title : (data?.session?.title || '答辩会话')} <span className="tw-muted">{sessionId}</span></h3>
                    <div className="tw-audio-row">
                      <audio ref={audioRef} controls preload="metadata" src={data?.audio_url || api.defenseAudioUrl(sessionId)}
                        onTimeUpdate={onTimeUpdate} onEnded={() => setPlayingId('')} />
                      <span className="tw-timepos">{fmtMs(currentMs)}</span>
                    </div>
                  </div>
                  <div className="tw-session-actions">
                    {!jobRunning ? (
                      <button type="button" className="btn btn-sm btn-primary" disabled={busy || loading || !cap || !cap.available}
                        onClick={() => startTranscribe(false)} title="同一音频与模型版本重复点击会直接返回已有结果">
                        {loading ? <Loader2 size={14} className="spin" /> : <PlayCircle size={14} />}
                        {detail ? '再次转写（复用已有结果）' : '开始离线转写'}
                      </button>
                    ) : null}
                    {detail && !jobRunning ? (
                      <button type="button" className="btn btn-sm btn-ghost" disabled={busy || !cap || !cap.available}
                        onClick={() => startTranscribe(true)} title="强制新建任务并生成新版本，旧版本与修订保留">
                        <RotateCcw size={14} /> 重新转写（新版本）
                      </button>
                    ) : null}
                    {detail && !jobRunning ? (
                      <button type="button" className="btn btn-sm btn-ghost" disabled={busy || loading}
                        onClick={generateSuggestions} title="基于已授权术语库生成候选建议；不会自动修改模型原文，必须人工接受">
                        <Search size={14} /> 生成纠错建议
                      </button>
                    ) : null}
                  </div>
                </section>

                {job ? (
                  <section className={`tw-job tw-job-${job.status}`}>
                    <div className="tw-job-top">
                      <b>{jobRunning ? '离线转写任务' : job.status === 'failed' ? '离线转写失败' : job.status === 'cancelled' ? '离线转写已取消' : '离线转写'}</b>
                      <span className="tw-muted">
                        {STAGE_LABELS[job.stage] || job.stage} · {Math.round((job.progress || 0) * 100)}%
                        {job.attempt > 1 ? ` · 第 ${job.attempt} 次尝试` : ''}
                      </span>
                    </div>
                    {jobRunning ? <div className="tw-progress"><i style={{ width: `${Math.round((job.progress || 0) * 100)}%` }} /></div> : null}
                    {job.realtime_deferred || job.stage === 'paused_for_realtime' ? <p className="tw-muted">实时答辩进行中：离线任务会在安全分片边界暂停，结束后自动继续。</p> : null}
                    {job.status === 'failed' ? (
                      <p className="tw-err-text"><XCircle size={13} /> {job.error_code || 'error'}：{job.error_message || '未知错误'}（原始录音不受影响）</p>
                    ) : null}
                    {job.status === 'cancelled' ? <p className="tw-muted">任务已取消，未产生半成品转写版本，可重新提交。</p> : null}
                    <div className="tw-job-actions">
                      {jobRunning ? <button type="button" className="btn btn-sm btn-ghost" disabled={busy} onClick={cancelJob}>取消任务</button> : null}
                      {job.status === 'failed' || job.status === 'cancelled' ? (
                        <button type="button" className="btn btn-sm btn-primary" disabled={busy || !cap || !cap.available} onClick={retryJob}>
                          <RotateCcw size={13} /> 重试
                        </button>
                      ) : null}
                      {jobRunning ? <Loader2 size={14} className="spin" /> : null}
                    </div>
                  </section>
                ) : null}

                {loading ? <div className="tw-empty"><Loader2 size={18} className="spin" /> 正在加载转写数据…</div> : null}

                {data && data.runs && data.runs.length > 0 && detail ? (
                  <>
                    <section className="tw-versions">
                      <label>
                        转写版本
                        <select value={runId} onChange={(e) => { setRunId(e.target.value); setPlayingId(''); loadTranscript(sessionId, e.target.value) }}>
                          {data.runs.map((r) => (
                            <option key={r.run_id} value={r.run_id}>
                              v{r.version_no} · {fmtTime(r.completed_at || r.created_at)} · {r.fake_adapter ? '测试替身' : r.model_revision} · {r.segment_count} 段
                            </option>
                          ))}
                        </select>
                      </label>
                      <div className="tw-export">
                        <button type="button" className="btn btn-sm btn-ghost" onClick={() => exportRun('json')}><Download size={13} /> 导出 JSON</button>
                        <button type="button" className="btn btn-sm btn-ghost" onClick={() => exportRun('md')}><Download size={13} /> 导出 Markdown</button>
                      </div>
                    </section>

                    {run.fake_adapter ? (
                      <div className="tw-banner tw-banner-fake"><AlertTriangle size={14} /> 当前版本由测试替身适配器生成，仅用于功能/异常测试，不是真实语音模型识别结果。</div>
                    ) : null}

                    <section className="tw-summary">
                      <div><span>片段</span><b>{summary.segment_count ?? segments.length}</b></div>
                      <div><span>时长</span><b>{fmtMs(audioMeta.timeline_duration_ms || audioMeta.wav_duration_ms || 0)}</b></div>
                      <div><span>说话人簇</span><b>{summary.speaker?.cluster_count ?? activeSpeakers.length}</b></div>
                      <div><span>纯推理 RTF</span><b>{timings.rtf_inference != null ? Number(timings.rtf_inference).toFixed(2) : '—'}</b></div>
                      <div><span>总耗时 / RTF</span><b>{timings.total_s != null ? `${Number(timings.total_s).toFixed(1)}s / ${Number(timings.rtf || 0).toFixed(2)}` : '—'}</b></div>
                      <div><span>模型版本</span><b className="tw-mono">{run.model_revision}</b></div>
                    </section>
                    {(audioMeta.global_flags || []).length || (audioMeta.warnings || []).length ? (
                      <details className="tw-audio-notes">
                        <summary>录音与时间轴提示（{(audioMeta.global_flags || []).length} 项标记 / {(audioMeta.warnings || []).length} 条说明）</summary>
                        <ul>
                          {(audioMeta.global_flags || []).map((f) => <li key={f}><code>{f}</code></li>)}
                          {(audioMeta.warnings || []).map((w, i) => <li key={i}>{w}</li>)}
                        </ul>
                        <p className="tw-muted">时间轴（start_ms/end_ms）与 WAV 回听范围（wav_start_ms/wav_end_ms）分开记录；缺口只存在时间轴上，不会进入 WAV，也不会捏造文本。</p>
                      </details>
                    ) : null}

                    <SpeakerPanel speakers={speakers} busy={busy} shortMerges={data.short_segment_merges || detail?.short_segment_merges || []}
                      onRename={renameSpeaker} onMerge={mergeSpeaker} onUndo={undoSpeaker} />

                    <details className="tw-terms">
                      <summary>
                        项目术语库（{terms.length} 条 · {termSources.length} 个授权来源）
                        {correctionStatus ? <span className="tw-muted"> · 模式 {correctionStatus.mode} · 排序分未校准</span> : null}
                      </summary>
                      <div className="tw-term-add">
                        <input type="text" placeholder="手工术语（≥2 字符）" value={termDraft.term}
                          onChange={(e) => setTermDraft((d) => ({ ...d, term: e.target.value }))} />
                        <input type="text" placeholder="别名，用逗号分隔（可选）" value={termDraft.aliases}
                          onChange={(e) => setTermDraft((d) => ({ ...d, aliases: e.target.value }))} />
                        <input type="text" placeholder="领域（可选，如 model/project_name）" value={termDraft.domain}
                          onChange={(e) => setTermDraft((d) => ({ ...d, domain: e.target.value }))} />
                        <button type="button" className="btn btn-sm btn-primary" disabled={busy || !termDraft.term.trim()} onClick={addTerm}>
                          <Check size={13} /> 添加手工术语
                        </button>
                      </div>
                      {correctionStatus ? (
                        <p className="tw-muted">
                          纠错开关：{correctionStatus.enabled ? '开启' : '关闭'} · 模式：{correctionStatus.mode}
                          {correctionStatus.degraded ? ` · 已降级：${(correctionStatus.degradation_notes || []).join(', ')}` : ''}
                          {' '}· confidence_score 仅作排序分，未校准为正确概率；建议默认不自动应用。
                        </p>
                      ) : null}
                      <ul className="tw-term-list">
                        {terms.map((t) => (
                          <li key={t.term_id}>
                            <b>{t.term}</b>
                            <span className="tw-muted"> 来源：{t.source_name || t.source_type} @ {t.source_location || '—'}</span>
                            {(t.aliases || []).filter((a) => a !== t.term).length ? <span className="tw-muted"> · 别名：{(t.aliases || []).filter((a) => a !== t.term).join(' / ')}</span> : null}
                            <button type="button" className="btn btn-sm btn-ghost" disabled={busy} onClick={() => toggleTerm(t)}>
                              {t.enabled ? '停用' : '启用'}
                            </button>
                          </li>
                        ))}
                        {!terms.length ? <li className="tw-muted">术语库为空：无建议生成；可通过上方手工添加或 POST /api/terms/import 导入明确授权的项目资料。</li> : null}
                      </ul>
                    </details>

                    <section className="tw-panel tw-transcript">
                      <div className="tw-filter-row">
                        <label><Search size={13} /><input type="search" placeholder="搜索文本或模型原文…" value={filter.q}
                          onChange={(e) => setFilter((f) => ({ ...f, q: e.target.value }))} /></label>
                        <label>说话人
                          <select value={filter.speaker} onChange={(e) => setFilter((f) => ({ ...f, speaker: e.target.value }))}>
                            <option value="all">全部</option>
                            {activeSpeakers.map((s) => <option key={s.cluster_id} value={s.cluster_id}>{s.display_name}</option>)}
                            <option value="none">未识别说话人</option>
                          </select>
                        </label>
                        <label>角色
                          <select value={filter.role} onChange={(e) => setFilter((f) => ({ ...f, role: e.target.value }))}>
                            <option value="all">全部</option>
                            {Object.entries(ROLE_LABELS).map(([k, v]) => <option key={k} value={k}>{v}</option>)}
                          </select>
                        </label>
                        <label className="tw-check"><input type="checkbox" checked={filter.flagged}
                          onChange={(e) => setFilter((f) => ({ ...f, flagged: e.target.checked }))} /> 仅质量标记</label>
                        <label className="tw-check"><input type="checkbox" checked={filter.edited}
                          onChange={(e) => setFilter((f) => ({ ...f, edited: e.target.checked }))} /> 仅人工修订</label>
                        <span className="tw-muted">显示 {filtered.length} / {segments.length} 段</span>
                      </div>

                      {filtered.length === 0 ? <div className="tw-empty">没有符合筛选条件的分段。</div> : null}
                      <div className="tw-seg-list">
                        {filtered.map((seg) => (
                          <TranscriptSegment key={seg.segment_id} seg={seg} speakers={speakers}
                            playing={playingId === seg.segment_id} onPlay={playSegment}
                            onEdit={editSegment} onUndo={undoSegment} busy={busy}
                            onAcceptSuggestion={acceptSuggestion} onRejectSuggestion={rejectSuggestion}
                            onUndoSuggestion={undoSuggestion} />
                        ))}
                      </div>
                    </section>

                    <ReviewPanel key={`${sessionId}_${runId}`} runId={runId} sessionId={sessionId} />

                    <details className="tw-history">
                      <summary>人工修订记录（最近 {((detail.history?.segment_edits || []).length + (detail.history?.speaker_edits || []).length)} 条）</summary>
                      <ul>
                        {(detail.history?.speaker_edits || []).map((h, i) => (
                          <li key={`sp${i}`} className={h.reverted ? 'is-reverted' : ''}>
                            说话人 {h.cluster_id} · {h.field}: “{h.old_value || '空'}” → “{h.new_value || '空'}” {h.reverted ? '（已撤销）' : ''}
                          </li>
                        ))}
                        {(detail.history?.segment_edits || []).map((h, i) => (
                          <li key={`sg${i}`} className={h.reverted ? 'is-reverted' : ''}>
                            分段 {h.field}: “{String(h.old_value || '').slice(0, 40)}” → “{String(h.new_value || '').slice(0, 40)}” {h.reverted ? '（已撤销）' : ''}
                          </li>
                        ))}
                      </ul>
                    </details>
                  </>
                ) : null}

                {data && (!data.runs || data.runs.length === 0) && !loading && !jobRunning ? (
                  <div className="tw-empty tw-empty-main">
                    <FileText size={26} />
                    <p>{data.latest_job && data.latest_job.status === 'failed' ? '上次离线转写失败，可在上方重试；或者点击「开始离线转写」。' : '这条会话还没有离线转写结果。点击上方「开始离线转写」生成可回听、可校对的逐段转写。'}</p>
                  </div>
                ) : null}

                <section className="tw-danger">
                  <b>会话数据管理</b>
                  <div className="tw-danger-actions">
                    <button type="button" className="btn btn-sm btn-ghost" disabled={busy} onClick={() => deleteSession(false)}>
                      <Trash2 size={13} /> 仅移除记录，保留录音
                    </button>
                    <button type="button" className="btn btn-sm btn-danger" disabled={busy} onClick={() => deleteSession(true)}>
                      <Trash2 size={13} /> 删除录音及关联派生数据
                    </button>
                  </div>
                  <span className="tw-muted">录音 WAV 与离线转写数据默认保存在本机；删除操作不可恢复，请谨慎选择。</span>
                </section>
              </>
            )}
          </main>
        </div>
      </div>
    </div>
  )
}