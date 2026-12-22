import { useCallback, useEffect, useRef, useState } from 'react'
import {
  AlertTriangle, Check, Download, FileText, Loader2, Pencil, Play, RefreshCw,
  RotateCcw, ShieldAlert, X,
} from 'lucide-react'
import { api } from '../lib/api'
import { fmtMs } from '../lib/format'

const STATUS_LABELS = {
  pending_confirmation: '待确认', confirmed: '已确认', rejected: '已拒绝', resolved: '已处理',
}
const SUBTYPE_LABELS = {
  unconfirmed_role: '说话人角色未匹配到主讲人声纹（保持匿名，不判定为老师）',
  unanswered_question: '老师问题未找到学生回答',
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

function StatusChip({ status }) {
  return <span className={`rv-chip rv-status-${status}`} data-testid="rv-status">{STATUS_LABELS[status] || status}</span>
}

export default function ReviewPanel({ runId, sessionId }) {
  const [review, setReview] = useState(null)
  const [loading, setLoading] = useState(false)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [notice, setNotice] = useState('')
  const [editing, setEditing] = useState(null)
  const [playingKey, setPlayingKey] = useState('')
  const [stopAtMs, setStopAtMs] = useState(0)
  const [currentMs, setCurrentMs] = useState(0)
  const [minutes, setMinutes] = useState(null)
  const [minutesBusy, setMinutesBusy] = useState(false)
  const audioRef = useRef(null)

  const loadMinutes = useCallback(async () => {
    if (!runId) { setMinutes(null); return }
    try {
      const m = await api.offlineGetMinutes(runId)
      setMinutes(m && m.status && m.status !== 'not_generated' ? m : null)
    } catch (e) { /* 纪要尚未生成不阻断复盘 */ }
  }, [runId])

  const generateMinutes = async (force = true) => {
    if (!runId) return
    setMinutesBusy(true); setError('')
    try {
      const m = await api.offlineGenerateMinutes(runId, force)
      setMinutes(m)
      setNotice(m.llm_used ? `已调用本地大模型生成答辩纪要（${m.model || m.provider}）`
        : '已按本地确定性规则整理答辩纪要（未配置大模型或调用失败）')
    } catch (e) { setError(e.message || '生成答辩纪要失败') } finally { setMinutesBusy(false) }
  }

  const loadReview = useCallback(async (reviewRunId = '') => {
    if (!runId) { setReview(null); return }
    setLoading(true); setError('')
    try {
      if (!reviewRunId) {
        const listed = await api.offlineListReviews(runId)
        if (!listed.reviews || listed.reviews.length === 0) { setReview(null); return }
      }
      const r = reviewRunId ? await api.reviewGetByRunId(reviewRunId) : await api.offlineGetReview(runId)
      setReview(r)
    } catch (e) {
      if (e.status === 404) setReview(null)
      else setError(e.message || '复盘数据加载失败')
    } finally { setLoading(false) }
  }, [runId])

  useEffect(() => {
    setReview(null); setEditing(null); setPlayingKey(''); setNotice(''); setError('')
    loadReview()
    loadMinutes()
  }, [runId, loadReview, loadMinutes])

  const generate = async (force = false) => {
    if (!runId) return
    setBusy(true); setError(''); setNotice('')
    try {
      const r = await api.offlineGenerateReview(runId, force)
      setReview(r)
      const gen = r.review_run?.summary?.ai_suggestion_generation || {}
      const aiLabel = gen.llm_used
        ? `本地 Qwen 证据约束生成（${gen.model || gen.provider || 'ollama'}）`
        : (gen.fallback_used ? 'Qwen 不可用，AI 建议已回退确定性规则' : '确定性规则复盘')
      setNotice(r.reused ? '相同输入指纹已存在复盘版本，直接复用（未覆盖人工确认）'
        : `已生成复盘版本 v${r.review_run?.version_no}（${aiLabel}；老师原话与 AI 推导建议严格隔离）`)
    } catch (e) { setError(e.message || '生成答辩复盘失败') } finally { setBusy(false) }
  }

  const refresh = () => loadReview(review?.review_run?.review_run_id || '')

  const updateItem = async (item, payload, okMsg) => {
    if (!review) return
    setBusy(true); setError(''); setNotice('')
    try {
      await api.reviewUpdateItem(review.review_run.review_run_id, item.item_id, payload)
      setNotice(okMsg)
      await loadReview(review.review_run.review_run_id)
    } catch (e) { setError(e.message || '复盘修订失败') } finally { setBusy(false) }
  }

  const undoItem = async (item) => {
    if (!review) return
    setBusy(true); setError(''); setNotice('')
    try {
      const r = await api.reviewUndoItem(review.review_run.review_run_id, item.item_id)
      setNotice(r.already ? '没有可撤销的人工修订' : '已撤销该复盘项最近一次人工操作')
      await loadReview(review.review_run.review_run_id)
    } catch (e) { setError(e.message || '撤销失败') } finally { setBusy(false) }
  }

  const saveEdit = async (item) => {
    if (!editing) return
    await updateItem(item, { confirmed_text: editing.text || '' }, '已保存人工确认/备注文本（不改动证据原话）')
    setEditing(null)
  }

  const exportReview = async (format) => {
    if (!review) return
    setError('')
    try {
      const rr = review.review_run.review_run_id
      const blob = await api.reviewExport(rr, format)
      downloadBlob(blob, `earwhisper_review_${sessionId}_${rr}.${format === 'md' ? 'md' : 'json'}`)
      setNotice(`已导出答辩复盘 ${format.toUpperCase()}`)
    } catch (e) { setError(e.message || '复盘导出失败') }
  }

  const playRange = (range, key) => {
    const a = audioRef.current
    if (!a) return
    if (playingKey === key && !a.paused) { a.pause(); setPlayingKey(''); return }
    a.currentTime = Math.max(0, (range.wav_start_ms || 0) / 1000)
    setStopAtMs(range.wav_end_ms || 0)
    setPlayingKey(key)
    a.play().catch(() => { setPlayingKey(''); setError('原声回听失败，请确认录音文件存在') })
  }

  const onTimeUpdate = () => {
    const a = audioRef.current
    if (!a) return
    const ms = a.currentTime * 1000
    setCurrentMs(ms)
    if (playingKey && stopAtMs && ms >= stopAtMs) { a.pause(); setPlayingKey('') }
  }

  const rangesOf = (item) => (item.source_audio_ranges || [])

  const renderRanges = (item, prefix) => (
    <div className="rv-ranges" aria-label="证据音频范围">
      {rangesOf(item).map((r, i) => {
        const key = `${prefix}_${item.item_id}_${i}_${r.segment_id}`
        return (
          <button key={key} type="button" className="rv-range-btn" data-testid="rv-play-range"
            data-segment-id={r.segment_id} onClick={() => playRange(r, key)} title="从原声 WAV 范围回听该证据段">
            <Play size={11} /> WAV {fmtMs(r.wav_start_ms)}–{fmtMs(r.wav_end_ms)} · {r.segment_id}
          </button>
        )
      })}
    </div>
  )

  const renderActions = (item) => (
    <div className="rv-actions">
      {(item.source_audio_ranges || []).length ? (
        <button type="button" className="btn btn-sm btn-ghost" data-testid="rv-play-first"
          onClick={(e) => {
            const r = item.source_audio_ranges[0]
            const key = `first_${item.item_id}`
            const fake = e.currentTarget
            playRange(r, key)
            fake.blur()
          }}><Play size={12} /> 原声回听</button>
      ) : null}
      {item.review_status === 'pending_confirmation' ? (
        <>
          <button type="button" className="btn btn-sm btn-primary" data-testid="rv-confirm" disabled={busy}
            onClick={() => updateItem(item, { review_status: 'confirmed' }, '已人工确认该复盘项')}>
            <Check size={12} /> 确认
          </button>
          <button type="button" className="btn btn-sm btn-ghost" data-testid="rv-reject" disabled={busy}
            onClick={() => updateItem(item, { review_status: 'rejected' }, '已拒绝该复盘项')}>
            <X size={12} /> 拒绝
          </button>
        </>
      ) : null}
      {['confirmed', 'rejected', 'resolved'].includes(item.review_status) || item.can_undo ? (
        <button type="button" className="btn btn-sm btn-ghost" data-testid="rv-undo" disabled={busy}
          onClick={() => undoItem(item)}><RotateCcw size={12} /> 撤销</button>
      ) : null}
      {editing?.itemId === item.item_id ? (
        <>
          <textarea className="rv-edit-text" data-testid="rv-edit-input" rows={2} maxLength={2000}
            value={editing.text} onChange={(e) => setEditing({ itemId: item.item_id, text: e.target.value })} />
          <button type="button" className="btn btn-sm btn-primary" data-testid="rv-save-edit" disabled={busy}
            onClick={() => saveEdit(item)}><Check size={12} /> 保存备注</button>
          <button type="button" className="btn btn-sm btn-ghost" onClick={() => setEditing(null)}>取消</button>
        </>
      ) : (
        <button type="button" className="btn btn-sm btn-ghost" data-testid="rv-edit" disabled={busy}
          onClick={() => setEditing({ itemId: item.item_id, text: item.confirmed_text || '' })}>
          <Pencil size={12} /> 修改确认文本
        </button>
      )}
    </div>
  )

  const renderItem = (item, extra = null) => (
    <div key={item.item_id} className={`rv-card rv-card-${item.item_type} ${item.review_status === 'rejected' ? 'is-rejected' : ''}`}
      data-testid="rv-card" data-item-type={item.item_type} data-review-status={item.review_status}>
      <div className="rv-card-top">
        <span className="rv-speaker">{item.speaker_label || '未确认说话人'}</span>
        <span className="rv-role">{item.role === 'teacher' ? '老师（声纹自动确认角色）' : item.role}</span>
        <StatusChip status={item.review_status} />
        {item.ai_generated ? <span className="rv-ai-badge">AI 推导 · 不是老师原话</span> : null}
        {item.item_type === 'teacher_opinion' ? <span className="rv-quote-badge">老师明确要求 · 原话证据</span> : null}
      </div>
      <blockquote className="rv-quote" data-testid="rv-quote">{item.quote_text}</blockquote>
      {item.item_type === 'teacher_question' && (item.metadata?.subquestions || []).length > 1 ? (
        <div className="rv-meta" data-testid="rv-subquestions">
          复合问题子问题：
          {(item.metadata.subquestions || []).map((sub, si) => (
            <span key={si}> {si + 1}) {sub.quote_text}</span>
          ))}
        </div>
      ) : null}
      {item.ai_generated ? (
        <div className="rv-meta" data-testid="rv-ai-source">
          {item.source_rejected ? '关联证据来源已被拒绝，AI 建议自动失效：' : '关联证据锚点：'}
          {(item.metadata?.derived_from_item_local_ids || []).map((lid, li) => {
            const statuses = Object.values(item.source_opinion_statuses || {})
            return <span key={lid}>{li ? '；' : ''}{lid}（{statuses[li] || '待确认'}）</span>
          })}
          {item.metadata?.llm_model ? ` · 生成模型 ${item.metadata.llm_model}` : ''}
        </div>
      ) : null}
      {item.confirmed_text && item.confirmed_text !== item.quote_text ? (
        <div className="rv-note" data-testid="rv-confirmed-note">人工确认/备注：{item.confirmed_text}</div>
      ) : null}
      <div className="rv-meta">
        依据：{item.extraction_basis || item.extraction_method} · 排序分 {Number(item.confidence_or_rank || 0).toFixed(2)}（未校准，只作复核优先级）
        {item.risk_flags?.length ? ` · 风险/提示标记：${item.risk_flags.join('、')}` : ''}
      </div>
      {renderRanges(item, 'rv')}
      {extra}
      {renderActions(item)}
    </div>
  )

  if (!runId) return null
  const aiGen = review?.review_run?.summary?.ai_suggestion_generation || {}
  const hasOpinions = (review?.teacher_opinions?.length || 0) > 0
  const hasPending = (review?.pending_items?.length || 0) > 0
  const CN_NUM = ['零', '一', '二', '三', '四', '五', '六']
  let sectionCursor = 1
  const opinionsNo = hasOpinions ? ++sectionCursor : null
  const aiNo = ++sectionCursor
  const pendingNo = hasPending ? ++sectionCursor : null
  const evidenceNo = ++sectionCursor

  return (
    <section className="tw-panel rv-panel" aria-label="答辩复盘">
      <div className="rv-head">
        <div>
          <h3><ShieldAlert size={17} /> 答辩复盘</h3>
          <p className="tw-muted">规则负责老师角色、结构化问题/要求与证据校验；AI 推导建议由本地 Qwen 基于证据锚点生成，模型不可用时回退确定性规则。老师原话与 AI 推导建议严格区分。</p>
        </div>
        <div className="rv-head-actions">
          <button type="button" className="btn btn-sm btn-primary" data-testid="rv-generate" disabled={busy || loading}
            onClick={() => generate(false)}>
            {busy ? <Loader2 size={13} className="spin" /> : <FileText size={13} />} 生成答辩复盘
          </button>
          {review ? (
            <>
              <button type="button" className="btn btn-sm btn-ghost" data-testid="rv-rerun" disabled={busy || loading}
                onClick={() => {
                  if (window.confirm('重新生成会创建新的复盘版本，不会覆盖旧版本和旧人工确认结果。继续？')) generate(true)
                }}><RefreshCw size={13} /> 重跑新版本</button>
              <button type="button" className="btn btn-sm btn-ghost" data-testid="rv-export-json" onClick={() => exportReview('json')}>
                <Download size={13} /> 导出 JSON
              </button>
              <button type="button" className="btn btn-sm btn-ghost" data-testid="rv-export-md" onClick={() => exportReview('md')}>
                <Download size={13} /> 导出 Markdown
              </button>
            </>
          ) : null}
        </div>
      </div>

      {error ? <div className="tw-banner tw-banner-err"><AlertTriangle size={14} /> {error} <button type="button" className="tw-link" onClick={() => setError('')}>关闭</button></div> : null}
      {notice ? <div className="tw-banner tw-banner-ok" data-testid="rv-notice">{notice} <button type="button" className="tw-link" onClick={() => setNotice('')}>关闭</button></div> : null}
      {loading ? <div className="tw-empty"><Loader2 size={16} className="spin" /> 正在加载答辩复盘…</div> : null}

      {!review && !loading ? (
        <div className="tw-empty">
          该转写版本还没有答辩复盘。点击「生成答辩复盘」建立结构化问答、老师意见与 AI 建议；
          未匹配到主讲人声纹的角色保持匿名，不会因为出现问号就认定为老师提问。
        </div>
      ) : null}

      {review ? (
        <>
          <div className="rv-toolbar">
            <label>复盘版本
              <select data-testid="rv-version-select" value={review.review_run.review_run_id}
                onChange={(e) => loadReview(e.target.value)}>
                {(review.versions || []).map((v) => (
                  <option key={v.review_run_id} value={v.review_run_id}>
                    v{v.version_no} · {new Date((v.created_at || 0) * 1000).toLocaleString()} · {v.review_run_id}
                  </option>
                ))}
              </select>
            </label>
            <span className="tw-muted" data-testid="rv-disclaimer">{review.disclaimer}</span>
          </div>
          <section className="rv-minutes" data-testid="rv-minutes">
            <div className="rv-minutes-head">
              <h4>智能答辩纪要 <span className="tw-muted">（原始转写 + 声纹角色 + 答辩稿/术语库 → 大模型纠错润色）</span></h4>
              <button type="button" className="btn btn-sm btn-primary" data-testid="rv-minutes-generate"
                disabled={minutesBusy || busy} onClick={() => generateMinutes(true)}>
                {minutesBusy ? <Loader2 size={12} className="spin" /> : <RefreshCw size={12} />}
                {minutes ? '重新生成纪要' : '生成智能答辩纪要'}
              </button>
            </div>
            {minutes ? (
              <>
                <div className="rv-minutes-meta">
                  <span className={`rv-llm-badge ${minutes.llm_used ? 'is-llm' : ''}`}>
                    {minutes.llm_used ? `本地大模型校正 · ${minutes.model || minutes.provider}` : '确定性规则整理（未调用大模型）'}
                  </span>
                  {minutes.error ? <span className="rv-minutes-error">{minutes.error}</span> : null}
                </div>
                <p className="rv-minutes-summary">{minutes.summary || '（无摘要）'}</p>
                {(minutes.corrections || []).length ? (
                  <div className="rv-minutes-block">
                    <h5>术语 / 错字校正</h5>
                    <div className="rv-corr-list">
                      {(minutes.corrections || []).map((c, i) => (
                        <span key={i} className="rv-corr-chip" title={c.reason || ''}>
                          <del>{c.before || '∅'}</del> → <b>{c.after || '∅'}</b>
                          {c.reason ? <em>{c.reason}</em> : null}
                        </span>
                      ))}
                    </div>
                  </div>
                ) : null}
                <div className="rv-minutes-grid">
                  <div className="rv-minutes-block">
                    <h5>汇报内容</h5>
                    {(minutes.presentation || []).length
                      ? <ul>{(minutes.presentation || []).map((x, i) => <li key={i}>{x}</li>)}</ul>
                      : <p className="tw-muted">暂无汇报内容要点</p>}
                  </div>
                  <div className="rv-minutes-block">
                    <h5>老师提问</h5>
                    {(minutes.questions || []).length
                      ? <ul>{(minutes.questions || []).map((q, i) => (
                        <li key={i}><b>Q：</b>{q.question}{q.answer ? <><br /><b>A：</b>{q.answer}</> : null}
                          <span className="tw-muted">（{q.speaker || '未确认'}）</span></li>
                      ))}</ul>
                      : <p className="tw-muted">未识别到提问</p>}
                  </div>
                  <div className="rv-minutes-block">
                    <h5>建议点评</h5>
                    {(minutes.suggestions || []).length
                      ? <ul>{(minutes.suggestions || []).map((x, i) => <li key={i}>{x}</li>)}</ul>
                      : <p className="tw-muted">未识别到建议点评</p>}
                  </div>
                  <div className="rv-minutes-block">
                    <h5>待办事项</h5>
                    {(minutes.todos || []).length
                      ? <ul>{(minutes.todos || []).map((x, i) => <li key={i}>{x}</li>)}</ul>
                      : <p className="tw-muted">暂无待办</p>}
                  </div>
                </div>
              </>
            ) : (
              <p className="tw-muted">点击右上角按钮，将结合本场答辩稿与术语库对原始转写做纠错润色，并按「汇报内容 / 老师提问 / 建议点评」生成结构化答辩纪要。</p>
            )}
          </section>

          <div className="rv-summary">
            <div><span>复盘版本</span><b>v{review.review_run.version_no}</b></div>
            <div><span>老师问题</span><b>{review.questions.length}</b></div>
            {hasOpinions ? <div><span>老师明确要求</span><b>{review.teacher_opinions.length}</b></div> : null}
            <div><span>AI 推导建议（非原话）</span><b>{review.ai_suggestions.length}</b></div>
            {hasPending ? <div><span>待人工确认</span><b>{review.pending_items.length}</b></div> : null}
            <div><span>证据引用校验</span><b>{review.evidence_validation?.valid ? '通过' : '异常'}</b></div>
          </div>

          <div className="rv-audio-row">
            <audio ref={audioRef} controls preload="metadata" data-testid="rv-audio"
              src={review.audio?.audio_url || api.defenseAudioUrl(sessionId)}
              onTimeUpdate={onTimeUpdate} onEnded={() => setPlayingKey('')} />
            <span className="tw-timepos">{fmtMs(currentMs)}</span>
          </div>

          <section className="rv-section" data-testid="rv-questions-section">
            <h4>一、老师提问与学生回答 <span className="tw-muted">（角色由声纹自动确认）</span></h4>
            {!review.questions.length ? <p className="tw-muted">未识别到符合规则的已自动确认教师提问（不等于没有提问，可结合原声核对）。</p> : null}
            {review.questions.map((q, i) => (
              <div key={q.item_id} className="rv-qa-block" data-testid="rv-question-block">
                <div className="rv-q-title">Q{i + 1} · {q.is_follow_up ? '追问' : '提问'}</div>
                {renderItem(q)}
                <div className="rv-answers">
                  {(q.answers || []).length ? (q.answers || []).map((a) => (
                    <div key={a.item_id} className="rv-answer-wrap" data-testid="rv-answer-wrap">
                      <div className="rv-answer-label">学生回答 · {a.speaker_label}</div>
                      {renderItem(a, (
                        <div className="rv-reassign">
                          <label>纠正对应问题：
                            <select data-testid="rv-reassign-select" value={a.question_id || ''} disabled={busy}
                              onChange={(e) => updateItem(a, { question_id: e.target.value }, '已纠正回答与问题的对应关系')}>
                              {review.questions.map((qq, qi) => (
                                <option key={qq.item_id} value={qq.item_id}>Q{qi + 1} · {qq.quote_text.slice(0, 28)}</option>
                              ))}
                            </select>
                          </label>
                        </div>
                      ))}
                    </div>
                  )) : (
                    <div className="rv-unanswered" data-testid="rv-unanswered">学生回答：未找到（待人工确认，不代表一定没有回答）</div>
                  )}
                </div>
              </div>
            ))}
            {(review.answers || []).filter((a) => a.item_type === 'student_response').length ? (
              <div className="rv-extra-answers">
                <h5>其他学生回应</h5>
                {(review.answers || []).filter((a) => a.item_type === 'student_response').map((a) => renderItem(a))}
              </div>
            ) : null}
          </section>

          {hasOpinions ? (
            <section className="rv-section" data-testid="rv-opinions-section">
              <h4>{CN_NUM[opinionsNo]}、老师明确修改要求 <span className="tw-muted">（老师原话证据，角色由声纹自动确认）</span></h4>
              {review.teacher_opinions.map((op) => renderItem(op))}
            </section>
          ) : null}

          <section className="rv-section rv-ai-section" data-testid="rv-ai-section">
            <h4>{CN_NUM[aiNo]}、AI 推导建议 <span className="rv-ai-warning">（AI 生成，不是老师原话，不得作为老师引用）</span></h4>
            <div className="rv-minutes-meta" data-testid="rv-ai-generation-meta">
              <span className={`rv-llm-badge ${aiGen.llm_used ? 'is-llm' : ''}`}>
                {aiGen.llm_used
                  ? `本地 Qwen 证据约束生成 · ${aiGen.model || aiGen.provider || 'ollama'}`
                  : (aiGen.fallback_used
                    ? `确定性规则兜底${aiGen.fallback_reason ? ` · ${aiGen.fallback_reason}` : ''}`
                    : (aiGen.engine === 'no_teacher_evidence_anchor' ? '无可约束老师证据锚点' : '确定性规则'))}
              </span>
              {aiGen.error ? <span className="rv-minutes-error">{aiGen.error}</span> : null}
            </div>
            {!review.ai_suggestions.length ? <p className="tw-muted">无可用 AI 推导建议（未编造）。</p> : null}
            {review.ai_suggestions.map((ai) => renderItem(ai))}
          </section>

          {hasPending ? (
            <section className="rv-section" data-testid="rv-pending-section">
              <h4>{CN_NUM[pendingNo]}、待人工确认事项 <span className="tw-muted">（未匹配到主讲人声纹的角色保持匿名）</span></h4>
              {review.pending_items.map((p) => (
                <div key={p.item_id} className="rv-pending-wrap" data-testid="rv-pending-card" data-subtype={p.metadata?.subtype || ''}>
                  <div className="rv-pending-subtype">{SUBTYPE_LABELS[p.metadata?.subtype] || p.metadata?.subtype || '待确认'}</div>
                  {renderItem(p)}
                </div>
              ))}
            </section>
          ) : null}

          <details className="rv-evidence-index">
            <summary>{CN_NUM[evidenceNo]}、证据分段索引（{review.evidence_segments.length} 段 · 可回听原声）</summary>
            <table>
              <thead><tr><th>分段</th><th>时间轴</th><th>WAV</th><th>说话人 / 角色</th><th>文本（人工确认优先）</th><th>回听</th></tr></thead>
              <tbody>
                {review.evidence_segments.map((s) => (
                  <tr key={s.segment_id}>
                    <td><code>{s.segment_id}</code></td>
                    <td>{fmtMs(s.start_ms)}–{fmtMs(s.end_ms)}</td>
                    <td>{fmtMs(s.wav_start_ms)}–{fmtMs(s.wav_end_ms)}</td>
                    <td>{s.speaker_label} · {s.role}({s.role_source})</td>
                    <td>{s.text}</td>
                    <td>
                      <button type="button" className="rv-range-btn" data-testid="rv-index-play"
                        onClick={() => playRange({ wav_start_ms: s.wav_start_ms, wav_end_ms: s.wav_end_ms, segment_id: s.segment_id }, `idx_${s.segment_id}`)}>
                        <Play size={11} /> 回听
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </details>
        </>
      ) : null}
    </section>
  )
}