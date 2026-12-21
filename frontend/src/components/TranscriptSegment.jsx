import { useEffect, useState } from 'react'
import { Check, MapPin, Pause, Play, RotateCcw, Save } from 'lucide-react'
import { fmtMs } from '../lib/format'

export const FLAG_LABELS = {
  short_segment: '短片段',
  speaker_uncertain: '声纹不确定',
  speaker_unknown: '未识别说话人',
  possible_mixed_speakers: '可能混有他人',
  timestamp_fallback: '时间戳回退',
  timestamp_outside_vad: '时间戳越界',
  punc_failed: '标点失败',
  punc_empty: '标点为空',
  punc_unavailable: '标点不可用',
  asr_failed: '识别失败',
  empty_text: '空文本',
  spans_timeline_gap: '跨时间轴缺口',
  recording_interrupted: '录音中断',
  legacy_manifest_normalized: '旧版清单重算',
  timeline_gaps: '时间轴有缺口',
  recording_trimmed: '录音尾部缺失',
}

export function flagLabel(f) {
  return FLAG_LABELS[f] || f
}

export default function TranscriptSegment({
  seg, speakers, playing, onPlay, onEdit, onUndo, busy,
  onAcceptSuggestion, onRejectSuggestion, onUndoSuggestion,
}) {
  const [draft, setDraft] = useState(seg.text || '')
  useEffect(() => { setDraft(seg.text || '') }, [seg.text, seg.segment_id])
  const dirty = draft.trim() !== (seg.text || '').trim()
  const editable = !busy
  const flags = seg.quality_flags || []
  const speakerOptions = speakers.filter((s) => !s.is_merged)
  const colorIdx = Math.max(0, speakerOptions.findIndex((s) => s.cluster_id === seg.speaker_cluster))
  const roleText = { unknown: '角色未确认', student: '学生', teacher: '教师', other: '其他' }[seg.role] || seg.role
  const allSugs = seg.suggestions || []
  const primarySugs = allSugs.filter((s) => !s.default_collapsed)
  const foldedSugs = allSugs.filter((s) => s.default_collapsed)

  const renderSug = (s) => {
    const statusLabel = { suggested: '待确认', accepted: '已接受', rejected: '已拒绝' }[s.review_status] || s.review_status
    const sources = (s.term_sources || []).map((x) => `${x.source_name || x.source_type}@${x.source_location || '—'}`)
    const highRisk = s.default_collapsed || s.risk_level === 'high'
    return (
      <div key={s.suggestion_id} className={`tw-sug tw-sug-${s.review_status} ${highRisk ? 'tw-sug-high-risk' : ''}`}
        data-risk-level={s.risk_level || 'low'} data-folded={s.default_collapsed ? 'true' : 'false'}>
        <div className="tw-sug-diff">
          <span className="tw-sug-orig">{s.original_span}</span>
          <span className="tw-sug-arrow">→</span>
          <span className="tw-sug-prop">{s.proposed_span}</span>
          <span className={`tw-chip tw-sug-status tw-sug-status-${s.review_status}`}>{statusLabel}</span>
          {highRisk ? <span className="tw-chip tw-chip-warn">高风险 · 不自动应用</span> : null}
        </div>
        <div className="tw-sug-meta">
          依据：{(s.candidate_sources || []).join(' / ') || '—'} · 来源术语：{s.term}
          {sources.length ? `（${sources.join('；')}）` : ''} · 排序分 {Number(s.confidence_score || 0).toFixed(2)}（未校准，不是正确概率）
        </div>
        {(s.risk_flags || []).length ? (
          <div className="tw-sug-risk">风险标记：{(s.risk_flags || []).join('、')} · 需人工确认，不自动应用</div>
        ) : null}
        {s.fact_change_warning ? (
          <div className="tw-sug-fact-warning" role="note"><b>事实变更提示：</b>{s.fact_change_warning}</div>
        ) : null}
        <div className="tw-sug-actions">
          <button type="button" className="btn btn-sm btn-ghost" onClick={() => onPlay(seg)}>
            <Play size={12} /> 原声回听
          </button>
          {s.review_status === 'suggested' ? (
            <>
              <button type="button" className="btn btn-sm btn-primary" disabled={busy} onClick={() => onAcceptSuggestion(s)}>
                <Check size={12} /> {highRisk ? '核对原声后确认接受' : '接受建议'}
              </button>
              <button type="button" className="btn btn-sm btn-ghost" disabled={busy} onClick={() => onRejectSuggestion(s)}>
                拒绝
              </button>
            </>
          ) : null}
          {s.review_status === 'accepted' ? (
            <button type="button" className="btn btn-sm btn-ghost" disabled={busy} onClick={() => onUndoSuggestion(s)}>
              <RotateCcw size={12} /> 撤销接受
            </button>
          ) : null}
        </div>
      </div>
    )
  }

  return (
    <article className={`tw-seg ${playing ? 'is-playing' : ''}`} style={{ '--spk-color': `var(--spk-${colorIdx % 6})` }}>
      <div className="tw-seg-meta">
        <button type="button" className="tw-play-btn" onClick={() => onPlay(seg)} title="回听该片段">
          {playing ? <Pause size={13} /> : <Play size={13} />}
          <span>{fmtMs(seg.start_ms)}–{fmtMs(seg.end_ms)}</span>
        </button>
        <span className="tw-wavrange" title="原录音 WAV 中的回听范围">
          <MapPin size={11} /> WAV {fmtMs(seg.wav_start_ms)}–{fmtMs(seg.wav_end_ms)}
        </span>
        <span className={`tw-role tw-role-${seg.role}`}>{roleText}</span>
        {seg.edited_fields && seg.edited_fields.length ? <span className="tw-chip tw-chip-edit">已人工修订</span> : null}
        {flags.map((f) => <span key={f} className="tw-chip tw-chip-warn" title={f}>{flagLabel(f)}</span>)}
      </div>

      <textarea
        className="tw-seg-text"
        value={draft}
        disabled={!editable}
        rows={Math.max(1, Math.min(5, Math.ceil((draft.length + 1) / 34)))}
        onChange={(e) => setDraft(e.target.value)}
        placeholder="（此段没有识别文本，可人工补录；不会自动虚构）"
      />

      <div className="tw-seg-tools">
        <label>
          说话人
          <select
            value={seg.speaker_cluster || ''}
            disabled={!editable}
            onChange={(e) => onEdit(seg, { speaker_cluster: e.target.value })}
          >
            {!seg.speaker_cluster ? <option value="">未识别说话人</option> : null}
            {speakerOptions.map((s) => (
              <option key={s.cluster_id} value={s.cluster_id}>{s.display_name}</option>
            ))}
          </select>
        </label>
        <label>
          角色
          <select
            value={seg.role || 'unknown'}
            disabled={!editable}
            onChange={(e) => onEdit(seg, { role: e.target.value })}
          >
            <option value="unknown">未确认</option>
            <option value="student">学生</option>
            <option value="teacher">教师</option>
            <option value="other">其他</option>
          </select>
        </label>
        <span className="tw-source" title={`时间来源：${seg.time_source}；模型原文保留不改`}>{seg.time_source}</span>
        <div className="tw-seg-actions">
          {dirty ? (
            <>
              <button type="button" className="btn btn-sm btn-primary" disabled={busy}
                onClick={() => onEdit(seg, { text: draft })}>
                <Save size={13} /> 保存文本
              </button>
              <button type="button" className="btn btn-sm btn-ghost" disabled={busy} onClick={() => setDraft(seg.text || '')}>
                放弃
              </button>
            </>
          ) : null}
          {seg.edited_fields && seg.edited_fields.length ? (
            <button type="button" className="btn btn-sm btn-ghost" disabled={busy} onClick={() => onUndo(seg)}
              title="撤销该分段最近一次人工修订，模型原始结果始终保留">
              <RotateCcw size={13} /> 撤销修订
            </button>
          ) : null}
          {seg.text === seg.raw_text && seg.speaker_cluster === seg.original_speaker_cluster ? (
            <span className="tw-unedited" title="模型原始文本与归属"><Check size={11} /> 模型原始</span>
          ) : null}
        </div>
      </div>

      {allSugs.length ? (
        <div className="tw-sugs" aria-label="纠错建议">
          <div className="tw-sugs-title">纠错建议（系统候选，未自动应用；确认后写入人工修订）</div>
          {primarySugs.map(renderSug)}
          {foldedSugs.length ? (
            <details className="tw-sug-folded" aria-label="高风险候选默认折叠">
              <summary>高风险候选 {foldedSugs.length} 条（默认折叠 · 可能改变数字/否定/限定词等事实含义 · 点击展开查看）</summary>
              <p className="tw-sug-folded-note">这些候选仍保留在数据中，未删除；系统绝不自动应用，接受前会再次提示核对原始录音。</p>
              {foldedSugs.map(renderSug)}
            </details>
          ) : null}
        </div>
      ) : null}

      {seg.raw_text !== seg.text || (seg.original_speaker_cluster && seg.original_speaker_cluster !== seg.speaker_cluster) ? (
        <div className="tw-origin">
          模型原文：<span>{seg.raw_text}</span>
          {seg.original_speaker_cluster && seg.original_speaker_cluster !== seg.speaker_cluster ? (
            <em> · 原始归属：{seg.original_speaker_label || seg.original_speaker_cluster}</em>
          ) : null}
        </div>
      ) : null}
    </article>
  )
}