import { useEffect, useState } from 'react'
import { Check, GitMerge, RotateCcw, Users } from 'lucide-react'
import { fmtMs } from '../lib/format'

const ROLE_NAMES = { unknown: '待自动确认', student: '学生', teacher: '教师', other: '其他' }
const SOURCE_NAMES = { voiceprint: '声纹自动确认', manual: '手动修订', verified: '自动确认' }

export default function SpeakerPanel({ speakers, busy, onRename, onMerge, onUndo, shortMerges = [] }) {
  const [names, setNames] = useState({})
  useEffect(() => {
    const next = {}
    for (const s of speakers || []) next[s.cluster_id] = s.custom_name || ''
    setNames(next)
  }, [speakers])

  const active = (speakers || []).filter((s) => !s.is_merged)
  const merged = (speakers || []).filter((s) => s.is_merged)
  const nameOf = (cid) => {
    const s = (speakers || []).find((x) => x.cluster_id === cid)
    return s ? s.display_name : cid
  }

  return (
    <section className="tw-panel tw-speakers">
      <div className="tw-panel-head">
        <h4><Users size={15} /> 说话人（{active.length} 个有效簇）</h4>
        <span className="tw-muted">角色自动确认：汇报中逐步建模的主讲人声纹对应「学生（主讲人）」，其他发言人对应「教师（评委）」；姓名可按需重命名或合并簇。</span>
      </div>
      <div className="tw-speaker-grid">
        {active.map((s, i) => (
          <div className="tw-speaker-card" key={s.cluster_id} style={{ '--spk-color': `var(--spk-${i % 6})` }}>
            <div className="tw-speaker-top">
              <span className="tw-dot" />
              <b>{s.display_name}</b>
              <span className="tw-muted">{s.cluster_id} · {s.own_segment_count} 段 / {fmtMs(s.own_duration_ms)}</span>
              {s.role !== 'unknown'
                ? <span className={`tw-chip tw-chip-role-${s.role}`}>{ROLE_NAMES[s.role]} · {SOURCE_NAMES[s.role_source] || '自动确认'}</span>
                : <span className="tw-chip">待自动确认</span>}
            </div>
            <div className="tw-speaker-row">
              <input
                type="text"
                value={names[s.cluster_id] || ''}
                disabled={busy}
                placeholder={s.display_name}
                maxLength={40}
                onChange={(e) => setNames((prev) => ({ ...prev, [s.cluster_id]: e.target.value }))}
              />
              <button type="button" className="btn btn-sm btn-ghost" disabled={busy || !(names[s.cluster_id] || '').trim()}
                onClick={() => onRename(s.cluster_id, (names[s.cluster_id] || s.display_name).trim())}>
                <Check size={13} /> 重命名
              </button>
            </div>
            <div className="tw-speaker-row tw-speaker-role-readonly">
              <span className="tw-muted">角色由主讲人声纹自动确认，无需手动点击确认。</span>
            </div>
            <div className="tw-speaker-row">
              <label>
                合并到
                <select value="" disabled={busy} onChange={(e) => { if (e.target.value) onMerge(s.cluster_id, e.target.value) }}>
                  <option value="">选择目标说话人…</option>
                  {active.filter((o) => o.cluster_id !== s.cluster_id).map((o) => (
                    <option key={o.cluster_id} value={o.cluster_id}>{o.display_name}</option>
                  ))}
                </select>
              </label>
              <button type="button" className="btn btn-sm btn-ghost" disabled={busy} onClick={() => onUndo(s.cluster_id)}
                title="撤销该说话人最近一次人工修订">
                <RotateCcw size={13} /> 撤销
              </button>
            </div>
            {s.merged_from && s.merged_from.length ? (
              <div className="tw-muted">已并入：{s.merged_from.map((c) => `${nameOf(c)} (${c})`).join('、')}</div>
            ) : null}
          </div>
        ))}
        {!active.length ? <div className="tw-muted">未检测到可聚类的说话人（可能是声纹模型不可用或语音过短）。</div> : null}
      </div>
      {merged.length ? (
        <div className="tw-merged-list">
          {merged.map((s) => (
            <span key={s.cluster_id} className="tw-merged-item">
              <GitMerge size={12} /> {s.display_name}（{s.cluster_id}）已合并到 {nameOf(s.merged_into)}
              <button type="button" className="tw-link" disabled={busy} onClick={() => onUndo(s.cluster_id)}>撤销合并</button>
            </span>
          ))}
        </div>
      ) : null}
      {(shortMerges || []).filter((e) => e.action !== 'kept').length ? (
        <details className="tw-audio-notes" data-testid="short-merge-notes">
          <summary>
            短片段声纹保守策略记录（{(shortMerges || []).filter((e) => e.action === 'auto_merged').length} 条自动归并 /
            {' '}{(shortMerges || []).filter((e) => e.action === 'suggested_only').length} 条人工确认建议）
          </summary>
          <ul>
            {(shortMerges || []).filter((e) => e.action !== 'kept').map((e, i) => (
              <li key={i}>
                {e.action === 'auto_merged' ? '已保守归并' : '仅建议，保留原簇'}：
                短片段 {e.cluster_id}（{e.duration_ms}ms）→ 候选 {e.candidate_cluster_id}，
                余弦 {e.cosine_to_candidate}，与次优差 {e.candidate_gap ?? '—'}，
                邻居簇 {JSON.stringify(e.neighbor_clusters || [])}，{e.reason}。
                {e.action === 'auto_merged' ? ' 原始归属已保留在 short_segment_merges 供核对。' : ' 需人工用下方“合并到”确认。'}
              </li>
            ))}
          </ul>
        </details>
      ) : null}
    </section>
  )
}