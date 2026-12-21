import { CheckCircle2, Clock, FileAudio, Library, Mic, RotateCcw, Sparkles, Timer, X, Zap } from 'lucide-react'
import { fmtDuration, fmtMs, fmtSeconds } from '../lib/format'

export default function SummaryModal({ script, stats, elapsedSeconds, onRestart, onLibrary, onClose, restarting, onOpenWorkbench }) {
  const st = stats || {}
  const progress = Math.max(0, Math.min(100, Math.round((Number(st.progress) || 0) * 100)))
  const duration = Number(st.duration_seconds || elapsedSeconds || 0)
  const totalCues = st.total_cues || (script && script.cues ? script.cues.length : 0)
  const completed = st.cues_completed ?? 0

  const cells = [
    { icon: <Clock size={15} />, label: '讲述时长', value: fmtDuration(duration), hint: '从开始到完成' },
    { icon: <CheckCircle2 size={15} />, label: '讲稿完成度', value: `${progress}%`, hint: `${completed} / ${totalCues} 句已讲` },
    { icon: <Sparkles size={15} />, label: '耳语提示', value: `${st.whisper_count || 0} 次`, hint: `接回 ${st.resume_count || 0} 次` },
    { icon: <Zap size={15} />, label: '平均响应', value: st.avg_response_ms == null ? '—' : fmtMs(st.avg_response_ms), hint: '到达阈值 → 出声' },
    { icon: <Timer size={15} />, label: '最快接回', value: st.fastest_resume_ms == null ? '—' : fmtMs(st.fastest_resume_ms), hint: '耳语后重新开口' },
    { icon: <Mic size={15} />, label: '识别字数', value: `${st.asr_chars || 0} 字`, hint: '流式 ASR 累计' },
  ]

  return (
    <div className="modal-overlay summary-overlay" onMouseDown={(e) => { if (e.target === e.currentTarget) onClose() }}>
      <div className="summary-modal" role="dialog" aria-label="演讲总结">
        <button type="button" className="icon-btn summary-close" onClick={onClose} aria-label="关闭总结">
          <X size={18} />
        </button>
        <div className="summary-mark"><CheckCircle2 size={34} /></div>
        <span className="section-kicker">SESSION COMPLETE</span>
        <h2>讲完了，<em>掌声属于你。</em></h2>
        <p className="summary-sub">
          「{script && script.title}」已经跟到稿末。{st.whisper_count ? `全程耳语只开口 ${st.whisper_count} 次，其余时间都安静地听着。` : '这一遍没有卡壳，耳语一次都没出声。'}
        </p>

        <div className="summary-grid">
          {cells.map((c) => (
            <div className="summary-cell" key={c.label}>
              <span className="summary-cell-icon">{c.icon}</span>
              <span className="summary-cell-label">{c.label}</span>
              <b>{c.value}</b>
              <small>{c.hint}</small>
            </div>
          ))}
        </div>

        <div className="summary-foot">
          <div className="summary-extra">
            <span>总卡顿时长 <b>{fmtSeconds(st.total_stalled_seconds || 0)} 秒</b></span>
            <i />
            <span>跳稿 <b>{st.jump_count || 0} 次</b></span>
            <i />
            <span>重来 <b>{st.restart_count || 0} 次</b></span>
          </div>
          <div className="summary-actions">
            {onOpenWorkbench ? (
              <button type="button" className="btn btn-ghost" onClick={onOpenWorkbench} title="回听录音、离线转写与人工校对">
                <FileAudio size={16} /> 转写与回听
              </button>
            ) : null}
            <button type="button" className="btn btn-ghost" onClick={onLibrary}>
              <Library size={16} /> 返回稿本库
            </button>
            <button type="button" className="btn btn-primary" onClick={onRestart} disabled={restarting}>
              <RotateCcw size={16} className={restarting ? 'spin' : ''} /> {restarting ? '正在重新开始…' : '再讲一次'}
            </button>
          </div>
        </div>
      </div>
    </div>
  )
}