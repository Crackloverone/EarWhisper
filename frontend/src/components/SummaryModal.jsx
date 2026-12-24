import { useState } from 'react'
import {
  AlertTriangle, Award, CheckCircle2, ChevronDown, ChevronUp, Clock, History, Layers,
  Library, ListChecks, Loader2, Mic, RotateCcw, Sparkles, Target, Timer, TrendingUp, X, Zap,
} from 'lucide-react'
import { fmtDuration, fmtMs, fmtSeconds } from '../lib/format'

const DIM_META = [
  { key: 'coverage', label: '内容覆盖' },
  { key: 'accuracy', label: '字词准确' },
  { key: 'fluency', label: '流畅程度' },
  { key: 'independence', label: '脱稿独立' },
]

function ReciteScorePanel({ state, evalMode, onRetryScore }) {
  const [showAllCues, setShowAllCues] = useState(false)
  const st = state || {}
  const report = st.report
  const status = report && st.status !== 'error' ? 'done' : (st.status || 'idle')
  const modeLabel = (report && report.eval_mode) || evalMode || 'key_points'
  const modeText = modeLabel === 'strict' ? '严格逐字评测' : '语义得分点评测'

  if (!report || status !== 'done') {
    const isErr = st.status === 'error'
    return (
      <div className="recite-score-box is-pending">
        <div className="recite-score-pending-head">
          <span className="recite-score-pending-icon">
            {isErr ? <AlertTriangle size={22} /> : <Loader2 size={24} className="spin" />}
          </span>
          <div>
            <b>{isErr ? '大模型评分生成遇到问题' : '本地大模型正在给你的整篇背诵打分…'}</b>
            <p>
              {isErr
                ? (st.message || '评分服务暂时未响应，可点击下方按钮重试；客观统计已列在下方。')
                : '正在汇总你整篇实际说出的转写、得分点命中与提示依赖情况，交给本地 Qwen 进行综合评判（通常约 3–15 秒）。'}
            </p>
          </div>
        </div>
        <div className="recite-score-skeleton">
          <i style={{ width: '68%' }} />
          <i style={{ width: '92%' }} />
          <i style={{ width: '84%' }} />
        </div>
        <div className="recite-score-pending-foot">
          <span>{modeText} · 报告生成中页面会自动更新，无需关闭</span>
          {isErr ? (
            <button type="button" className="btn btn-ghost recite-retry-btn" onClick={() => onRetryScore && onRetryScore(true)}>
              <RotateCcw size={14} /> 重试评分
            </button>
          ) : null}
        </div>
      </div>
    )
  }

  const dims = report.dimensions || {}
  const strengths = Array.isArray(report.strengths) ? report.strengths.filter(Boolean) : []
  const priority = Array.isArray(report.priority_items) ? report.priority_items : []
  const cueDetails = Array.isArray(report.cue_details) ? report.cue_details : []
  const history = Array.isArray(st.history) ? st.history.filter((h) => h && h.score != null) : []
  const prevScore = history.length ? Number(history[history.length - 1].score) : null
  const curScore = Number(report.score)
  const delta = prevScore != null && !Number.isNaN(curScore) && !Number.isNaN(prevScore) ? Math.round(curScore - prevScore) : null

  return (
    <div className={`recite-score-box${report.fallback ? ' is-fallback' : ''}`}>
      <div className="recite-score-hero">
        <div className="recite-score-badge">
          <span className="recite-score-num">{report.score}</span>
          <span className="recite-score-outof">/ 100 · {report.grade || '已评级'}</span>
        </div>
        <div className="recite-score-hero-main">
          <div className="recite-score-tags">
            {report.fallback ? (
              <span className="recite-tag is-warn"><AlertTriangle size={12} /> 规则兜底评分（大模型未参与）</span>
            ) : report.provider === 'rule' ? (
              <span className="recite-tag"><Layers size={12} /> 本地客观规则评分</span>
            ) : (
              <span className="recite-tag is-llm"><Sparkles size={12} /> Qwen 大模型综合评分{report.model ? ` · ${report.model}` : ''}</span>
            )}
            <span className="recite-tag is-plain">{modeText}</span>
          </div>
          <p className="recite-score-summary">{report.summary}</p>
          {report.fallback && report.fallback_reason ? (
            <small className="recite-fallback-reason">大模型调用未成功（{String(report.fallback_reason).slice(0, 80)}），已自动使用本地规则给出客观分。</small>
          ) : null}
          {delta !== null ? (
            <div className={`recite-delta ${delta >= 0 ? 'is-up' : 'is-down'}`}>
              <TrendingUp size={13} /> 较上次背诵（{Math.round(prevScore)} 分）{delta >= 0 ? `进步 +${delta}` : `变化 ${delta}`} 分
            </div>
          ) : null}
        </div>
      </div>

      <div className="recite-dims">
        {DIM_META.map((d) => {
          const val = Math.max(0, Math.min(100, Number(dims[d.key]) || 0))
          return (
            <div className="recite-dim" key={d.key}>
              <div className="recite-dim-head"><span>{d.label}</span><b>{Math.round(val)}</b></div>
              <div className="recite-dim-bar"><i style={{ width: `${val}%` }} /></div>
            </div>
          )
        })}
      </div>

      {strengths.length ? (
        <div className="recite-block">
          <div className="recite-block-title"><Award size={14} /> 这次背得好的地方</div>
          <ul className="recite-strength-list">
            {strengths.slice(0, 4).map((s, i) => (
              <li key={i}><CheckCircle2 size={13} /><span>{s}</span></li>
            ))}
          </ul>
        </div>
      ) : null}

      <div className="recite-block">
        <div className="recite-block-title">
          <Target size={14} /> {priority.length ? '优先重背这几句（由整篇表现定位）' : '整篇表现均衡，无需重点重背'}
        </div>
        {priority.length ? (
          <div className="recite-priority-list">
            {priority.slice(0, 5).map((p) => {
              const pIssue = p.issue || (p.reason || '').split('；')[0] || '这一句掌握还不够牢'
              const pSug = p.suggestion || ''
              return (
                <div className="recite-priority-item" key={p.cue_index}>
                  <span className="recite-priority-no">第 {(Number(p.cue_index) || 0) + 1} 句</span>
                  <div className="recite-priority-body">
                    <div className="recite-priority-text">{p.text}</div>
                    <div className="recite-priority-issue">{pIssue}{pSug ? ` · 建议：${pSug}` : ''}</div>
                  </div>
                </div>
              )
            })}
          </div>
        ) : (
          <p className="recite-empty-note">恭喜！本次已尝试的句子覆盖和独立度都不错，可以隔一天再背一次巩固长期记忆。</p>
        )}
      </div>

      {history.length ? (
        <div className="recite-history-row">
          <span className="recite-history-label"><History size={12} /> 本篇历次得分</span>
          <div className="recite-history-items">
            {history.slice(-5).map((h, idx) => (
              <span key={h.report_id || idx} className="recite-history-chip">{Math.round(Number(h.score))}</span>
            ))}
            <span className="recite-history-chip is-current">{Math.round(curScore)}</span>
          </div>
        </div>
      ) : null}

      {cueDetails.length ? (
        <div className="recite-cues-toggle-wrap">
          <button type="button" className="recite-cues-toggle" onClick={() => setShowAllCues((v) => !v)}>
            <ListChecks size={13} /> {showAllCues ? '收起逐句对照' : `查看逐句背诵对照（共 ${cueDetails.length} 句）`}
            {showAllCues ? <ChevronUp size={13} /> : <ChevronDown size={13} />}
          </button>
          {showAllCues ? (
            <div className="recite-cue-table">
              {cueDetails.map((r) => (
                <div className={`recite-cue-row${r.attempted ? '' : ' is-missing'}`} key={r.cue_index}>
                  <div className="recite-cue-row-head">
                    <b>#{r.cue_index + 1}</b>
                    <span>{r.attempted ? `覆盖 ${Math.round((r.coverage || 0) * 100)}% · 逐字 ${Math.round((r.verbatim || 0) * 100)}%` : '本句未讲到'}</span>
                    <span>最深提示：{r.max_stage_label || '无（独立背出）'}</span>
                  </div>
                  <div className="recite-cue-ref">原稿：{r.text}</div>
                  {r.spoken ? <div className="recite-cue-spoken">你说：{r.spoken}</div> : null}
                </div>
              ))}
            </div>
          ) : null}
        </div>
      ) : null}

      {onRetryScore ? (
        <div className="recite-score-actions-inline">
          <button type="button" className="recite-link-btn" onClick={() => onRetryScore(true)}>
            <RotateCcw size={12} /> 重新调用大模型评分
          </button>
          <span>评分依据：你本次真实说出的 {report.transcript_chars || 0} 字转写内容</span>
        </div>
      ) : null}
    </div>
  )
}

export default function SummaryModal({
  script, stats, elapsedSeconds, onRestart, onLibrary, onClose, restarting,
  reciteMode = false, reciteScoreState = null, evalMode = 'key_points', onRetryScore = null,
}) {
  const st = stats || {}
  const progress = Math.max(0, Math.min(100, Math.round((Number(st.progress) || 0) * 100)))
  const duration = Number(st.duration_seconds || elapsedSeconds || 0)
  const totalCues = st.total_cues || (script && script.cues ? script.cues.length : 0)
  const completed = st.cues_completed ?? 0

  const cells = reciteMode
    ? [
      { icon: <Clock size={15} />, label: '背诵用时', value: fmtDuration(duration), hint: '从开始到结束' },
      { icon: <CheckCircle2 size={15} />, label: '已背句数', value: `${completed} / ${totalCues}`, hint: `稿面进度 ${progress}%` },
      { icon: <Sparkles size={15} />, label: '收到提示', value: `${st.whisper_count || 0} 次`, hint: '越少越接近纯脱稿' },
      { icon: <Zap size={15} />, label: '接回次数', value: `${st.resume_count || 0} 次`, hint: '提示后重新接上' },
      { icon: <Timer size={15} />, label: '最快接回', value: st.fastest_resume_ms == null ? '—' : fmtMs(st.fastest_resume_ms), hint: '耳语后重新开口' },
      { icon: <Mic size={15} />, label: '识别字数', value: `${st.asr_chars || 0} 字`, hint: '整篇发言累计' },
    ]
    : [
      { icon: <Clock size={15} />, label: '讲述时长', value: fmtDuration(duration), hint: '从开始到完成' },
      { icon: <CheckCircle2 size={15} />, label: '讲稿完成度', value: `${progress}%`, hint: `${completed} / ${totalCues} 句已讲` },
      { icon: <Sparkles size={15} />, label: '耳语提示', value: `${st.whisper_count || 0} 次`, hint: `接回 ${st.resume_count || 0} 次` },
      { icon: <Zap size={15} />, label: '平均响应', value: st.avg_response_ms == null ? '—' : fmtMs(st.avg_response_ms), hint: '到达阈值 → 出声' },
      { icon: <Timer size={15} />, label: '最快接回', value: st.fastest_resume_ms == null ? '—' : fmtMs(st.fastest_resume_ms), hint: '耳语后重新开口' },
      { icon: <Mic size={15} />, label: '识别字数', value: `${st.asr_chars || 0} 字`, hint: '流式 ASR 累计' },
    ]

  return (
    <div className="modal-overlay summary-overlay" onMouseDown={(e) => { if (e.target === e.currentTarget) onClose() }}>
      <div className={`summary-modal${reciteMode ? ' is-recite' : ''}`} role="dialog" aria-label={reciteMode ? '背诵评分报告' : '演讲总结'}>
        <button type="button" className="icon-btn summary-close" onClick={onClose} aria-label="关闭总结">
          <X size={18} />
        </button>
        <div className="summary-mark"><CheckCircle2 size={34} /></div>
        <span className="section-kicker">{reciteMode ? 'RECITATION REPORT' : 'SESSION COMPLETE'}</span>
        {reciteMode ? (
          <>
            <h2>背完了，<em>看看这次的真水平。</em></h2>
            <p className="summary-sub">
              「{script && script.title}」本次背诵已结束。分数依据你实际说出的内容、要点覆盖与提示依赖生成，而不是只看背了多久。
            </p>
            <ReciteScorePanel state={reciteScoreState} evalMode={evalMode} onRetryScore={onRetryScore} />
            <div className="recite-subgrid-title">过程与提示统计</div>
          </>
        ) : (
          <>
            <h2>讲完了，<em>掌声属于你。</em></h2>
            <p className="summary-sub">
              「{script && script.title}」已经跟到稿末。{st.whisper_count ? `全程耳语只开口 ${st.whisper_count} 次，其余时间都安静地听着。` : '这一遍没有卡壳，耳语一次都没出声。'}
            </p>
          </>
        )}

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
            <span>总停顿时长 <b>{fmtSeconds(st.total_stalled_seconds || 0)} 秒</b></span>
            <i />
            <span>跳稿 <b>{st.jump_count || 0} 次</b></span>
            <i />
            <span>重来 <b>{st.restart_count || 0} 次</b></span>
          </div>
          <div className="summary-actions">
            <button type="button" className="btn btn-ghost" onClick={onLibrary}>
              <Library size={16} /> 返回稿本库
            </button>
            <button type="button" className="btn btn-primary" onClick={onRestart} disabled={restarting}>
              <RotateCcw size={16} className={restarting ? 'spin' : ''} /> {restarting ? '正在重新开始…' : (reciteMode ? '再背一遍' : '再讲一次')}
            </button>
          </div>
        </div>
      </div>
    </div>
  )
}
