import React, { useMemo } from 'react'
import { Download, Sparkles, X } from 'lucide-react'
import { renderClinicComparePosterDataUrl } from '../../lib/poster'
import { downloadDataUrl } from '../../lib/speech'

function fmtClock(sec) {
  const n = Math.max(0, Math.round(Number(sec) || 0))
  return `${Math.floor(n / 60)}:${String(n % 60).padStart(2, '0')}`
}

function parseSecLabel(label) {
  const m = String(label || '').match(/(\d+)\s*[:分]\s*(\d+)?/)
  return m ? Number(m[1]) * 60 + Number(m[2] || 0) : 0
}

export default function ClinicCompareModal({ open, baseline = {}, after = null, keywords = [], onClose }) {
  const safeBaseline = baseline || {}
  const safeAfter = after || {}
  const hasAfter = Boolean(after && (Number(safeAfter.duration_s) > 0 || safeAfter.progress_ratio != null))

  const posterUrl = useMemo(() => {
    if (!open) return ''
    try {
      return renderClinicComparePosterDataUrl({
        baseline: safeBaseline,
        after: hasAfter ? safeAfter : {},
        keywords: keywords || [],
        origin: 'X EarWhisper · 离线耳返提词与脱稿训练',
      })
    } catch (e) {
      return ''
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [open, baseline, after, keywords])

  if (!open) return null

  const beforeSec = Number(safeBaseline.duration_s || 0) || parseSecLabel(safeBaseline.duration_label)
  const afterSec = Number(safeAfter.duration_s || 0)
  const targetS = parseSecLabel(safeBaseline.target_label || '5:00') || 300
  const deltaSec = afterSec - beforeSec
  const inSafeZone = hasAfter && afterSec > 0 && afterSec <= targetS + 5
  const afterProg = Math.round(Number(safeAfter.progress_ratio || 0) * 100)

  return (
    <div className="v2-modal-backdrop v210-modal-backdrop" onClick={onClose}>
      <div className="v2-modal v210-modal-card" onClick={(e) => e.stopPropagation()} role="dialog" aria-modal="true" aria-label="急救前后对比单">
        <div className="v210-modal-head">
          <div>
            <span className="v2-kicker">压稿 → 提词台实战 → 数据复盘闭环</span>
            <h3>急救前后实战对比单</h3>
          </div>
          <button type="button" className="v210-icon-btn" onClick={onClose} aria-label="关闭"><X size={20} /></button>
        </div>

        <div className={`v210-verdict-banner ${hasAfter ? (inSafeZone ? 'is-good' : 'is-warn') : 'is-warn'}`}>
          <Sparkles size={18} />
          <div>
            {hasAfter ? (
              <>
                <b>{inSafeZone ? `已压回安全时长（目标 ${safeBaseline.target_label || '5:00'}）！` : (deltaSec < 0 ? `比原试讲缩短了 ${Math.abs(Math.round(deltaSec))} 秒` : '本次精修稿实战复盘已生成')}</b>
                <p>精修稿在提词台以「精炼关键词」模式完成实战，耳语只给钩子词，句子由你自己说出来。</p>
              </>
            ) : (
              <>
                <b>精修稿已载入提词台（精炼关键词模式），等你开讲实战</b>
                <p>点下方「回到演讲台」→「开始提词」开口讲一轮，整篇结束后此处会自动填入真实用时、耳语次数与自我恢复，并自动弹出对比海报。</p>
              </>
            )}
          </div>
        </div>

        <div className="v210-compare-grid">
          <div className="v210-compare-col is-before">
            <h4>原稿试讲（Before）</h4>
            <div className="v210-c-row"><span>讲读时长</span><b>{beforeSec ? fmtClock(beforeSec) : (safeBaseline.duration_label || '—')}</b></div>
            <div className="v210-c-row"><span>目标时长</span><b>{safeBaseline.target_label || '5:00'}</b></div>
            <div className="v210-c-row"><span>口水词</span><b>{safeBaseline.fillers?.total ?? 0} 次</b></div>
            <div className="v210-c-row"><span>急救评分</span><b>{safeBaseline.score ?? '—'} 分</b></div>
            <p className="v210-c-note">{safeBaseline.time_verdict || `平均语速 ${safeBaseline.cpm || 0} 字/分`}</p>
          </div>
          <div className="v210-compare-col is-after">
            <h4>精修稿实战（After）</h4>
            {hasAfter ? (
              <>
                <div className="v210-c-row"><span>讲读时长</span><b>{afterSec ? fmtClock(afterSec) : '—'}</b></div>
                <div className="v210-c-row"><span>完成进度</span><b>{afterProg}%</b></div>
                <div className="v210-c-row"><span>耳语 / 卡壳</span><b>{safeAfter.whisper_count ?? 0} / {safeAfter.stall_count ?? 0} 次</b></div>
                <div className="v210-c-row"><span>自我恢复</span><b>{safeAfter.self_recoveries ?? 0} 次</b></div>
                <p className="v210-c-note">精炼关键词提示，不逐字照稿播报</p>
              </>
            ) : (
              <>
                <div className="v210-c-row"><span>提词模式</span><b>精炼关键词</b></div>
                <div className="v210-c-row"><span>实战状态</span><b>待开讲</b></div>
                <div className="v210-c-row"><span>耳语 / 卡壳</span><b>讲完后统计</b></div>
                <div className="v210-c-row"><span>自我恢复</span><b>讲完后统计</b></div>
                <p className="v210-c-note">开讲 ≥1 秒即计入场次库，整篇讲完自动回填</p>
              </>
            )}
          </div>
        </div>

        <div className="v210-kw-strip">
          <span>上台前只看这 5 个词：</span>
          <div className="v210-kw-pills">
            {(keywords || []).slice(0, 5).map((k, i) => <em key={i}>{k}</em>)}
          </div>
        </div>

        <div className="v210-poster-split">
          {posterUrl && <img src={posterUrl} alt="急救前后对比海报" />}
          <div className="v210-poster-actions">
            <p>{hasAfter ? '海报已按你这次真实试讲与实战数据绘制，可保存后发进小组群对比。' : '当前海报已包含原稿体检单与 5 个核心关键词，练完实战后可再来保存完整对比版。'}</p>
            <button
              type="button" className="v2-btn v2-btn-primary w-full"
              onClick={() => posterUrl && downloadDataUrl(posterUrl, `急救前后对比单-${new Date().toISOString().slice(0, 10)}.png`)}
            >
              <Download size={17} /> 下载对比海报 PNG
            </button>
            <button type="button" className="v2-btn v2-btn-outline w-full" onClick={onClose}>回到演讲台</button>
          </div>
        </div>
      </div>
    </div>
  )
}
