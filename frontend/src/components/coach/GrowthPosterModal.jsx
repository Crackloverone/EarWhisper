import React, { useMemo } from 'react'
import { Download, X } from 'lucide-react'
import { renderGrowthPosterDataUrl } from '../../lib/poster'
import { downloadDataUrl } from '../../lib/speech'

export default function GrowthPosterModal({ open, growth, qaSummary, username, onClose }) {
  const posterUrl = useMemo(() => {
    if (!open) return ''
    try {
      return renderGrowthPosterDataUrl({
        growth: growth || {},
        qaSummary: qaSummary || {},
        username,
        origin: 'X EarWhisper · 个人脱稿训练档案',
      })
    } catch (e) {
      return ''
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [open, growth, qaSummary, username])

  if (!open) return null

  return (
    <div className="v2-modal-backdrop v210-modal-backdrop" onClick={onClose}>
      <div className="v2-modal v210-modal-card" onClick={(e) => e.stopPropagation()} role="dialog" aria-modal="true" aria-label="脱稿蜕变报告">
        <div className="v210-modal-head">
          <div>
            <span className="v2-kicker">只属于 {username} 的训练资产</span>
            <h3>脱稿蜕变报告海报</h3>
          </div>
          <button type="button" className="v210-icon-btn" onClick={onClose} aria-label="关闭"><X size={20} /></button>
        </div>

        <div className="v210-growth-split">
          <div className="v210-growth-preview">
            {posterUrl ? <img src={posterUrl} alt="脱稿蜕变报告海报" /> : <p>海报绘制中…</p>}
          </div>
          <div className="v210-poster-actions">
            <h4>这张海报里有什么？</h4>
            <ul>
              <li>首 3 场 vs 近 3 场均分对比与净提升</li>
              <li>综合得分趋势折线（量纲独立清晰）</li>
              <li>每场耳语提示次数曲线（越低越能脱稿）</li>
              <li>错题补考销号战绩与个人训练标签</li>
            </ul>
            <p className="v210-muted">数据 100% 来自你账号在本机的真实练习记录（training.db），未掺入任何模拟数字。</p>
            <button
              type="button" className="v2-btn v2-btn-primary w-full"
              onClick={() => posterUrl && downloadDataUrl(posterUrl, `EarWhisper脱稿蜕变报告-${username}.png`)}
            >
              <Download size={17} /> 下载蜕变报告 PNG
            </button>
          </div>
        </div>
      </div>
    </div>
  )
}
