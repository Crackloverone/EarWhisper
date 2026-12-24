import { EyeOff, Headphones, Layers, MessageSquareText, Radio, ShieldCheck, Sparkles } from 'lucide-react'

function safeArr(v) {
  return Array.isArray(v) ? v : []
}

/**
 * 脱稿自测中央舞台：只展示后端下发的论点大纲与槽位（不渲染原句文本），
 * 配合防依赖提示阶梯、老师说话闭耳语与本人开口打断提示。
 */
export default function SelfTestStage({ script, session, selfTest }) {
  const items = safeArr(selfTest && selfTest.items)
  const cueIndex = Math.max(0, Math.min(Math.max(0, items.length - 1), Number(session?.align?.cue_index || 0)))
  const curItem = items.find((it) => it && it.is_current) || items[cueIndex] || {}
  const prevItem = items[Math.max(0, (curItem.index ?? cueIndex) - 1)]
  const nextItem = items[(curItem.index ?? cueIndex) + 1]
  const cov = Math.round(Number(selfTest?.slot_coverage || 0) * 100)
  const stats = session?.stats || {}
  const lw = session?.last_whisper
  const qaCount = Number(selfTest?.qa_count || stats.qa_captured || 0)

  return (
    <section className="stage-card st-stage-card is-recite">
      <header className="stage-head">
        <div className="stage-head-left">
          <span className="stage-kicker"><Headphones size={13} /> 脱稿自测 · 论点遮稿模式</span>
          <h2 className="stage-script-title">{script?.title || '未选择稿件'}</h2>
        </div>
        <div className="stage-head-right">
          <span className="st-veil-pill"><EyeOff size={13} /> 后端真遮稿 · 不显示原句</span>
        </div>
      </header>

      <div className="st-metrics-row">
        <div className="st-metric-box">
          <span>论点槽位覆盖</span>
          <b>{selfTest?.covered_slots || 0}/{selfTest?.total_slots || 0}</b>
          <small>{cov}% · 换说法讲到要点也算</small>
        </div>
        <div className="st-metric-box">
          <span>当前提示阶梯</span>
          <b>{lw ? `L${lw.ladder_level || 1} · ${lw.ladder_label || '提示'}` : '未触发'}</b>
          <small>卡壳时逐级给提示，不直接报全文</small>
        </div>
        <div className="st-metric-box">
          <span>本人开口打断播报</span>
          <b>{stats.barge_in_count || 0} 次</b>
          <small>你一张嘴耳语即停，内容照录</small>
        </div>
        <div className="st-metric-box">
          <span>场外提问记录</span>
          <b>{qaCount} 条</b>
          <small>非讲者说话自动闭耳语</small>
        </div>
      </div>

      <div className="stage-body st-stage-body">
        <div className="stage-prev is-empty">
          <span className="stage-label">上一论点</span>
          <p>{prevItem && prevItem.index !== curItem.index ? prevItem.outline : '—— 从这里开始凭记忆开讲 ——'}</p>
        </div>

        <div className="st-focus-outline">
          <span className="stage-label">当前论点大纲（第 {(curItem.index ?? cueIndex) + 1} 句 / 共 {items.length || script?.cues?.length || 0} 句）</span>
          <h3>{curItem.outline || selfTest?.current_outline || '讲出这一段的要点，系统会自动追踪槽位覆盖'}</h3>
          <div className="st-slots-wrap">
            {safeArr(curItem.slots).map((slot, i) => {
              const hit = Array.isArray(curItem.covered) && !!curItem.covered[i]
              return (
                <span key={`${slot}-${i}`} className={`st-slot-chip ${hit ? 'is-hit' : ''}`}>
                  {hit ? '✓ ' : '○ '}{slot}
                </span>
              )
            })}
            {!curItem.slots?.length && <span className="st-slot-muted">开口讲完后自动点亮已覆盖的论点槽位</span>}
          </div>
        </div>

        <div className="stage-next">
          <span className="stage-label">下一论点预告</span>
          <p>{nextItem ? nextItem.outline : '最后一个论点讲完后即可结束自测并查看进步复盘'}</p>
        </div>
      </div>

      {lw ? (
        <div className="st-whisper-banner">
          <Sparkles size={15} />
          <div>
            <b>耳语提示（{lw.source_label || lw.ladder_label || `第 ${lw.ladder_level || 1} 级`}）</b>
            <p>{lw.text}</p>
          </div>
          <span className="st-whisper-tip">直接开口接话即可打断播报</span>
        </div>
      ) : (
        <div className="st-ladder-note">
          <Layers size={14} />
          <span>防依赖提示阶梯：思路大纲 → 关键词槽位 → 短桥接 → 半句骨架 → 原句兜底（先看自己想，越卡才越给，策略由历史接回率自学习调节）</span>
        </div>
      )}

      {(selfTest?.stall_fusion?.enabled || selfTest?.emotion?.latest) ? (
        <div className="st-ladder-note" style={{ flexWrap: 'wrap', gap: 12, marginBottom: 10 }}>
          {selfTest?.stall_fusion?.enabled && (
            <span>
              <b>声学-文本融合卡壳倾向</b>：{Math.round(Number(selfTest.stall_fusion.s_stall || 0) * 100)}%
              （模型口径：{selfTest.stall_fusion.model_kind && selfTest.stall_fusion.model_kind !== 'heuristic_fallback' ? '学习分类器' : '启发式回退'}；本场合融合命中 {selfTest.stall_fusion.hits || 0} 次）
            </span>
          )}
          {selfTest?.emotion?.latest?.emotion_label_zh && (
            <span>
              <b>语气情绪参考</b>：{selfTest.emotion.latest.emotion_label_zh}
              {selfTest.emotion.soft_pace_factor ? ` · 语速软参考 ×${Number(selfTest.emotion.soft_pace_factor).toFixed(2)}` : ''}
              （粗粒度声学参考，不作硬触发）
            </span>
          )}
        </div>
      ) : null}

      <div className="st-outline-strip">
        <div className="st-outline-strip-head">
          <span><ShieldCheck size={13} /> 全篇论点脉络（遮稿）</span>
          <span>已完成 {items.filter((x) => x.is_done).length} / {items.length}</span>
        </div>
        <div className="st-outline-chips">
          {items.map((it) => (
            <span
              key={it.index}
              title={`第 ${it.index + 1} 句：${it.outline}（卡壳 ${it.stalls} 次，提示 ${it.whispers} 次）`}
              className={`st-outline-chip ${it.is_current ? 'is-current' : ''} ${it.is_done ? 'is-done' : ''}`}
            >
              {it.index + 1}. {it.outline}
              {it.stalls > 0 ? <em>·卡{it.stalls}</em> : null}
            </span>
          ))}
        </div>
      </div>

      {session?.st_qa_items?.length > 0 ? (
        <div className="st-qa-panel">
          <div className="st-outline-strip-head"><span><MessageSquareText size={13} /> 刚刚记录的场外提问</span></div>
          {session.st_qa_items.slice(0, 3).map((q, i) => (
            <div key={`${q.id || i}`} className="st-qa-item">
              <Radio size={13} />
              <div>
                <p>{q.question_text}</p>
                {safeArr(q.linked_keywords).length > 0 && (
                  <small>关联本段论点：{safeArr(q.linked_keywords).join(' / ')}</small>
                )}
              </div>
            </div>
          ))}
        </div>
      ) : null}
    </section>
  )
}
