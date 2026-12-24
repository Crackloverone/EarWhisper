import { useCallback, useEffect, useMemo, useState } from 'react'
import { AlertTriangle, BarChart3, BrainCircuit, CheckCircle2, Database, FlaskConical, Layers, Loader2, MessageSquareText, RefreshCw, Sparkles, TrendingUp, X } from 'lucide-react'
import { api } from '../lib/api'

const STRATEGY_LABELS = {
  ladder_keywords: '关键词槽位',
  ladder_bridge: '短桥接阶梯',
  brain: '灵魂搭档提示',
  condensed: '精炼关键词',
  script_direct: '原稿直提',
}

const SCENE_TABS = [
  { key: 'all', label: '全部场景' },
  { key: 'speech', label: '演讲' },
  { key: 'defense', label: '答辩' },
  { key: 'recite', label: '背诵' },
]

const SCENE_NAMES = { speech: '演讲', defense: '答辩', recite: '背诵' }

const SCENE_HINTS = {
  all: '演讲（含普通提词与脱稿自测）、答辩、背诵三种场景在点击「开始」并结束后都会自动记录，无需额外开启自测开关。',
  speech: '包含普通演讲提词与脱稿自测两类练习：自测开启时按论点覆盖与防依赖阶梯计自测分，普通演讲按完成进度与提示控制计过程参考分。',
  defense: '包含提词会话内的汇报过程记录，以及老答辩库中已完成的整场答辩记录（整场记录可在「答辩复盘」中查看完整纪要与师生发言标注）。',
  recite: '每次背诵结束自动记录过程数据；若已开启「结束后大模型综合评分」，评分完成后本页会自动更新为整篇综合总分与等级（未出分前显示过程参考分）。',
}

function sceneOf(s) {
  const m = String(s?.mode || '')
  if (m === 'recite' || s?.summary?.scene_mode === 'recite') return 'recite'
  if (m === 'defense' || s?.summary?.scene_mode === 'defense') return 'defense'
  return 'speech'
}

function hasSessionScore(s) {
  const sk = s?.summary?.score_kind
  if (sk === 'none') return false
  if (s?.summary?.source === 'defense_record') return false
  return Number.isFinite(Number(s?.score))
}

function scoreKindLabel(s) {
  const k = s?.summary?.score_kind
  if (k === 'recite_overall') return '综合分'
  if (k === 'recite_process') return '过程分'
  if (k === 'self_test' || s?.mode === 'self_test') return '自测分'
  return '参考分'
}

function sourceLabel(s) {
  if (s?.summary?.source === 'defense_record') return '整场答辩记录'
  if (s?.mode === 'self_test') return '脱稿自测'
  const sc = sceneOf(s)
  if (sc === 'recite') return '背诵练习'
  if (sc === 'defense') return '答辩提词'
  return '演讲提词'
}

function offlineStatusText(st) {
  const map = {
    done: '离线纪要已完成',
    completed: '离线纪要已完成',
    running: '离线复盘生成中',
    processing: '离线复盘生成中',
    pending: '待离线转写/复盘',
    queued: '排队转写中',
    not_requested: '未请求离线复盘',
    transcribing: '离线转写中',
    reviewed: '离线纪要已完成',
    failed: '离线复盘失败',
    error: '离线复盘失败',
  }
  return map[String(st || '')] || (st ? String(st) : '')
}

function safeParseJson(v, fallback = []) {
  if (Array.isArray(v)) return v
  if (typeof v === 'string') {
    try { return JSON.parse(v) } catch (e) { return fallback }
  }
  return fallback
}

function fmtTime(sec) {
  const n = Number(sec)
  if (!Number.isFinite(n) || n <= 0) return '—'
  // 兼容旧库曾写入 monotonic 秒数的情况
  const wallSec = n < 1_000_000_000 ? n + (Date.now() / 1000 - performance.now() / 1000) : n
  const d = new Date(wallSec * 1000)
  if (Number.isNaN(d.getTime())) return '—'
  const pad = (x) => String(x).padStart(2, '0')
  return `${pad(d.getMonth() + 1)}-${pad(d.getDate())} ${pad(d.getHours())}:${pad(d.getMinutes())}`
}

function fmtDur(s) {
  const n = Math.max(0, Math.round(Number(s) || 0))
  return `${Math.floor(n / 60)}分${n % 60}秒`
}

// 仅供演示界面使用的虚拟样例（纯前端内存，绝不写库，界面显著标注仿真示例）
function buildDemoData() {
  const scores = [46, 52, 51, 59, 63, 66, 72, 74, 79, 83]
  const covs = [42, 48, 51, 57, 60, 66, 69, 74, 80, 86]
  const base = 1767000000
  const sessions = scores.map((sc, i) => ({
    id: `demo-${i + 1}`,
    mode: 'self_test',
    script_title: '示例稿 · 科技创新自立自强',
    started_at: base + i * 86400,
    ended_at: base + i * 86400 + 420,
    duration_s: 420 - i * 9,
    score: sc,
    slot_total: 40,
    slot_hit: Math.round(covs[i] * 0.4),
    progress_ratio: 0.92 + i * 0.008,
    whisper_count: 18 - i,
    stall_count: 18 - i,
    self_recoveries: Math.max(1, i * 2 - 1),
    hint_resumed: Math.max(0, 16 - i * 2),
    barge_in_count: Math.max(0, 6 - Math.floor(i / 2)),
    qa_count: (i % 3) + 1,
    avg_ladder_level: Number((3.6 - i * 0.22).toFixed(2)),
    mean_resume_s: Number((5.8 - i * 0.35).toFixed(2)),
    summary: { scene_mode: 'speech', score_kind: 'self_test', self_test: true },
  }))
  return {
    sessions,
    weakest_cues: [
      { cue_index: 6, text_preview: '自主可控与底层软硬件协同创新要点', mastery_score: 41, stalls: 11, hints: 9, slot_hits: 3, slot_total: 5 },
      { cue_index: 12, text_preview: '边缘推理与传统云端方案的延迟对比', mastery_score: 52, stalls: 8, hints: 6, slot_hits: 4, slot_total: 6 },
      { cue_index: 18, text_preview: '答辩现场声纹门控与抗干扰设计细节', mastery_score: 63, stalls: 6, hints: 4, slot_hits: 4, slot_total: 5 },
    ],
    qa_items: [
      { id: 1, question_text: '你们在断网环境下还能用本地大模型做证据约束复盘吗？', linked_keywords: ['离线', '本地大模型'], created_at: base + 8 * 86400 },
      { id: 2, question_text: '和直接看纸质书背稿相比，你们系统的核心优势是什么？', linked_keywords: ['脱稿自测', '进步档案'], created_at: base + 9 * 86400 },
    ],
    policy_stats: {
      ladder_keywords: { trials: 42, successes: 29, recent: [1, 1, 0, 1, 1] },
      ladder_bridge: { trials: 35, successes: 27, recent: [1, 1, 1, 0, 1] },
      brain: { trials: 24, successes: 20, recent: [1, 1, 1, 1, 0] },
    },
    benchmarks: [
      { id: 1, benchmark: 'self_test_virtual_sim', kind: 'virtual_sim', metrics: { stall_recall: 1.0, smooth_false_rate: 0.0, scenes: 36 }, notes: '虚拟时钟仿真（非真人实测）' },
      { id: 2, benchmark: 'two_stage_wake_confirm', kind: 'audio_replay', metrics: { samples: 24, false_exec_rate: 0.0, pass_rate: 0.96 }, notes: '固定合成语音回放（N=24 条，非真人现场实测）' },
    ],
  }
}

function TrendChart({ sessions, sceneTab }) {
  const scored = (sessions || []).filter(hasSessionScore).slice(-20)
  const scoreLabel = sceneTab === 'recite' ? '背诵综合分（未出分场次为过程分）'
    : sceneTab === 'defense' ? '汇报表现参考分'
    : sceneTab === 'speech' ? '训练分（自测分为综合口径）' : '训练得分'
  if (scored.length < 2) {
    return (
      <div className="tr-empty-line">
        {scored.length === 1
          ? '当前场景已有 1 场计分记录，再完成至少 1 场即可看到纵向进步曲线'
          : '当前场景完成至少 2 场有效练习后，这里会出现得分与内容覆盖率的纵向进步曲线'}
      </div>
    )
  }
  const covOf = (s) => (Number(s.slot_total || 0) > 0
    ? (Number(s.slot_hit || 0) / Number(s.slot_total)) * 100
    : Number(s.progress_ratio || 0) * 100)
  const W = 680, H = 210, L = 40, R = 20, T = 20, B = 32
  const x = (i) => L + (i * (W - L - R)) / (scored.length - 1)
  const y = (v) => T + ((100 - Math.max(0, Math.min(100, Number(v) || 0))) / 100) * (H - T - B)
  const pScore = scored.map((s, i) => `${x(i).toFixed(1)},${y(s.score).toFixed(1)}`).join(' ')
  const pCov = scored.map((s, i) => `${x(i).toFixed(1)},${y(covOf(s)).toFixed(1)}`).join(' ')

  return (
    <div className="tr-chart-wrap">
      <div className="tr-chart-legend">
        <span><i className="tr-dot is-score" /> {scoreLabel}</span>
        <span><i className="tr-dot is-cov" /> 内容覆盖率（进度 / 槽位）</span>
        <span className="tr-muted">横轴：按时间正序的场次</span>
      </div>
      <svg viewBox={`0 0 ${W} ${H}`} className="tr-trend-svg" role="img" aria-label="训练分数与覆盖率趋势">
        {[0, 25, 50, 75, 100].map((tick) => (
          <g key={tick}>
            <line x1={L} x2={W - R} y1={y(tick)} y2={y(tick)} stroke="rgba(0,0,0,0.08)" strokeDasharray={tick === 0 ? '' : '3 4'} />
            <text x={L - 8} y={y(tick) + 4} textAnchor="end" fontSize="10" fill="#8a8276">{tick}</text>
          </g>
        ))}
        <polyline points={pScore} fill="none" stroke="#d76038" strokeWidth="2.6" strokeLinecap="round" strokeLinejoin="round" />
        <polyline points={pCov} fill="none" stroke="#3f8f6b" strokeWidth="2.4" strokeLinecap="round" strokeLinejoin="round" strokeDasharray="5 3" />
        {scored.map((s, i) => (
          <g key={s.id || i}>
            <circle cx={x(i)} cy={y(s.score)} r="3.6" fill="#d76038">
              <title>{`第 ${i + 1} 场（${fmtTime(s.ended_at)}）得分 ${Number(s.score || 0).toFixed(1)} · ${s.script_title || ''}`}</title>
            </circle>
            <text x={x(i)} y={H - 10} textAnchor="middle" fontSize="10" fill="#8a8276">{i + 1}</text>
          </g>
        ))}
      </svg>
    </div>
  )
}

export default function TrainingReviewModal({ onClose, scriptId = '', notify }) {
  const [data, setData] = useState(null)
  const [loading, setLoading] = useState(true)
  const [demoMode, setDemoMode] = useState(false)
  const [sceneTab, setSceneTab] = useState('all')
  const [wrong, setWrong] = useState('')
  const [right, setRight] = useState('')
  const [termBusy, setTermBusy] = useState(false)

  const loadReal = useCallback(async () => {
    setLoading(true)
    try {
      // 不按当前稿本过滤，三场景全部稿本都汇总查看
      const ov = await api.trainingProgress('', 80)
      setData(ov)
      setDemoMode(false)
    } catch (e) {
      notify && notify(e.message || '加载进步复盘失败', 'error')
      setData({ sessions: [], weakest_cues: [], qa_items: [], policy_stats: {}, benchmarks: [] })
    } finally {
      setLoading(false)
    }
  }, [notify])

  useEffect(() => { loadReal() }, [loadReal])

  // 切回浏览器标签页时自动刷新一次，练完回来立即看到新场次
  useEffect(() => {
    const onVis = () => {
      if (document.visibilityState === 'visible' && !demoMode) loadReal()
    }
    document.addEventListener('visibilitychange', onVis)
    return () => document.removeEventListener('visibilitychange', onVis)
  }, [demoMode, loadReal])

  useEffect(() => {
    const onKey = (e) => { if (e.key === 'Escape') onClose() }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [onClose])

  const view = useMemo(() => (demoMode ? buildDemoData() : data), [demoMode, data])
  const sessions = useMemo(() => view?.sessions || [], [view])

  const sceneCounts = useMemo(() => {
    const c = { all: sessions.length, speech: 0, defense: 0, recite: 0 }
    sessions.forEach((s) => { c[sceneOf(s)] += 1 })
    return c
  }, [sessions])

  const filteredSessions = useMemo(
    () => (sceneTab === 'all' ? sessions : sessions.filter((s) => sceneOf(s) === sceneTab)),
    [sessions, sceneTab],
  )

  const summary = useMemo(() => {
    const list = filteredSessions
    if (!list.length) return null
    const avg = (arr, fn) => (arr.length ? arr.reduce((acc, s) => acc + fn(s), 0) / arr.length : 0)
    const scored = list.filter(hasSessionScore)
    const totalStalls = list.reduce((a, s) => a + Number(s.stall_count || 0), 0)
    const whisperSum = list.reduce((a, s) => a + Number(s.whisper_count || 0), 0)
    const hintResumed = list.reduce((a, s) => a + Number(s.hint_resumed || 0), 0)
    const selfRec = list.reduce((a, s) => a + Number(s.self_recoveries || 0), 0)
    const covList = list.filter((s) => Number(s.slot_total || 0) > 0 || s.summary?.source !== 'defense_record')
    const covAvg = covList.length
      ? avg(covList, (s) => (Number(s.slot_total || 0) > 0
        ? Number(s.slot_hit || 0) / Number(s.slot_total)
        : Number(s.progress_ratio || 0)) * 100)
      : 0
    const avgScore = scored.length ? avg(scored, (s) => Number(s.score || 0)) : null
    const bestScore = scored.length ? Math.max(...scored.map((s) => Number(s.score || 0))) : null
    const scoreTitle = sceneTab === 'recite' ? '平均背诵得分'
      : sceneTab === 'defense' ? '平均汇报得分'
      : sceneTab === 'speech' ? '平均训练得分' : '平均得分'
    return {
      count: list.length,
      sceneBreakdown: `演讲 ${list.filter((s) => sceneOf(s) === 'speech').length} · 答辩 ${list.filter((s) => sceneOf(s) === 'defense').length} · 背诵 ${list.filter((s) => sceneOf(s) === 'recite').length}`,
      scoreTitle,
      avgScore: avgScore !== null ? avgScore.toFixed(1) : '—',
      bestScore: bestScore !== null ? bestScore.toFixed(1) : '—',
      scoredCount: scored.length,
      cov: covAvg.toFixed(1),
      resumeRate: totalStalls ? Math.min(100, Math.round((hintResumed / Math.max(1, totalStalls)) * 100)) : (hintResumed ? 100 : 0),
      whisperSum,
      avgWhisper: avg(list, (s) => Number(s.whisper_count || 0)).toFixed(1),
      selfRec,
      hasProcessData: list.some((s) => s.summary?.source !== 'defense_record'),
    }
  }, [filteredSessions, sceneTab])

  const submitTerm = async (e) => {
    e.preventDefault()
    if (!wrong.trim() || !right.trim()) return
    setTermBusy(true)
    try {
      await api.submitTermFeedback(wrong.trim(), right.trim())
      notify && notify(`已记住纠错：「${wrong.trim()}」→「${right.trim()}」，后续实时识别自动纠偏并加入高优先热词`, 'success')
      setWrong('')
      setRight('')
    } catch (err) {
      notify && notify(err.message || '保存纠错失败', 'error')
    } finally {
      setTermBusy(false)
    }
  }

  const policyEntries = Object.entries(view?.policy_stats || {}).filter(([, v]) => v && typeof v === 'object')

  return (
    <div className="modal-overlay tr-review-overlay" onMouseDown={(e) => { if (e.target === e.currentTarget) onClose() }}>
      <div className="tr-review-modal" role="dialog" aria-label="自测与训练纵向进步复盘">
        <header className="tr-review-head">
          <div>
            <span className="section-kicker"><BarChart3 size={13} /> COACHING PROGRESS · training.db</span>
            <h2>自测复盘 · 演讲 / 答辩 / 背诵训练档案</h2>
            <p className="tr-muted">演讲、答辩、背诵结束后均自动记录到本地（Web 与桌面端共用同一训练库）；不改动老答辩库。</p>
          </div>
          <div className="tr-head-actions">
            <button type="button" className="btn btn-sm btn-soft" onClick={loadReal} disabled={loading}>
              <RefreshCw size={14} className={loading ? 'spin' : ''} /> 刷新真实数据
            </button>
            <button
              type="button"
              className={`btn btn-sm ${demoMode ? 'btn-primary' : 'btn-ghost'}`}
              onClick={() => setDemoMode((v) => !v)}
            >
              <FlaskConical size={14} /> {demoMode ? '切回真实数据' : '演示样例（仿真）'}
            </button>
            <button type="button" className="icon-btn" onClick={onClose} aria-label="关闭复盘页"><X size={18} /></button>
          </div>
        </header>

        <div className="tr-scene-bar">
          <div className="tr-scene-tabs" role="tablist" aria-label="按场景查看复盘">
            {SCENE_TABS.map((t) => (
              <button
                key={t.key}
                type="button"
                role="tab"
                aria-selected={sceneTab === t.key}
                className={`tr-scene-tab ${sceneTab === t.key ? 'is-active' : ''}`}
                onClick={() => setSceneTab(t.key)}
              >
                {t.label}
                <span className="tr-scene-count">{sceneCounts[t.key] || 0}</span>
              </button>
            ))}
          </div>
          <p className="tr-scene-hint">{SCENE_HINTS[sceneTab]}</p>
        </div>

        {demoMode ? (
          <div className="tr-sim-banner">
            <AlertTriangle size={15} />
            <span>当前展示的是<strong>仿真示例数据（非实测）</strong>，由前端内存临时生成用于演示界面与汇报，未写入 training.db；切回「真实数据」可查看本机实际训练记录。</span>
          </div>
        ) : null}

        {loading && !data ? (
          <div className="tr-loading"><Loader2 className="spin" size={22} /> 正在读取训练档案…</div>
        ) : !view || !sessions.length ? (
          <div className="tr-empty-state">
            <Database size={30} />
            <h3>还没有任何场景的训练记录</h3>
            <p>无需开启「脱稿自测」开关：在顶栏任选「演讲 / 答辩 / 背诵」，点击「开始」练习并点「结束」（或切换场景自动收尾），记录就会自动出现在这里。</p>
            <p>注意：若后端服务尚未重启加载最新代码，请先重启后端再开始练习。你也可以点右上角「演示样例（仿真）」预览完整界面。</p>
          </div>
        ) : (
          <div className="tr-review-body">
            {summary ? (
              <div className="tr-kpi-grid">
                <div className="tr-kpi">
                  <span>训练场次</span>
                  <b>{summary.count}</b>
                  <small>{sceneTab === 'all' ? summary.sceneBreakdown : `${SCENE_NAMES[sceneTab]}场景累计场次`}</small>
                </div>
                <div className="tr-kpi">
                  <span>{summary.scoreTitle}</span>
                  <b>{summary.avgScore}</b>
                  <small>{summary.scoredCount ? `最高 ${summary.bestScore}（${summary.scoredCount} 场计分）` : '暂无计分场次'}</small>
                </div>
                <div className="tr-kpi">
                  <span>平均内容覆盖率</span>
                  <b>{summary.hasProcessData ? `${summary.cov}%` : '—'}</b>
                  <small>{summary.hasProcessData ? '讲到稿本进度 / 论点槽位覆盖' : '整场纪要记录不含提词过程数据'}</small>
                </div>
                <div className="tr-kpi">
                  <span>耳语提示总次数</span>
                  <b>{summary.hasProcessData ? summary.whisperSum : '—'}</b>
                  <small>{summary.hasProcessData ? `场均 ${summary.avgWhisper} 次提示` : '开启提词练习后自动统计'}</small>
                </div>
                <div className="tr-kpi">
                  <span>提示后接回占比</span>
                  <b>{summary.hasProcessData ? `${summary.resumeRate}%` : '—'}</b>
                  <small>{summary.hasProcessData ? `累计接回 ${filteredSessions.reduce((a, s) => a + Number(s.hint_resumed || 0), 0)} 次` : '开启提词练习后自动统计'}</small>
                </div>
                <div className="tr-kpi">
                  <span>自主恢复次数</span>
                  <b>{summary.hasProcessData ? summary.selfRec : '—'}</b>
                  <small>没靠耳语自己想起来的次数</small>
                </div>
              </div>
            ) : null}

            <section className="tr-card">
              <div className="tr-card-title">
                <TrendingUp size={16} />
                <b>{sceneTab === 'all' ? '全部场景 · 纵向进步趋势' : `${SCENE_NAMES[sceneTab]}场景 · 纵向进步趋势`}</b>
                <span>按场次时间正序排列</span>
              </div>
              <TrendChart sessions={filteredSessions} sceneTab={sceneTab} />
            </section>

            <div className="tr-two-col">
              <section className="tr-card">
                <div className="tr-card-title"><Layers size={16} /> <b>薄弱句与论点短板 Top</b><span>按掌握度从低到高排序，下轮优先攻克</span></div>
                {(view.weakest_cues || []).length ? (
                  <div className="tr-weak-list">
                    {view.weakest_cues.map((w, i) => {
                      const sc = Math.max(0, Math.min(100, Number(w.mastery_score || 0)))
                      return (
                        <div key={`${w.cue_index}-${i}`} className="tr-weak-row">
                          <div className="tr-weak-head">
                            <span>第 {Number(w.cue_index || 0) + 1} 句 · 掌握度 {sc.toFixed(0)}</span>
                            <small>卡壳 {w.stalls || 0} 次 / 提示 {w.hints || 0} 次</small>
                          </div>
                          <div className="tr-bar"><i style={{ width: `${sc}%` }} /></div>
                          <p>{w.text_preview || `（第 ${Number(w.cue_index || 0) + 1} 句）`}</p>
                        </div>
                      )
                    })}
                  </div>
                ) : <div className="tr-empty-line">暂无薄弱句统计</div>}
              </section>

              <section className="tr-card">
                <div className="tr-card-title"><BrainCircuit size={16} /> <b>提示策略自学习效果</b><span>ε-greedy 根据接回成功率动态选策略</span></div>
                {policyEntries.length ? (
                  <table className="tr-table">
                    <thead><tr><th>策略</th><th>累计使用</th><th>接回成功</th><th>近期趋势</th></tr></thead>
                    <tbody>
                      {policyEntries.map(([k, v]) => (
                        <tr key={k}>
                          <td>{STRATEGY_LABELS[k] || k}</td>
                          <td>{v.trials || 0}</td>
                          <td>{v.successes || 0}（{v.trials ? Math.round((Number(v.successes || 0) / v.trials) * 100) : 0}%）</td>
                          <td>{Array.isArray(v.recent) ? v.recent.map((x) => (Number(x) ? '●' : '○')).join(' ') : '—'}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                ) : <div className="tr-empty-line">开启自测自学习并产生接回后自动生成统计</div>}

                <div className="tr-card-title" style={{ marginTop: 14 }}><Sparkles size={16} /> <b>人工术语纠错反哺</b><span>实时生效</span></div>
                <form className="tr-term-form" onSubmit={submitTerm}>
                  <input placeholder="听错的词（如：阿皮接口）" value={wrong} onChange={(e) => setWrong(e.target.value)} />
                  <span>→</span>
                  <input placeholder="正确写法（如：API接口）" value={right} onChange={(e) => setRight(e.target.value)} />
                  <button type="submit" className="btn btn-sm btn-primary" disabled={termBusy || !wrong.trim() || !right.trim()}>
                    {termBusy ? '保存中' : '反哺热词与纠错'}
                  </button>
                </form>
              </section>
            </div>

            <section className="tr-card">
              <div className="tr-card-title">
                <BarChart3 size={16} />
                <b>近期训练场次明细</b>
                <span>{sceneTab === 'all' ? '全部场景混合（倒序，最新在前）' : `已筛选：${SCENE_NAMES[sceneTab]}场景`} · 共 {filteredSessions.length} 条</span>
              </div>
              {filteredSessions.length ? (
                <div className="tr-table-scroll">
                  <table className="tr-table">
                    <thead>
                      <tr>
                        <th>结束时间</th><th>场景</th><th>稿本</th><th>类型 / 来源</th><th>时长</th><th>得分</th><th>覆盖率</th><th>卡壳 / 耳语</th><th>接回 / 自救</th>
                      </tr>
                    </thead>
                    <tbody>
                      {[...filteredSessions].reverse().map((s) => {
                        const sc = sceneOf(s)
                        const isDefRec = s.summary?.source === 'defense_record'
                        const offTxt = isDefRec ? offlineStatusText(s.summary?.offline_status) : ''
                        const ratio = Number(s.progress_ratio || 0)
                        const covText = isDefRec
                          ? '—'
                          : `${Math.round(ratio * 100)}%${s.slot_total ? ` (${s.slot_hit || 0}/${s.slot_total})` : ''}`
                        return (
                          <tr key={s.id}>
                            <td style={{ whiteSpace: 'nowrap' }}>{fmtTime(s.ended_at || s.started_at)}</td>
                            <td><span className={`tr-scene-badge is-${sc}`}>{SCENE_NAMES[sc]}</span></td>
                            <td className="tr-title-cell" title={s.script_title || ''}>{s.script_title || '—'}</td>
                            <td>
                              {sourceLabel(s)}
                              {offTxt ? <div className="tr-cell-sub">{offTxt}</div> : null}
                            </td>
                            <td style={{ whiteSpace: 'nowrap' }}>{fmtDur(s.duration_s)}</td>
                            <td>
                              {hasSessionScore(s) ? (
                                <>
                                  <b>{Number(s.score || 0).toFixed(1)}</b>
                                  <div className="tr-cell-sub">
                                    {scoreKindLabel(s)}{s.summary?.recite_grade ? ` · ${s.summary.recite_grade}` : ''}
                                  </div>
                                </>
                              ) : '—'}
                            </td>
                            <td>{covText}</td>
                            <td>{isDefRec ? '—' : `${s.stall_count || 0} / ${s.whisper_count || 0}`}</td>
                            <td>{isDefRec ? '—' : `${s.hint_resumed || 0} / ${s.self_recoveries || 0}`}</td>
                          </tr>
                        )
                      })}
                    </tbody>
                  </table>
                </div>
              ) : (
                <div className="tr-empty-line">
                  还没有「{SCENE_NAMES[sceneTab]}」场景的训练记录。去顶栏切换到「{SCENE_NAMES[sceneTab]}」场景，点「开始」练一段后结束，这里会自动生成该场景的得分与曲线。
                </div>
              )}
            </section>

            <div className="tr-two-col">
              <section className="tr-card">
                <div className="tr-card-title"><MessageSquareText size={16} /> <b>问答资产库</b><span>非讲者提问自动闭耳语记录</span></div>
                {(view.qa_items || []).length ? (
                  <div className="tr-qa-list">
                    {view.qa_items.map((q, i) => (
                      <div key={q.id || i} className="tr-qa-row">
                        <p><CheckCircle2 size={13} /> {q.question_text}</p>
                        <small>
                          {fmtTime(q.created_at)} · 关联词：{safeParseJson(q.linked_keywords, []).join(' / ') || '（未提取到匹配词）'}
                        </small>
                      </div>
                    ))}
                  </div>
                ) : <div className="tr-empty-line">暂未记录到场外提问</div>}
              </section>

              <section className="tr-card">
                <div className="tr-card-title"><FlaskConical size={16} /> <b>Benchmark 评测记录</b><span>严格区分仿真与实测口径</span></div>
                {(view.benchmarks || []).length ? (
                  <div className="tr-bench-list">
                    {view.benchmarks.map((b, i) => (
                      <div key={b.id || i} className="tr-bench-row">
                        <div>
                          <b>{b.benchmark}</b>
                          <span className={`tr-kind-badge ${b.kind === 'audio_replay' ? 'is-audio' : 'is-sim'}`}>
                            {b.kind === 'audio_replay' ? '音频回放实测' : '虚拟时钟仿真（非实测）'}
                          </span>
                        </div>
                        <code>{JSON.stringify(b.metrics || {})}</code>
                        {b.notes ? <small>{b.notes}</small> : null}
                      </div>
                    ))}
                  </div>
                ) : <div className="tr-empty-line">运行 tools/evaluation/self_test_benchmark.py 后自动写入评测记录</div>}
              </section>
            </div>
          </div>
        )}
      </div>
    </div>
  )
}
