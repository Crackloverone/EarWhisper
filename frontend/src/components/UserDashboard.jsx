import React, { useCallback, useEffect, useMemo, useState } from 'react'
import {
  AlertTriangle, ArrowRight, Award, BarChart3, CheckCircle2, ChevronDown, Clock, Flame, Image, Loader2,
  LogIn, RefreshCw, Sparkles, TrendingUp, UserCheck,
} from 'lucide-react'
import { api } from '../lib/api'
import { useAuth } from '../lib/auth'
import GrowthPosterModal from './coach/GrowthPosterModal'
import { HintBenchmarkPanel, MemoryDebtPanel, QaBookPanel } from './dashboard/TrainingAssetsPanels'

const KIND_COLORS = {
  speech: '#3d6f8e', self_test: '#d2542b', recite: '#2f7d54', defense: '#b0781a',
  interview: '#7b5ea7', defense_sim: '#c24d35', clinic: '#c2841a', challenge: '#3c8c88',
}

function fmtTime(sec) {
  const n = Number(sec) || 0
  if (n <= 0) return ''
  const d = new Date(n * 1000)
  const pad = (x) => String(x).padStart(2, '0')
  return `${pad(d.getMonth() + 1)}-${pad(d.getDate())} ${pad(d.getHours())}:${pad(d.getMinutes())}`
}

const STRATEGY_LABELS = {
  ladder_keywords: '关键词阶梯',
  ladder_bridge: '短桥接提示',
  brain: '提词大脑搭档',
  condensed: '精炼关键词',
  script_direct: '原稿提示',
  script: '原稿提示',
}

const REASON_LABELS = {
  silence: '静默停顿',
  filler: '口头禅犹豫',
  repetition: '重复卡顿',
  manual: '手动求助',
}

function fmtDur(s) {
  const n = Math.max(0, Math.round(Number(s) || 0))
  if (n < 60) return `${n}秒`
  return `${Math.floor(n / 60)}分${n % 60 ? `${n % 60}秒` : ''}`
}

function ScoreTrendChart({ trend }) {
  if (!trend || trend.length < 2) {
    return (
      <div className="dash-empty-mini">
        完成 2 次以上带分数的练习（模拟、自测、急救或挑战）后，这里会画出你的纵向进步曲线。
      </div>
    )
  }
  const W = 640
  const H = 210
  const padL = 36
  const padR = 18
  const padT = 20
  const padB = 34
  const iw = W - padL - padR
  const ih = H - padT - padB
  const xAt = (i) => padL + (trend.length === 1 ? iw / 2 : (i / (trend.length - 1)) * iw)
  const yAt = (v) => padT + (1 - Math.max(0, Math.min(100, v)) / 100) * ih
  const pts = trend.map((p, i) => `${xAt(i).toFixed(1)},${yAt(p.score).toFixed(1)}`).join(' ')
  return (
    <div className="dash-trend-wrap">
      <svg viewBox={`0 0 ${W} ${H}`} className="dash-trend-svg" role="img" aria-label="成绩趋势折线图">
        {[0, 25, 50, 75, 100].map((g) => (
          <g key={g}>
            <line x1={padL} x2={W - padR} y1={yAt(g)} y2={yAt(g)} stroke="#ede5d8" strokeDasharray={g === 0 ? '' : '4 4'} />
            <text x={padL - 8} y={yAt(g) + 4} textAnchor="end" fontSize="11" fill="#8a7f70">{g}</text>
          </g>
        ))}
        <polyline points={pts} fill="none" stroke="#d2542b" strokeWidth="2.8" strokeLinecap="round" strokeLinejoin="round" />
        {trend.map((p, i) => (
          <g key={p.id}>
            <circle cx={xAt(i)} cy={yAt(p.score)} r="4.6" fill={KIND_COLORS[p.kind] || '#d2542b'} stroke="#fff" strokeWidth="1.8">
              <title>{`${p.kind_label}｜${p.title}\n分数：${p.score}｜${fmtTime(p.created_at)}`}</title>
            </circle>
            {(i === 0 || i === trend.length - 1 || i % Math.ceil(trend.length / 6) === 0) && (
              <text x={xAt(i)} y={H - 10} textAnchor="middle" fontSize="10.5" fill="#8a7f70">{fmtTime(p.created_at).slice(0, 5)}</text>
            )}
          </g>
        ))}
      </svg>
      <div className="dash-chart-note">最近 {trend.length} 次得分记录（鼠标悬停圆点查看场次详情；颜色代表练习类型）</div>
    </div>
  )
}

function TrainingRecordDetail({ rec }) {
  const sid = rec?.detail?.session_id || String(rec?.id || '').replace(/^t_/, '')
  const [detail, setDetail] = useState(null)
  const [err, setErr] = useState('')

  useEffect(() => {
    let cancelled = false
    if (!sid) return undefined
    setErr('')
    api.trainingSessionDetail(sid)
      .then((data) => { if (!cancelled) setDetail(data) })
      .catch((e) => { if (!cancelled) setErr(e.message || '加载失败') })
    return () => { cancelled = true }
  }, [sid])

  const s = detail?.session || {}
  const stalls = Array.isArray(detail?.stalls) ? detail.stalls : []
  const qas = Array.isArray(detail?.qa_items) ? detail.qa_items : []
  const sum = s.summary || {}
  const resumedCount = stalls.filter((x) => x.resumed).length
  const selfRecoveredCount = stalls.filter((x) => x.self_recovered).length
  const bargeCount = stalls.filter((x) => x.barged_in).length

  return (
    <div className="dash-training-detail">
      <div className="dash-detail-metrics">
        <span>讲读时长：<b>{fmtDur(rec.duration_s || s.duration_s)}</b></span>
        <span>完成进度：<b>{Math.round(Number(s.progress_ratio ?? sum.progress_ratio ?? rec.detail?.progress_ratio ?? 0) * 100)}%</b></span>
        <span>卡壳：<b>{s.stall_count ?? stalls.length}</b> 次</span>
        <span>耳语提示：<b>{s.whisper_count ?? stalls.length}</b> 次</span>
        {stalls.length ? <span>提示后接回：<b>{resumedCount}</b> 次</span> : null}
        {selfRecoveredCount ? <span>自行接回：<b>{selfRecoveredCount}</b> 次</span> : null}
        {bargeCount ? <span>打断播报：<b>{bargeCount}</b> 次</span> : null}
        {rec.detail?.self_test ? <span>模式：脱稿自测</span> : null}
      </div>
      {err ? <p className="dash-detail-err">详细复盘加载失败：{err}（{fmtDur(rec.duration_s)} · 卡壳 {rec.detail?.stall_count ?? 0} 次）</p> : null}
      {!detail && !err ? (
        <div className="dash-detail-loading"><Loader2 size={13} className="spin" /> 正在加载本场卡壳与提示明细…</div>
      ) : null}
      {stalls.length ? (
        <div className="dash-stall-table-wrap">
          <div className="dash-stall-title">卡壳与耳语提示明细（共 {stalls.length} 条，提示策略与恢复结果）</div>
          <table className="dash-stall-table">
            <thead>
              <tr><th>时刻</th><th>句序</th><th>触发原因</th><th>耳语提示内容</th><th>策略</th><th>结果</th></tr>
            </thead>
            <tbody>
              {stalls.slice(0, 30).map((st) => {
                const t = Math.max(0, Math.round(Number(st.started_offset_s) || Number(st.no_progress_s) || 0))
                const m = Math.floor(t / 60)
                const sec = String(t % 60).padStart(2, '0')
                const outcome = st.barged_in ? '本人开口打断' : st.resumed ? (st.resumed_after_ms ? `${(Number(st.resumed_after_ms) / 1000).toFixed(1)}s 后接回` : '已接回') : st.self_recovered ? '自我恢复' : '未接回/结束'
                return (
                  <tr key={st.id}>
                    <td>{m}:{sec}</td>
                    <td>第 {(Number(st.cue_index) || 0) + 1} 句</td>
                    <td>{REASON_LABELS[st.trigger_reason] || st.trigger_reason || '停顿'}</td>
                    <td className="dash-stall-hint">{st.hint_text || (st.hint_sent ? '已播报提示' : '仅记录卡壳未播报')}</td>
                    <td>{STRATEGY_LABELS[st.hint_strategy] || st.hint_strategy || '—'}</td>
                    <td><span className={`dash-stall-tag ${st.resumed || st.self_recovered ? 'is-ok' : ''}`}>{outcome}</span></td>
                  </tr>
                )
              })}
            </tbody>
          </table>
          {stalls.length > 30 ? <p className="dash-detail-note">仅展示前 30 条明细，其余已计入上方汇总指标。</p> : null}
        </div>
      ) : null}
      {qas.length ? (
        <div className="dash-qa-list">
          <div className="dash-stall-title">关联问答记录（{qas.length}）</div>
          {qas.map((q) => (
            <p key={q.id}><CheckCircle2 size={12} /> {q.question_text || q.text || JSON.stringify(q).slice(0, 120)}</p>
          ))}
        </div>
      ) : null}
    </div>
  )
}

function RecordDetail({ rec }) {
  const d = rec.detail || {}
  if (rec.kind === 'interview' || rec.kind === 'defense_sim') {
    const dq = Array.isArray(d.dangerous_questions) ? d.dangerous_questions : []
    return (
      <div className="dash-rec-detail">
        <div className="dash-kv-line"><b>考官 / 评委人设：</b>{d.persona_label || '—'} · 综合 {rec.score} 分（{rec.grade} 级）</div>
        {Array.isArray(d.strengths) && d.strengths.length > 0 && (
          <p><b>亮点：</b>{d.strengths.slice(0, 4).join('；')}</p>
        )}
        {Array.isArray(d.risks) && d.risks.length > 0 && (
          <p><b>风险：</b>{d.risks.slice(0, 4).join('；')}</p>
        )}
        {dq.length > 0 && (
          <div className="dash-dq-mini">
            <b>最危险的 {Math.min(3, dq.length)} 道题与参考答法：</b>
            {dq.slice(0, 3).map((q, i) => (
              <div key={i} className="dash-dq-row">
                <span>Q{i + 1} · {q.score} 分</span>
                <p>{q.question}</p>
                <small>参考：{q.reference_answer}</small>
              </div>
            ))}
          </div>
        )}
      </div>
    )
  }
  if (rec.kind === 'clinic') {
    const fillers = d.fillers || {}
    const items = Array.isArray(fillers.items) ? fillers.items.slice(0, 5) : []
    return (
      <div className="dash-rec-detail">
        <p><b>目标时长：</b>{d.target_label || '—'} · <b>实测：</b>{d.duration_label || fmtDur(d.duration_s || rec.duration_s)} · <b>急救分：</b>{d.score ?? rec.score}</p>
        {items.length > 0 && <p><b>口水词排行：</b>{items.map((it) => `${it.word}×${it.count}`).join('、')}</p>}
        {Array.isArray(d.tips) && d.tips.length > 0 && <p><b>改进建议：</b>{d.tips[0]}</p>}
      </div>
    )
  }
  if (rec.kind === 'challenge') {
    const adviceText = Array.isArray(d.advice) ? d.advice.join('；') : (d.advice || '')
    return (
      <div className="dash-rec-detail">
        <p><b>语速：</b>{d.cpm || 0} 字/分 · <b>最长卡壳：</b>{Number(d.max_pause_s || 0).toFixed(1)}s · <b>口头禅：</b>{d.filler_count || 0} 次</p>
        {(d.tag || d.roast) ? <p><b>锐评标签：</b>{d.tag || ''} {d.roast || ''}</p> : null}
        {adviceText ? <p><b>提升建议：</b>{adviceText}</p> : null}
      </div>
    )
  }
  return (
    <div className="dash-rec-detail">
      <TrainingRecordDetail rec={rec} />
    </div>
  )
}

export default function UserDashboard({ onGoLibrary, onGoStudio, onStartRetry, onStartFocus }) {
  const { user, openAuth } = useAuth()
  const [data, setData] = useState(null)
  const [loading, setLoading] = useState(false)
  const [err, setErr] = useState('')
  const [filterKind, setFilterKind] = useState('all')
  const [openId, setOpenId] = useState('')
  const [posterOpen, setPosterOpen] = useState(false)

  const load = useCallback(async () => {
    if (!user) { setData(null); return }
    setLoading(true)
    setErr('')
    try {
      const res = await api.myDashboard()
      setData(res)
    } catch (e) {
      setErr(e.message || '看板数据读取失败')
    } finally {
      setLoading(false)
    }
  }, [user])

  useEffect(() => { setFilterKind('all'); load() }, [load])

  const records = useMemo(() => {
    const all = (data && data.records) || []
    return filterKind === 'all' ? all : all.filter((r) => r.kind === filterKind)
  }, [data, filterKind])

  if (!user) {
    return (
      <div className="user-gate-card dash-gate">
        <span className="user-gate-icon"><BarChart3 size={30} /></span>
        <h3>登录后，这里就是你的专属成长数据看板</h3>
        <p>演讲、脱稿自测、背诵、模拟面试、模拟答辩、汇报急救和 60 秒挑战的记录，都会按账号自动归档。不同用户之间的记录完全隔离，谁也看不到别人的练习数据。</p>
        <ul className="user-gate-points">
          <li><TrendingUp size={16} /> 成绩趋势折线与各场景练习分布</li>
          <li><Flame size={16} /> 连续练习天数（Streak）与累计训练时长</li>
          <li><Award size={16} /> 每场模拟危险题回顾与参考答法随时翻查</li>
        </ul>
        <div className="user-gate-actions">
          <button type="button" className="v2-btn v2-btn-primary" onClick={() => openAuth('login')}><LogIn size={17} /> 登录 / 注册账号</button>
          {onGoStudio && <button type="button" className="v2-btn v2-btn-ghost" onClick={onGoStudio}>先不登录，回演讲台 <ArrowRight size={16} /></button>}
        </div>
      </div>
    )
  }

  const stats = (data && data.stats) || { total_sessions: 0, total_duration_s: 0, avg_score: null, streak_days: 0 }
  const kindCounts = (data && data.kind_counts) || []
  const maxKindCount = Math.max(1, ...kindCounts.map((k) => k.count))

  return (
    <div className="dash-page">
      <div className="dash-head">
        <div>
          <span className="v2-kicker">个人中心 · 历史数据看板（按账号隔离）</span>
          <h2><UserCheck size={22} /> {user.username} 的练习档案</h2>
          <p>你的提词自测、模拟面试与模拟答辩、汇报急救记录都实时汇总在这里。</p>
        </div>
        <div className="dash-head-actions">
          <button
            type="button" className="v2-btn v2-btn-primary v2-btn-sm"
            onClick={() => {
              const g = data?.growth
              if (!g || g.count < 1) {
                setErr('先去演讲台完整开讲至少 1 场，再来生成你的专属脱稿蜕变报告海报吧！')
                return
              }
              setPosterOpen(true)
            }}
          >
            <Image size={15} /> 生成脱稿蜕变报告
          </button>
          <button type="button" className="v2-btn v2-btn-outline v2-btn-sm" disabled={loading} onClick={load}>
            <RefreshCw size={15} className={loading ? 'spin' : ''} /> 刷新数据
          </button>
          {onGoLibrary && <button type="button" className="v2-btn v2-btn-ghost v2-btn-sm" onClick={onGoLibrary}>去我的稿本库</button>}
        </div>
      </div>

      {err && <div className="v2-error-bar"><AlertTriangle size={16} /> {err}</div>}

      <div className="dash-kpi-grid">
        <div className="dash-kpi-card">
          <span><BarChart3 size={16} /> 累计练习场次</span>
          <strong>{stats.total_sessions}<small> 场</small></strong>
          <em>仅统计你账号名下的记录</em>
        </div>
        <div className="dash-kpi-card">
          <span><Clock size={16} /> 累计练习时长</span>
          <strong>{(stats.total_duration_s / 60).toFixed(1)}<small> 分钟</small></strong>
          <em>约 {fmtDur(stats.total_duration_s)}</em>
        </div>
        <div className="dash-kpi-card">
          <span><Sparkles size={16} /> 平均得分</span>
          <strong>{stats.avg_score != null ? stats.avg_score : '—'}<small>{stats.avg_score != null ? ' 分' : ''}</small></strong>
          <em>{stats.scored_count > 0 ? `共 ${stats.scored_count} 场计分场次` : '完成计分练习后生成'}</em>
        </div>
        <div className="dash-kpi-card">
          <span><Flame size={16} /> 连续练习天数</span>
          <strong>{stats.streak_days}<small> 天</small></strong>
          <em>{stats.streak_days > 0 ? '保持节奏，别断档！' : '今天练一场就能点亮 Streak'}</em>
        </div>
      </div>

      <div className="dash-charts-grid">
        <div className="dash-panel">
          <h3><TrendingUp size={17} /> 成绩趋势</h3>
          <ScoreTrendChart trend={data ? data.trend : []} />
        </div>
        <div className="dash-panel">
          <h3><BarChart3 size={17} /> 练习场景分布</h3>
          {kindCounts.length > 0 ? (
            <div className="dash-kind-bars">
              {kindCounts.map((k) => (
                <button key={k.kind} type="button" className="dash-kind-bar-row" onClick={() => setFilterKind(filterKind === k.kind ? 'all' : k.kind)} title="点击筛选此类记录">
                  <span className="dkb-label"><i style={{ background: KIND_COLORS[k.kind] || '#888' }} />{k.label}</span>
                  <span className="dkb-track"><i style={{ width: `${(k.count / maxKindCount) * 100}%`, background: KIND_COLORS[k.kind] || '#888' }} /></span>
                  <b>{k.count}</b>
                </button>
              ))}
            </div>
          ) : (
            <div className="dash-empty-mini">还没有练习记录。点「模拟」标签完成一轮面试或答辩，或者去演讲台开讲一场，数据就会自动出现在这里。</div>
          )}
        </div>
      </div>

      <MemoryDebtPanel onStartFocus={onStartFocus} />

      <QaBookPanel onStartRetry={onStartRetry} />

      <div className="dash-panel">
        <div className="dash-rec-head">
          <h3>历史记录明细</h3>
          <div className="dash-filter-pills">
            <button type="button" className={filterKind === 'all' ? 'is-on' : ''} onClick={() => setFilterKind('all')}>全部</button>
            {kindCounts.map((k) => (
              <button key={k.kind} type="button" className={filterKind === k.kind ? 'is-on' : ''} onClick={() => setFilterKind(k.kind)}>
                {k.label} {k.count}
              </button>
            ))}
          </div>
        </div>

        {records.length === 0 ? (
          <div className="dash-empty-mini">
            {stats.total_sessions === 0
              ? '你的个人历史还是空白。去演讲台讲一篇稿，或点顶部「模拟」「急救」完成一次练习，系统会自动写入你的账号看板。'
              : '该筛选条件下暂无记录。'}
          </div>
        ) : (
          <div className="dash-rec-list">
            {records.map((r) => {
              const expanded = openId === r.id
              return (
                <div key={r.id} className={`dash-rec-item ${expanded ? 'is-open' : ''}`}>
                  <button type="button" className="dash-rec-main" onClick={() => setOpenId(expanded ? '' : r.id)}>
                    <span className="dash-rec-kind" style={{ background: `${KIND_COLORS[r.kind] || '#666'}18`, color: KIND_COLORS[r.kind] || '#666' }}>{r.kind_label}</span>
                    <div className="dash-rec-title">
                      <b>{r.title}</b>
                      <small>{fmtTime(r.created_at)} · {r.summary}</small>
                    </div>
                    <div className="dash-rec-score">
                      {r.score != null ? <><strong>{Math.round(r.score)}</strong><small>{r.grade ? `${r.grade} 级` : '分'}</small></> : <small>记录</small>}
                      <ChevronDown size={15} className={expanded ? 'rot' : ''} />
                    </div>
                  </button>
                  {expanded && <RecordDetail rec={r} />}
                </div>
              )
            })}
          </div>
        )}
      </div>

      <HintBenchmarkPanel />

      <GrowthPosterModal
        open={posterOpen}
        growth={data?.growth || {}}
        qaSummary={data?.qa_summary || {}}
        username={user?.username || ''}
        onClose={() => setPosterOpen(false)}
      />
    </div>
  )
}
