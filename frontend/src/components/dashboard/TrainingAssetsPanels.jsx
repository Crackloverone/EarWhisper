import React, { useCallback, useEffect, useMemo, useState } from 'react'
import {
  AlertTriangle, ArrowRight, Check, CheckCircle2, ChevronDown, Flame, Loader2,
  RefreshCw, RotateCcw, Sparkles, TrendingUp,
} from 'lucide-react'
import { api } from '../../lib/api'

function toStrList(v) {
  if (Array.isArray(v)) return v.map((x) => String(x)).filter(Boolean)
  if (typeof v === 'string' && v.trim()) {
    try {
      const arr = JSON.parse(v)
      if (Array.isArray(arr)) return arr.map((x) => String(x)).filter(Boolean)
    } catch (e) { /* ignore */ }
  }
  return []
}

// ---------------------------------------------------------------- 错题补考本（P0-2）
export function QaBookPanel({ onStartRetry }) {
  const [items, setItems] = useState([])
  const [counts, setCounts] = useState({ pending: 0, passed: 0, total: 0 })
  const [loading, setLoading] = useState(false)
  const [err, setErr] = useState('')
  const [tab, setTab] = useState('pending') // pending | passed | all
  const [selected, setSelected] = useState([])
  const [openRefs, setOpenRefs] = useState({})
  const [busyId, setBusyId] = useState(null)

  const load = useCallback(async () => {
    setLoading(true)
    setErr('')
    try {
      const res = await api.trainingQa({ limit: 200 })
      setItems(res.items || [])
      if (res.counts) setCounts(res.counts)
    } catch (e) {
      setErr(e.message || '错题本读取失败')
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => { load() }, [load])

  const filtered = useMemo(() => {
    if (tab === 'all') return items
    return items.filter((it) => (it.status || 'pending') === tab)
  }, [items, tab])

  const pendingItems = useMemo(() => items.filter((it) => (it.status || 'pending') === 'pending'), [items])

  const toggleSelect = (id) => {
    setSelected((prev) => (prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id]))
  }

  const selectAllPending = () => {
    setSelected(pendingItems.slice(0, 10).map((it) => it.id))
  }

  const handleManualStatus = async (item, passed) => {
    setBusyId(item.id)
    try {
      const res = await api.trainingSetQaStatus(item.id, passed)
      if (res.item) {
        setItems((prev) => prev.map((it) => (it.id === item.id ? { ...it, ...res.item } : it)))
      }
      if (res.counts) setCounts(res.counts)
    } catch (e) {
      setErr(e.message || '状态更新失败')
    } finally {
      setBusyId(null)
    }
  }

  const startRetry = (ids) => {
    if (!ids || !ids.length) return
    if (onStartRetry) onStartRetry(ids)
  }

  return (
    <div className="dash-panel v210-panel" id="dash-qa-book">
      <div className="v210-panel-head">
        <div>
          <h3><RotateCcw size={18} /> 跨场次错题补考本</h3>
          <p className="v210-sub">模拟面试/答辩中答崩的题自动入库并附完整参考答法；补考答对自动销号，再答崩自动保留并累加复习次数。</p>
        </div>
        <button type="button" className="v2-btn v2-btn-ghost v2-btn-sm" onClick={load} disabled={loading}>
          <RefreshCw size={14} className={loading ? 'spin' : ''} /> 刷新
        </button>
      </div>

      <div className="v210-summary-chips">
        <span className="is-amber">待补考 <b>{counts.pending || 0}</b> 题</span>
        <span className="is-green">已稳过 <b>{counts.passed || 0}</b> 题</span>
        <span>累计入库 <b>{counts.total || items.length}</b> 题</span>
      </div>

      {err && <div className="v2-error-bar"><AlertTriangle size={15} /> {err}</div>}

      <div className="v210-toolbar">
        <div className="dash-filter-pills">
          <button type="button" className={tab === 'pending' ? 'is-on' : ''} onClick={() => setTab('pending')}>待补考 ({counts.pending || 0})</button>
          <button type="button" className={tab === 'passed' ? 'is-on' : ''} onClick={() => setTab('passed')}>已稳过 ({counts.passed || 0})</button>
          <button type="button" className={tab === 'all' ? 'is-on' : ''} onClick={() => setTab('all')}>全部</button>
        </div>
        <div className="v210-toolbar-actions">
          <button type="button" className="v2-btn v2-btn-outline v2-btn-sm" disabled={!pendingItems.length} onClick={selectAllPending}>全选未稳过</button>
          <button type="button" className="v2-btn v2-btn-ghost v2-btn-sm" disabled={!selected.length} onClick={() => setSelected([])}>清空</button>
          <button
            type="button" className="v2-btn v2-btn-primary v2-btn-sm" disabled={!selected.length}
            onClick={() => startRetry(selected)}
          >
            组卷补考（{selected.length} 题） <ArrowRight size={14} />
          </button>
        </div>
      </div>

      {!items.length && !loading ? (
        <div className="dash-empty-mini">
          错题本还是空的。去「模拟」完成一轮面试或答辩，表现不稳（低于 58 分）的题会自动沉淀到这里，攒下属于你自己的错题资产。
        </div>
      ) : !filtered.length ? (
        <div className="dash-empty-mini">
          {tab === 'pending' ? '太棒了，当前没有待补考的错题！新模拟答崩的题目会自动回到这里。' : '暂无该类错题。'}
        </div>
      ) : (
        <div className="v210-qa-list">
          {filtered.slice(0, 40).map((it) => {
            const isPassed = it.status === 'passed'
            const refOpen = !!openRefs[it.id]
            return (
              <div key={it.id} className={`v210-qa-item ${isPassed ? 'is-passed' : ''}`}>
                <div className="v210-qa-main">
                  <input
                    type="checkbox" checked={selected.includes(it.id)}
                    onChange={() => toggleSelect(it.id)} aria-label="选择错题"
                  />
                  <div className="v210-qa-body">
                    <div className="v210-qa-tags">
                      <em className={isPassed ? 'tag-ok' : 'tag-warn'}>{isPassed ? '已稳过' : '待补考'}</em>
                      {Number(it.review_count || 0) > 0 && <span>已补考 {it.review_count} 次</span>}
                      {toStrList(it.linked_keywords).length > 0 && <span>风险点：{toStrList(it.linked_keywords).slice(0, 3).join(' / ')}</span>}
                    </div>
                    <p className="v210-qa-q">{it.question_text}</p>
                    {it.risk_reason ? <small className="v210-qa-reason">上次扣分原因：{it.risk_reason}</small> : null}
                    {refOpen && (
                      <div className="v210-qa-ref">
                        <b>完整参考答法骨架：</b>
                        <p>{it.reference_answer || '本题原报告未留存参考答法；下次作答后系统会自动把最新参考骨架补写到这里。'}</p>
                      </div>
                    )}
                  </div>
                  <div className="v210-qa-side">
                    <button type="button" className="v2-btn v2-btn-ghost v2-btn-sm" onClick={() => setOpenRefs((o) => ({ ...o, [it.id]: !o[it.id] }))}>
                      {refOpen ? '收起答法' : '参考答法'} <ChevronDown size={13} className={refOpen ? 'rot' : ''} />
                    </button>
                    <button
                      type="button" className={`v2-btn v2-btn-sm ${isPassed ? 'v2-btn-ghost' : 'v2-btn-outline'}`}
                      disabled={busyId === it.id}
                      onClick={() => handleManualStatus(it, !isPassed)}
                    >
                      {isPassed ? '移回待考' : '手动标稳过'}
                    </button>
                  </div>
                </div>
              </div>
            )
          })}
        </div>
      )}
    </div>
  )
}

// ---------------------------------------------------------------- 今日记忆债与薄弱句专练（P0-3）
export function MemoryDebtPanel({ onStartFocus }) {
  const [debt, setDebt] = useState(null)
  const [loading, setLoading] = useState(false)
  const [busySid, setBusySid] = useState('')
  const [msg, setMsg] = useState('')

  const load = useCallback(async () => {
    setLoading(true)
    try {
      const res = await api.trainingMasteryDebt()
      setDebt(res)
    } catch (e) {
      setMsg(e.message || '记忆债读取失败')
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => { load() }, [load])

  const handlePractice = async (g) => {
    setBusySid(g.script_id)
    setMsg('')
    try {
      if (onStartFocus) await onStartFocus(g.script_id, g.item_keys || [])
    } catch (e) {
      setMsg(e.message || '生成薄弱句专练失败')
    } finally {
      setBusySid('')
    }
  }

  const groups = debt?.scripts || []

  return (
    <div className="dash-panel v210-panel" id="dash-memory-debt">
      <div className="v210-panel-head">
        <div>
          <h3><Flame size={18} /> 今日记忆债 · 只练薄弱句</h3>
          <p className="v210-sub">演讲、自测、背诵、答辩练习都会更新句级掌握度。无提示流畅讲顺的句子按 1→3→7→14 天拉长复习间隔；卡壳依赖耳语的句子立刻进入记忆债。</p>
        </div>
        <button type="button" className="v2-btn v2-btn-ghost v2-btn-sm" onClick={load} disabled={loading}>
          <RefreshCw size={14} className={loading ? 'spin' : ''} /> 刷新
        </button>
      </div>

      {msg && <div className="v210-info-bar">{msg}</div>}

      {!debt || debt.total_practiced_cues === 0 ? (
        <div className="dash-empty-mini">
          还没有句级掌握度数据。去演讲台完整讲一篇稿子（有效时长 5 秒以上），系统会逐句记录哪里卡壳、哪里讲得顺，自动为你算出记忆债。
        </div>
      ) : groups.length === 0 ? (
        <div className="v210-debt-zero">
          <CheckCircle2 size={22} />
          <div>
            <b>今日记忆债已清零（已评估 {debt.total_practiced_cues} 句，暂无到期或薄弱句）</b>
            <p>继续保持！到了复习间隔日的句子会自动回到这里提醒你温习。</p>
          </div>
        </div>
      ) : (
        <>
          <div className="v210-summary-chips">
            <span className="is-red">今日待清记忆债 <b>{debt.total_debt_count}</b> 句</span>
            <span className="is-amber">已到期复习 <b>{debt.due_count}</b> 句</span>
            <span>薄弱掌握（&lt;75分） <b>{debt.weak_count}</b> 句</span>
            <span>累计评估句数 <b>{debt.total_practiced_cues}</b></span>
          </div>
          <div className="v210-debt-grid">
            {groups.map((g) => (
              <div key={g.script_id} className="v210-debt-card">
                <div className="v210-debt-top">
                  <b title={g.script_title}>{g.script_title || '练习稿本'}</b>
                  <span className="v210-debt-count">{g.weak_count} 句待练</span>
                </div>
                <div className="v210-debt-meter">
                  <i style={{ width: `${Math.max(4, Math.min(100, Number(g.avg_mastery || 0)))}%` }} />
                  <span>薄弱句均掌握度 {g.avg_mastery} 分</span>
                </div>
                <ul className="v210-debt-previews">
                  {(g.previews || []).map((p, idx) => <li key={idx}>· {p}</li>)}
                </ul>
                <button
                  type="button" className="v2-btn v2-btn-primary v2-btn-sm w-full"
                  disabled={busySid === g.script_id || g.script_exists === false}
                  onClick={() => handlePractice(g)}
                >
                  {busySid === g.script_id ? <Loader2 size={14} className="spin" /> : <Sparkles size={14} />}
                  只练这 {Math.min(8, g.weak_count)} 句薄弱句
                </button>
              </div>
            ))}
          </div>
        </>
      )}
    </div>
  )
}

// ---------------------------------------------------------------- 提示策略对比实验（P1-2）
export function HintBenchmarkPanel() {
  const [run, setRun] = useState(null)
  const [loading, setLoading] = useState(false)

  const load = useCallback(async () => {
    setLoading(true)
    try {
      const res = await api.trainingBenchmarks(30)
      const found = (res.items || []).find((b) => b.benchmark === 'hint_strategy_controlled_replay')
      setRun(found || null)
    } catch (e) {
      setRun(null)
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => { load() }, [load])

  const m = run?.metrics || {}
  const a = m.strategy_A_full_script
  const b = m.strategy_B_ladder_minimal
  const c = m.comparison

  return (
    <div className="dash-panel v210-panel" id="dash-hint-benchmark">
      <div className="v210-panel-head">
        <div>
          <h3><TrendingUp size={18} /> 为什么不让 AI 直接告诉我下半句？</h3>
          <p className="v210-sub">提示策略控制变量对比实验：全量原句直提（如直接让豆包续写 / 展开全稿） vs EarWhisper 阶梯最小提示。</p>
        </div>
        <button type="button" className="v2-btn v2-btn-ghost v2-btn-sm" onClick={load} disabled={loading}>
          <RefreshCw size={14} className={loading ? 'spin' : ''} /> 刷新结果
        </button>
      </div>

      {!run || !a || !b ? (
        <div className="dash-empty-mini">
          暂无对比实验记录。在项目目录运行 <code>py -3.10 -X utf8 tools/evaluation/eval_hint_strategies.py</code> 即可真实回放实验并自动写入本表。
        </div>
      ) : (
        <>
          <div className="v210-bench-table-wrap">
            <table className="v210-bench-table">
              <thead>
                <tr>
                  <th>客观指标</th>
                  <th>策略 A · 全量原句直提</th>
                  <th>策略 B · EarWhisper 阶梯最小提示</th>
                  <th>对比结论</th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <td>提示暴露率（提示净字数 / 未读原稿字数）</td>
                  <td className="num">{a.hint_exposure_ratio}%</td>
                  <td className="num is-good">{b.hint_exposure_ratio}%</td>
                  <td className="is-good">剧透量降低 {c?.hint_exposure_reduction_pct ?? '—'}%</td>
                </tr>
                <tr>
                  <td>学生自主产出占比（非照搬提示的比例）</td>
                  <td className="num">{a.student_autonomous_ratio}%</td>
                  <td className="num is-good">{b.student_autonomous_ratio}%</td>
                  <td className="is-good">提升 {c?.autonomous_ratio_gain_pp ?? '—'} 个百分点</td>
                </tr>
                <tr>
                  <td>模拟恢复率（预算 4 轮内接上后半句）</td>
                  <td className="num">{a.recovery_rate}%</td>
                  <td className="num">{b.recovery_rate}%</td>
                  <td>{c?.recovery_rate_delta_pp} 个百分点</td>
                </tr>
                <tr>
                  <td>核心得分槽位覆盖率</td>
                  <td className="num">{a.mean_slot_coverage}%</td>
                  <td className="num">{b.mean_slot_coverage}%</td>
                  <td>{c?.slot_coverage_delta_pp} 个百分点</td>
                </tr>
                <tr>
                  <td>单次卡壳平均提示净字数</td>
                  <td className="num">{a.mean_hint_chars_per_stall} 字</td>
                  <td className="num is-good">{b.mean_hint_chars_per_stall} 字</td>
                  <td>更少干扰，留给大脑回想</td>
                </tr>
              </tbody>
            </table>
          </div>
          <div className="v210-bench-note">
            <b>口径声明（诚实标注）：</b>{m.disclaimer || '离线策略控制变量回放仿真，非真人随机对照实验'}。
            样本 N={m.sample_count}，固定种子 {m.seed}；两种策略共享同一学生记忆潜力表，提示函数真实调用线上 <code>choose_ladder_step</code> 代码。
            复现命令：<code>py -3.10 -X utf8 tools/evaluation/eval_hint_strategies.py</code>。
          </div>
        </>
      )}
    </div>
  )
}
