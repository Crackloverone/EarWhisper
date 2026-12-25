import React, { useCallback, useEffect, useRef, useState } from 'react'
import {
  AlertTriangle, ArrowLeft, Check, Clock, Copy, Download, FileText, Gauge, Loader2,
  Mic, Pause, Play, RefreshCw, Sparkles, Square, Timer, Volume2, Wand2,
} from 'lucide-react'
import { api } from '../../lib/api'
import { useCoachDictation } from '../../lib/coachDictation'
import {
  countUnits, copyTextToClipboard, downloadDataUrl, extractFileText, fmtSec, speakTextSequential,
} from '../../lib/speech'
import { renderClinicPosterDataUrl } from '../../lib/poster'

const FILLER_FALLBACK = ['然后', '那个', '就是', '嗯', '呃']

function normStr(s) {
  return String(s || '').replace(/[\s\p{P}\p{S}]+/gu, '')
}

function splitParagraphsClient(text) {
  // 与后端 parse_script_paragraphs 保持一致的粗切分（前端状态条实时跟踪用）
  const raw = String(text || '').replace(/\r\n/g, '\n')
  const blocks = raw.split(/(?=\n\s*(?:【第?\d+页|\*\*第?\d+页|第\s*\d+\s*页[ ：:]))|\n\s*\n/)
  const out = []
  blocks.forEach((b) => {
    const joined = b.split('\n').map((x) => x.trim()).filter(Boolean).join('\n')
    if (!joined) return
    if (joined.length > 220 && !joined.slice(0, 4).includes('【')) {
      const sents = joined.split(/(?<=[。！？!?])/)
      let cur = ''
      sents.forEach((s) => {
        if ((cur + s).length > 160 && cur) { out.push(cur); cur = s } else { cur += s }
      })
      if (cur.trim()) out.push(cur.trim())
    } else {
      out.push(joined)
    }
  })
  return out
}

export default function ClinicArena({ initialTemplateId = '', onExit, onPracticeCompressed }) {
  const [step, setStep] = useState('setup') // setup | live | report
  const [scriptText, setScriptText] = useState('')
  const [targetMin, setTargetMin] = useState(5)
  const [strictFollow, setStrictFollow] = useState(true)

  // live
  const [elapsedS, setElapsedS] = useState(0)
  const [paused, setPaused] = useState(false)
  const [liveCpm, setLiveCpm] = useState(0)
  const [curParaIdx, setCurParaIdx] = useState(0)
  const [showTranscript, setShowTranscript] = useState(false)
  const [scriptPageNote, setScriptPageNote] = useState('')

  // report
  const [report, setReport] = useState(null)
  const [posterUrl, setPosterUrl] = useState('')
  const [compressing, setCompressing] = useState(false)
  const [compress, setCompress] = useState(null)
  const [practicing, setPracticing] = useState(false)
  const [editedCompressed, setEditedCompressed] = useState('')
  const [copied, setCopied] = useState(false)
  const [loading, setLoading] = useState(false)
  const [loadingText, setLoadingText] = useState('')
  const [err, setErr] = useState('')

  const startWallRef = useRef(0)
  const pausedAccRef = useRef(0)
  const pauseStartRef = useRef(0)
  const paraEnterRef = useRef({})
  const maxParaIdxRef = useRef(0)
  const histRef = useRef([]) // {t, u}
  const scriptTextRef = useRef('')
  const targetSRef = useRef(300)
  const dict = useCoachDictation()

  useEffect(() => () => dict.close(), [dict])

  const paras = React.useMemo(() => splitParagraphsClient(scriptText), [scriptText])
  const paraUnits = React.useMemo(() => paras.map((p) => countUnits(p)), [paras])
  const totalScriptUnits = React.useMemo(() => paraUnits.reduce((a, b) => a + b, 0), [paraUnits])
  const targetS = Math.max(30, Math.round(Number(targetMin || 5) * 60))

  const loadReportTemplate = useCallback(async () => {
    try {
      const r = await api.coachTemplateDetail('report_5min')
      const t = (r && r.template && (r.template.text || (r.template.items || []).map((it, idx) => `【第${idx + 1}页】${it.question}\n${it.ref_answer}`).join('\n\n'))) || ''
      if (t) {
        setScriptText(t)
        setTargetMin(5)
        setScriptPageNote('已装入「课堂 5 分钟汇报万能结构模板」（痛点—方案—数据—成效—展望）')
        return
      }
    } catch (e) { /* fallback */ }
    setScriptText(
      '【第1页】各位老师、同学好，今天我汇报的题目是面向课堂展示的协作学习方案。\n'
      + '【第2页】目前大家在小组作业里最大的痛点是分工不清、临上台前才发现内容对不上，而且排练时间很少。\n'
      + '【第3页】我们的方案分三步：先统一任务看板，再用固定时间点自动汇总进度，最后上台前做一次限时模拟。\n'
      + '【第4页】实测下来，准备时间从原来的六个小时缩短到了三个小时，课堂展示的完整度提升了四成。\n'
      + '【第5页】总结来说，核心就是提前对齐目标、减少重复沟通。我的汇报到此结束，谢谢大家！',
    )
    setTargetMin(5)
    setScriptPageNote('已填入 5 页汇报示例稿')
  }, [])

  useEffect(() => {
    if (initialTemplateId === 'report_5min') loadReportTemplate()
  }, [initialTemplateId, loadReportTemplate])

  // 计时器与当前段进度推算（照稿念友好 + 超时预警）
  useEffect(() => {
    if (step !== 'live' || paused) return undefined
    const timer = window.setInterval(() => {
      const now = Date.now()
      const sec = Math.max(0, (now - startWallRef.current - pausedAccRef.current) / 1000)
      setElapsedS(sec)

      const tText = scriptTextRef.current
      const localParas = splitParagraphsClient(tText)
      const localUnits = localParas.map((p) => countUnits(p))
      const localTotal = localUnits.reduce((a, b) => a + b, 0) || 1

      // 定位当前段落：找转写尾部在哪些段里出现过（只前进不后退）
      const spokenAll = normStr([...dict.segments.map((s) => s.text), dict.partial].join(''))
      const tail = spokenAll.slice(-24)
      let foundIdx = maxParaIdxRef.current
      if (tail.length >= 4 && localParas.length > 0) {
        localParas.forEach((p, idx) => {
          const np = normStr(p)
          if (!np) return
          // 用尾部片段的子串或前缀匹配段落前/中部
          const probe = tail.slice(-10)
          if (probe.length >= 4 && np.includes(probe)) foundIdx = Math.max(foundIdx, idx)
          else if (np.includes(tail.slice(0, 6))) foundIdx = Math.max(foundIdx, idx)
        })
      }
      if (foundIdx !== maxParaIdxRef.current) {
        paraEnterRef.current[foundIdx] = sec
        maxParaIdxRef.current = foundIdx
      }
      setCurParaIdx(maxParaIdxRef.current)

      // 实时语速：最近 15 秒窗口（不足 4 秒用全程平均）
      const spokenUnits = countUnits([...dict.segments.map((s) => s.text), dict.partial].join(''))
      histRef.current.push({ t: sec, u: spokenUnits })
      histRef.current = histRef.current.filter((h) => sec - h.t <= 15)
      const h0 = histRef.current[0]
      const cpm = h0 && sec - h0.t >= 4
        ? Math.round(((spokenUnits - h0.u) / (sec - h0.t)) * 60)
        : (sec > 3 ? Math.round(spokenUnits / (sec / 60)) : 0)
      setLiveCpm(cpm)
    }, 500)
    return () => window.clearInterval(timer)
  }, [step, paused, dict.segments, dict.partial])

  const startLive = async () => {
    if (!scriptText.trim()) {
      setErr('请先粘贴你的汇报讲稿，或点击「一键填入万能汇报模板」')
      return
    }
    setErr('')
    scriptTextRef.current = scriptText
    targetSRef.current = targetS
    paraEnterRef.current = { 0: 0 }
    maxParaIdxRef.current = 0
    histRef.current = []
    setCurParaIdx(0)
    setElapsedS(0)
    setLiveCpm(0)
    setPaused(false)
    pausedAccRef.current = 0
    try {
      await dict.startContinuous('zh')
      startWallRef.current = Date.now()
      setStep('live')
    } catch (e) {
      setErr(e.message || '无法打开麦克风，请检查权限')
    }
  }

  const togglePause = () => {
    if (!paused) {
      pauseStartRef.current = Date.now()
      setPaused(true)
      dict.cancelCurrent()
    } else {
      pausedAccRef.current += Date.now() - pauseStartRef.current
      setPaused(false)
      dict.startContinuous('zh').catch(() => {})
    }
  }

  const finishLive = async () => {
    const now = Date.now()
    const extraPause = paused ? (now - pauseStartRef.current) : 0
    const realDur = Math.max(2, (now - startWallRef.current - pausedAccRef.current - extraPause) / 1000)
    setLoading(true)
    setLoadingText('正在统计口水词、语速区间与段落用时…')
    try {
      const out = paused
        ? { segments: dict.segments, transcript: dict.segments.map((s) => s.text).join(''), duration_s: realDur }
        : await dict.stopContinuous()
      dict.close()
      const segs = (out.segments || []).map((s) => ({ text: s.text, start_s: s.start_s ?? 0, end_s: s.end_s ?? 2 }))
      const transcript = (out.transcript || '').trim() || segs.map((s) => s.text).join('')
      const res = await api.coachClinicAnalyze({
        script_text: scriptTextRef.current,
        segments: segs,
        duration_s: out.duration_s && out.duration_s > 0 ? out.duration_s : realDur,
        target_s: targetSRef.current,
        full_transcript: transcript,
      })
      setReport(res)
      setCompress(null)
      setEditedCompressed('')
      try {
        setPosterUrl(renderClinicPosterDataUrl(res, null, window.location.origin))
      } catch (e) { setPosterUrl('') }
      setStep('report')
    } catch (e) {
      setErr(e.message || '生成急救单失败')
    } finally {
      setLoading(false)
      setLoadingText('')
    }
  }

  const runCompress = async () => {
    if (!report) return
    setCompressing(true)
    setErr('')
    try {
      const res = await api.coachClinicCompress({
        script_text: scriptTextRef.current,
        target_s: targetSRef.current,
        actual_s: report.duration_s,
        use_llm: true,
      })
      setCompress(res)
      setEditedCompressed(res.compressed_script || '')
      try {
        setPosterUrl(renderClinicPosterDataUrl(report, res, window.location.origin))
      } catch (e) { /* keep old poster */ }
    } catch (e) {
      setErr(e.message || 'AI 压稿失败，请重试')
    } finally {
      setCompressing(false)
    }
  }

  // 极简状态条实时指标
  const curPara = paras[curParaIdx] || ''
  const curParaUnits = countUnits(curPara) || 1
  const cumPlannedBefore = paraUnits.slice(0, curParaIdx).reduce((a, b) => a + b, 0)
  const plannedBeforeS = totalScriptUnits ? (cumPlannedBefore / totalScriptUnits) * targetS : 0
  const curPlannedS = totalScriptUnits ? (curParaUnits / totalScriptUnits) * targetS : targetS / Math.max(1, paras.length)
  const paraEnterS = paraEnterRef.current[curParaIdx] ?? plannedBeforeS
  const curParaSpentS = Math.max(0, elapsedS - paraEnterS)
  const overParaS = curParaSpentS - curPlannedS
  const isParaOver30 = strictFollow && overParaS > 30

  const plannedLeftS = Math.max(0, targetS - elapsedS)
  // 已完成段落的实际/计划比，用来推算剩余部分还要讲多久
  const spentInPast = Math.max(0, plannedBeforeS)
  const paceRatio = plannedBeforeS > 8
    ? Math.max(0.6, Math.min(1.8, (elapsedS - Math.min(curParaSpentS, curPlannedS)) / Math.max(1, spentInPast)))
    : 1
  const remainPlannedRaw = Math.max(0, targetS - plannedBeforeS - Math.min(curPlannedS, curParaSpentS))
  const estLeftS = Math.round(remainPlannedRaw * paceRatio)
  const estFinishTotalS = elapsedS + estLeftS
  const overallRatio = Math.min(1, elapsedS / targetS)

  const handleCopyCompress = async () => {
    const ok = await copyTextToClipboard(editedCompressed)
    if (ok) { setCopied(true); window.setTimeout(() => setCopied(false), 2400) }
  }

  const speakCompressed = async () => {
    if (!editedCompressed.trim()) return
    const h = await speakTextSequential(editedCompressed, { voice: 'xiaoya' })
  }

  // ------------------------------------------------------------------ 渲染
  if (step === 'setup') {
    const estSeconds = totalScriptUnits / (230 / 60)
    return (
      <div className="v2-setup">
        <div className="v2-scene-intro">
          <span className="v2-kicker">5 分钟汇报急救室 · 超时审判 + 口水词统计 + 一键压稿</span>
          <h2>排练感觉挺好，上台一讲就超时？</h2>
          <p className="v2-lead">
            可以照着稿子念！试讲时屏幕只留一条极简状态条：讲到第几段、语速多少、预计剩几秒；哪段超计划 30 秒立刻变黄提醒。讲完出一张能直接甩进小组群的「上台急救单」。
          </p>
        </div>

        <div className="v2-clinic-setup-grid">
          <div className="v2-paste-card">
            <div className="v2-paste-head">
              <h3>粘贴你的汇报讲稿 / PPT 逐页大纲</h3>
              <div className="flex-gap-8">
                <button type="button" className="v2-btn v2-btn-sm v2-btn-outline" onClick={loadReportTemplate}>
                  <Sparkles size={14} /> 一键填万能模板
                </button>
                <label className="v2-btn v2-btn-sm v2-btn-outline v2-file-btn">
                  <FileText size={14} /> 上传 .txt / .docx
                  <input
                    type="file" accept=".txt,.md,.docx" hidden
                    onChange={async (e) => {
                      const f = e.target.files && e.target.files[0]
                      if (!f) return
                      try { setScriptText(await extractFileText(f)) } catch (err2) { setErr(err2.message) } finally { e.target.value = '' }
                    }}
                  />
                </label>
              </div>
            </div>
            <textarea
              className="v2-textarea" rows={13} value={scriptText}
              onChange={(e) => setScriptText(e.target.value)}
              placeholder={'直接粘贴完整讲稿即可；如果每页 PPT 开头写了【第1页】【第2页】，系统会按页精准计算每页时长与超时提醒。\n也可以按空行分段。'}
            />
            {scriptPageNote && <div className="v2-ok-line"><Check size={14} /> {scriptPageNote}</div>}
            {scriptText.trim() && (
              <div className="v2-est-line">
                共 {paras.length} 段 / {totalScriptUnits} 字 · 按常速 230 字/分估算约需 <b>{fmtSec(estSeconds)}</b>
                {estSeconds > targetS * 1.08 && <em className="c-amber">（略超你的 {fmtSec(targetS)} 目标，正好测测压到多少最合适）</em>}
              </div>
            )}
          </div>

          <div className="v2-side-config-card">
            <h3>老师规定时长</h3>
            <div className="v2-target-input-row">
              <input
                type="number" min="1" max="60" step="0.5" className="v2-target-num"
                value={targetMin} onChange={(e) => setTargetMin(e.target.value)}
              />
              <span>分钟</span>
            </div>
            <div className="v2-preset-btns">
              {[3, 5, 8, 10].map((m) => (
                <button key={m} type="button" className={Number(targetMin) === m ? 'is-on' : ''} onClick={() => setTargetMin(m)}>{m} 分钟</button>
              ))}
            </div>
            <label className="v2-check-card">
              <input type="checkbox" checked={strictFollow} onChange={(e) => setStrictFollow(e.target.checked)} />
              <div><b>分段超时提醒</b><span>某一段讲超计划 30 秒，立即提示「下一段需要加快」</span></div>
            </label>
            {err && <div className="v2-error-bar"><AlertTriangle size={16} /> {err}</div>}
            <button type="button" className="v2-btn v2-btn-primary v2-btn-lg w-full" onClick={startLive}>
              <Mic size={20} /> 开始试讲
            </button>
            <small className="v2-muted-line">第一次来的同学不用脱稿，直接照着念，先把「超时」和「口水词」抓出来。</small>
          </div>
        </div>
      </div>
    )
  }

  if (step === 'live') {
    const barTone = isParaOver30 ? (overParaS > 60 ? 'danger' : 'warn') : (elapsedS > targetS ? 'danger' : 'good')
    return (
      <div className="v2-clinic-live">
        {/* 极简状态条（用户核心诉求） */}
        <div className={`v2-minimal-bar tone-${barTone}`}>
          <div className="v2-min-cell">
            <span>当前进度</span>
            <strong>第 {curParaIdx + 1} / {paras.length} 段</strong>
          </div>
          <div className="v2-min-cell">
            <span>已用时 / 目标</span>
            <strong className={elapsedS > targetS ? 'c-red' : ''}>{fmtSec(elapsedS)} <small>/ {fmtSec(targetS)}</small></strong>
          </div>
          <div className="v2-min-cell">
            <span>当前语速</span>
            <strong className={liveCpm > 270 ? 'c-amber' : ''}>{liveCpm || '—'} <small>字/分</small></strong>
          </div>
          <div className="v2-min-cell">
            <span>预计剩余</span>
            <strong className={estFinishTotalS > targetS + 15 ? 'c-amber' : ''}>{fmtSec(estLeftS)}</strong>
          </div>
          <div className="v2-min-progress"><i style={{ width: `${overallRatio * 100}%` }} /></div>
        </div>

        {isParaOver30 && (
          <div className="v2-over-banner">
            <Timer size={20} /> <b>这一段讲太久了，下一段需要加快</b>
            <span>本段已比计划多讲 {Math.round(overParaS)} 秒</span>
          </div>
        )}
        {!isParaOver30 && liveCpm > 285 && elapsedS > 8 && (
          <div className="v2-soft-banner is-amber">语速飙到 {liveCpm} 字/分了，像赶火车背书，稍微放慢半拍让听众消化。</div>
        )}
        {elapsedS > targetS && (
          <div className="v2-soft-banner is-red">已经超过 {fmtSec(targetS)} 红线 {fmtSec(elapsedS - targetS)}，上台大概率被叫停！</div>
        )}

        <div className={`v2-script-pages ${showTranscript ? 'is-split' : ''}`}>
          {paras.map((p, idx) => {
            const done = idx < curParaIdx
            const active = idx === curParaIdx
            const plannedS = totalScriptUnits ? (paraUnits[idx] / totalScriptUnits) * targetS : 0
            return (
              <div
                key={idx}
                className={`v2-page-block ${done ? 'is-done' : ''} ${active ? 'is-active' : ''}`}
                onClick={() => { maxParaIdxRef.current = idx; paraEnterRef.current[idx] = elapsedS; setCurParaIdx(idx) }}
                title="点击可手动校准到这里"
              >
                <div className="v2-page-head">
                  <span>{done ? <Check size={14} /> : null} 第 {idx + 1} 段</span>
                  <small>计划约 {fmtSec(plannedS)}</small>
                </div>
                <p>{p}</p>
              </div>
            )
          })}
        </div>

        {showTranscript && (
          <div className="v2-transcript-box">
            <p><span>{dict.segments.map((s) => s.text).join('')}</span><em>{dict.partial}</em></p>
          </div>
        )}

        {loading && <div className="v2-loading-bar"><Loader2 size={16} className="spin" /> {loadingText}</div>}
        {err && <div className="v2-error-bar"><AlertTriangle size={16} /> {err}</div>}

        <div className="v2-sticky-bottom-bar">
          <div className="v2-rec-status">
            <i className={dict.isListening && !paused ? 'is-breathing' : ''} />
            {paused ? '已暂停计时' : (dict.isListening ? '正在收音 · 可照稿念' : '麦克风未在收音，点右侧恢复')}
          </div>
          <button type="button" className="v2-btn v2-btn-outline v2-btn-sm" onClick={() => setShowTranscript((s) => !s)}>
            {showTranscript ? '隐藏转写文字' : '看实时转写'}
          </button>
          <button type="button" className="v2-btn v2-btn-outline v2-btn-sm" onClick={togglePause}>
            {paused ? <Play size={15} /> : <Pause size={15} />} {paused ? '继续试讲' : '暂停喝水'}
          </button>
          <button type="button" className="v2-btn v2-btn-primary v2-btn-lg" disabled={loading} onClick={finishLive}>
            <Square size={17} /> 讲完了，生成上台急救单
          </button>
        </div>
      </div>
    )
  }

  // report
  return (
    <div className="v2-report-page">
      <div className="v2-report-head-row">
        <div>
          <span className="v2-kicker">试讲结束 · 上台急救单已生成</span>
          <h2>别凭感觉排练了，数据把你的问题全摊开了。</h2>
        </div>
        <div className="flex-gap-8">
          <button type="button" className="v2-btn v2-btn-outline" onClick={() => { setStep('setup'); setReport(null) }}>
            <RefreshCw size={16} /> 再试讲一遍
          </button>
        </div>
      </div>

      {report && (
        <div className="v2-report-cards-grid">
          <div className="v2-report-left">
            {/* 时长卡 */}
            <div className={`v2-metric-hero tone-${report.time_level}`}>
              <div className="v2-hero-score">
                <strong>{report.score}</strong>
                <span>急救分 · {report.grade} 级</span>
              </div>
              <div className="v2-hero-time">
                <div className="v2-time-pair">
                  <div><span>目标</span><b>{report.target_label}</b></div>
                  <div className="arrow">→</div>
                  <div><span>实测</span><b className={report.time_level === 'good' ? 'c-green' : 'c-red'}>{report.duration_label}</b></div>
                </div>
                <p className="v2-verdict">{report.time_verdict}</p>
              </div>
            </div>

            {/* 口水词审判 */}
            <div className="v2-panel-card">
              <div className="v2-panel-title">
                <h3>口水词审判</h3>
                <span>共 <b className="c-red">{report.fillers?.total || 0}</b> 次（{report.fillers?.per_min || 0} 次/分）</span>
              </div>
              {(report.fillers?.items || []).length ? (
                <div className="v2-filler-table">
                  {report.fillers.items.slice(0, 6).map((it) => (
                    <div key={it.word} className="v2-filler-row">
                      <b>「{it.word}」</b>
                      <div className="v2-filler-bar">
                        <i style={{ width: `${Math.min(100, (it.count / Math.max(1, report.fillers.items[0].count)) * 100)}%` }} />
                      </div>
                      <strong>×{it.count}</strong>
                      <span>{(it.times || []).slice(0, 5).map((t) => t.label).join('、')}</span>
                    </div>
                  ))}
                </div>
              ) : (
                <p className="c-green">一次明显口水词都没抓到，干净利落！</p>
              )}
            </div>

            {/* 语速警报 */}
            <div className="v2-panel-card">
              <div className="v2-panel-title">
                <h3>语速警报（全程均速 {report.cpm} 字/分）</h3>
              </div>
              {(report.rate_alerts || []).length ? (
                <ul className="v2-alert-list">
                  {report.rate_alerts.map((a, i) => (
                    <li key={i} className={a.kind === 'fast' ? 'is-fast' : 'is-slow'}>
                      <Gauge size={16} /> <span>{a.message}</span>
                    </li>
                  ))}
                </ul>
              ) : (
                <p className="c-green">整场语速稳定在舒适区，没有明显的飙车或冷场区间。</p>
              )}
            </div>

            {/* 一键 AI 压稿 */}
            <div className="v2-panel-card is-highlight">
              <div className="v2-panel-title">
                <div>
                  <h3><Wand2 size={18} /> 一键 AI 压稿 + 5 词极简提词卡</h3>
                  <small>自动砍掉重复铺垫，保留核心数据与结论，压到刚好留 20 秒缓冲（5 分钟目标 → 4:40 稿）</small>
                </div>
                <button type="button" className="v2-btn v2-btn-primary" disabled={compressing} onClick={runCompress}>
                  {compressing ? <Loader2 size={16} className="spin" /> : <Sparkles size={16} />}
                  {compressing ? '本地 Qwen 正在精修…' : (compress ? '重新压稿' : '一键 AI 压稿')}
                </button>
              </div>

              {compress && (
                <div className="v2-compress-result">
                  <div className="v2-kw-card-row">
                    {(compress.keywords || []).map((k, i) => (
                      <div key={i} className="v2-kw-card"><small>0{i + 1}</small><b>{k}</b></div>
                    ))}
                  </div>
                  <p className="v2-cut-summary">
                    {compress.cut_summary}（预计讲完 {fmtSec(compress.estimated_seconds)}，目标 {compress.target_label} · {compress.provider === 'qwen' ? '本地 Qwen 生成' : '规则精炼兜底'}）
                  </p>
                  <textarea
                    className="v2-textarea" rows={9} value={editedCompressed}
                    onChange={(e) => setEditedCompressed(e.target.value)}
                  />
                  <div className="v2-action-row">
                    <button
                      type="button" className="v2-btn v2-btn-primary" disabled={practicing || !(editedCompressed || '').trim()}
                      onClick={async () => {
                        const text = (editedCompressed || '').trim()
                        if (!text || practicing) return
                        if (!onPracticeCompressed) {
                          setErr('当前环境不支持一键带入提词台，请使用「复制精修讲稿」。')
                          return
                        }
                        setPracticing(true)
                        setErr('')
                        try {
                          await onPracticeCompressed({
                            text,
                            title: `急救精修 · ${scriptText.replace(/\s+/g, '').slice(0, 10) || '汇报稿'}`,
                            keywords: compress.keywords || [],
                            baseline: {
                              duration_s: Number(report.duration_s || 0) || 0,
                              target_label: report.target_label || `${targetMin}:00`,
                              duration_label: report.duration_label || '',
                              time_verdict: report.time_verdict || '',
                              score: report.score,
                              grade: report.grade || '',
                              cpm: report.cpm || 0,
                              fillers: { total: report.fillers?.total || 0 },
                            },
                          })
                        } catch (e) {
                          setErr(e.message || '带入提词台失败，请重试')
                        } finally {
                          setPracticing(false)
                        }
                      }}
                    >
                      {practicing ? <Loader2 size={16} className="spin" /> : <Play size={16} />}
                      {practicing ? '正在载入提词台…' : '用精修稿去提词台实战'}
                    </button>
                    <button type="button" className="v2-btn v2-btn-sm v2-btn-outline" onClick={handleCopyCompress}>
                      {copied ? <Check size={14} /> : <Copy size={14} />} {copied ? '已复制精修稿' : '复制精修讲稿'}
                    </button>
                    <button type="button" className="v2-btn v2-btn-sm v2-btn-outline" onClick={speakCompressed}>
                      <Volume2 size={14} /> 听示范语速朗读
                    </button>
                  </div>
                </div>
              )}
            </div>
          </div>

          {/* 右侧海报 */}
          <div className="v2-report-right">
            <div className="v2-sticky-poster">
              <div className="v2-poster-title">上台急救单 · 一键甩进课程小组群</div>
              {posterUrl && <img src={posterUrl} alt="上台急救单海报" />}
              <div className="v2-action-row col-stack">
                <button
                  type="button" className="v2-btn v2-btn-primary w-full"
                  onClick={() => {
                    // 下载前用最新 editedCompressed 字数不影响海报关键词展示（关键词不变）
                    downloadDataUrl(posterUrl, `上台急救单-${report.score}分.png`)
                  }}
                >
                  <Download size={17} /> 保存成绩单海报（PNG）
                </button>
                <button
                  type="button" className="v2-btn v2-btn-outline w-full"
                  onClick={async () => {
                    const txt = `我用 5 分钟汇报急救室测了一下：目标 ${report.target_label}，实测 ${report.duration_label}，说了 ${report.fillers?.total || 0} 次口水词，急救分 ${report.score}！你们汇报会不会超时？`
                    const ok = await copyTextToClipboard(txt)
                    if (ok) { setCopied(true); window.setTimeout(() => setCopied(false), 2400) }
                  }}
                >
                  <Copy size={16} /> 复制吐槽文案去群里挑战同学
                </button>
              </div>
            </div>
          </div>
        </div>
      )}
      {err && <div className="v2-error-bar"><AlertTriangle size={16} /> {err}</div>}
    </div>
  )
}
