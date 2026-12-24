import React, { useCallback, useEffect, useRef, useState } from 'react'
import {
  AlertTriangle, ArrowLeft, ArrowRight, Award, Check, CheckCircle2, FileText, Flame,
  Loader2, Mic, RotateCcw, ShieldAlert, Sparkles, ThumbsUp, Volume2, XCircle,
} from 'lucide-react'
import { api } from '../../lib/api'
import { useCoachDictation } from '../../lib/coachDictation'
import { copyTextToClipboard, extractFileText, speakTextSequential } from '../../lib/speech'

const PERSONAS = [
  { id: 'gentle', label: '温和引导型老师', desc: '像平时熟悉的任课老师，会顺着你的话给你发挥空间，适合第一次脱敏。', voice: 'kokoro_xiaoxiao' },
  { id: 'strict', label: '严谨学术型考官', desc: '像毕业答辩/考研复试老师，专抠概念边界、数据出处和逻辑漏洞。', voice: 'xiaoya' },
  { id: 'stress', label: '压力面面试官', desc: '质疑你的方案、追问细节和权衡取舍，提前体验手心冒汗的感觉。', voice: 'kokoro_heart' },
]

const SAMPLE_MATERIAL =
  '计算机专业大三学生，做过离线实时演讲提词与复盘系统（FastAPI + React + 本地大模型 Qwen + FunASR 语音识别）。' +
  '个人负责流式语音跟踪、卡壳触发决策与本地数据库设计，熟悉 Python、C 语言与数据结构。' +
  '毕设想做实时人机交互方向，英语四级已过。'

export default function InterviewArena({ initialTemplateId = '', onExit }) {
  const [step, setStep] = useState('setup') // setup | live | report
  const [material, setMaterial] = useState('')
  const [persona, setPersona] = useState('strict')
  const [totalTurns, setTotalTurns] = useState(5)

  const [sessionId, setSessionId] = useState('')
  const [turn, setTurn] = useState(1)
  const [question, setQuestion] = useState('')
  const [turnResult, setTurnResult] = useState(null)
  const [history, setHistory] = useState([])
  const [spokenText, setSpokenText] = useState('')
  const [typedText, setTypedText] = useState('')
  const [showKeyboard, setShowKeyboard] = useState(false)
  const [speaking, setSpeaking] = useState(false)
  const [evaluating, setEvaluating] = useState(false)
  const [report, setReport] = useState(null)
  const [loading, setLoading] = useState(false)
  const [err, setErr] = useState('')

  const ttsRef = useRef(null)
  const epochRef = useRef(0)
  const dict = useCoachDictation()

  const stopSpeech = useCallback(() => {
    epochRef.current += 1
    if (ttsRef.current) { try { ttsRef.current.stop() } catch (e) { /* ignore */ } ttsRef.current = null }
    setSpeaking(false)
  }, [])

  useEffect(() => () => { stopSpeech(); dict.close() }, [stopSpeech, dict])

  const speakQ = useCallback(async (qText, voice = 'xiaoya') => {
    stopSpeech()
    const myEpoch = epochRef.current
    dict.cancelCurrent()
    dict.setSending(false)
    const h = await speakTextSequential(qText, { voice, onState: setSpeaking })
    if (myEpoch !== epochRef.current) { h.stop(); return }
    ttsRef.current = h
    await h.done
    if (myEpoch !== epochRef.current) return
    ttsRef.current = null
    try {
      await dict.beginPush('zh')
    } catch (e) { /* 手动点击兜底 */ }
  }, [dict, stopSpeech])

  const startInterview = async (matOverride, personaOverride) => {
    setLoading(true)
    setErr('')
    try {
      const res = await api.coachInterviewStart({
        material: matOverride !== undefined ? matOverride : material,
        persona: personaOverride || persona,
        total_turns: totalTurns,
      })
      setSessionId(res.session_id)
      setTurn(res.turn || 1)
      setQuestion(res.question || '')
      setTurnResult(null)
      setHistory([])
      setSpokenText('')
      setTypedText('')
      setReport(null)
      setStep('live')
      const pObj = PERSONAS.find((p) => p.id === (personaOverride || persona)) || PERSONAS[1]
      setTimeout(() => speakQ(res.question || '', pObj.voice), 80)
    } catch (e) {
      setErr(e.message || '开局失败')
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    if (initialTemplateId === 'intro_en' || initialTemplateId === 'cs_kaoyan') {
      startInterview(SAMPLE_MATERIAL, 'strict')
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [initialTemplateId])

  const handleMic = async () => {
    if (dict.isListening) {
      const out = await dict.endPush()
      const t = (out.text || '').trim()
      setSpokenText((p) => (p ? `${p} ${t}` : t).trim())
      return
    }
    try { await dict.beginPush('zh') } catch (e) { setErr(e.message || '无法打开麦克风') }
  }

  const submitTurn = async () => {
    let combined = `${spokenText} ${dict.partial} ${typedText}`.trim()
    let durS = 0
    stopSpeech()
    if (dict.isListening) {
      const out = await dict.endPush()
      combined = `${combined} ${out.text || ''}`.trim()
      durS = out.duration_s || 0
    }
    if (!durS) durS = Math.max(10, combined.length / 3.5)
    const fillerCnt = (combined.match(/然后|那个|就是说|就是|嗯|呃/g) || []).length
    setEvaluating(true)
    setErr('')
    try {
      const res = await api.coachInterviewTurn({
        session_id: sessionId,
        answer_text: combined,
        duration_s: durS,
        filler_count: fillerCnt,
      })
      const record = {
        question, answer: combined, turn: res.turn || turn,
        score: res.turn_score, comment: res.comment, risks: res.risks || [], strengths: res.strengths || [],
      }
      setHistory((h) => [...h, record])
      setTurnResult(res)
      if (res.done && res.report) {
        setReport(res.report)
        setTimeout(() => { stopSpeech(); setStep('report'); dict.close() }, 1200)
      }
    } catch (e) {
      setErr(e.message || '提交失败，请重试')
    } finally {
      setEvaluating(false)
    }
  }

  const nextTurn = () => {
    if (!turnResult) return
    setTurn(turnResult.next_turn || turn + 1)
    setQuestion(turnResult.next_question || '请继续展开谈谈你的理解？')
    setTurnResult(null)
    setSpokenText('')
    setTypedText('')
    speakQ(turnResult.next_question || '请继续谈谈你的看法？')
  }

  const finishEarly = async () => {
    stopSpeech()
    dict.cancelCurrent()
    try {
      const rep = await api.coachInterviewFinish(sessionId)
      setReport(rep)
      setStep('report')
      dict.close()
    } catch (e) {
      setErr(e.message || '至少需要回答 1 题才能生成复盘报告')
    }
  }

  const startDangerPractice = async (dqList) => {
    if (!dqList || !dqList.length) return
    const n = Math.max(2, Math.min(8, dqList.length))
    const mat = `本场的核心目的是重新考核考生以下薄弱问题，请围绕这些薄弱点逐一提问：\n${dqList.map((d, i) => `${i + 1}. 薄弱问题：${d.question}；上次扣分原因：${d.reason}；参考要点：${d.reference_answer}`).join('\n')}`
    setLoading(true)
    try {
      const res = await api.coachInterviewStart({ material: mat, persona: 'strict', total_turns: n })
      setTotalTurns(n)
      setPersona('strict')
      setSessionId(res.session_id)
      setTurn(1)
      setQuestion(res.question)
      setTurnResult(null)
      setHistory([])
      setSpokenText('')
      setTypedText('')
      setReport(null)
      setStep('live')
      setTimeout(() => speakQ(res.question || ''), 80)
    } catch (e) {
      setErr(e.message || '专项补考开局失败')
    } finally {
      setLoading(false)
    }
  }

  // ------------------------------------------------------------------ 渲染
  if (step === 'setup') {
    return (
      <div className="v2-setup">
        <div className="v2-scene-intro">
          <span className="v2-kicker">模拟考官面试 · 考研复试 / 求职面试 / 课程答辩都能练</span>
          <h2>你不是背不下来，是怕老师顺着你的话往下追。</h2>
          <p className="v2-lead">
            考官耳机念题，你口头作答；每题结束本地 Qwen 当场打分、犀利点评，并根据你刚才的回答生成下一道深挖追问。面完直接给你「危险问题清单」，答崩的题自动记入问答资产库。
          </p>
        </div>

        <div className="v2-persona-grid">
          {PERSONAS.map((p) => (
            <button
              key={p.id} type="button"
              className={`v2-persona-card ${persona === p.id ? 'is-selected' : ''}`}
              onClick={() => setPersona(p.id)}
            >
              <div className="v2-persona-top">
                <b>{p.label}</b>
                {persona === p.id && <CheckCircle2 size={18} />}
              </div>
              <p>{p.desc}</p>
            </button>
          ))}
        </div>

        <div className="v2-paste-card">
          <div className="v2-paste-head">
            <h3>递给考官一份「背景材料」（简历 / 自我介绍 / 项目简介）</h3>
            <div className="flex-gap-8">
              <button type="button" className="v2-btn v2-btn-sm v2-btn-outline" onClick={() => setMaterial(SAMPLE_MATERIAL)}>
                <Sparkles size={14} /> 填一份计算机学生示例
              </button>
              <label className="v2-btn v2-btn-sm v2-btn-outline v2-file-btn">
                <FileText size={14} /> 上传简历 / 材料
                <input
                  type="file" accept=".txt,.md,.docx" hidden
                  onChange={async (e) => {
                    const f = e.target.files && e.target.files[0]
                    if (!f) return
                    try { setMaterial(await extractFileText(f)) } catch (err2) { setErr(err2.message) } finally { e.target.value = '' }
                  }}
                />
              </label>
            </div>
          </div>
          <textarea
            className="v2-textarea" rows={7} value={material}
            onChange={(e) => setMaterial(e.target.value)}
            placeholder="粘贴你的简历、自我介绍、项目介绍，或者本学期课程知识点范围。留空也可以直接面——考官会问通用高频题。"
          />
          <div className="v2-turns-row">
            <span>面试题数：</span>
            {[3, 5, 8].map((n) => (
              <button key={n} type="button" className={`v2-pill-btn ${totalTurns === n ? 'is-on' : ''}`} onClick={() => setTotalTurns(n)}>
                {n} 题 {n === 3 ? '（快速 5 分钟）' : ''}
              </button>
            ))}
          </div>
          {err && <div className="v2-error-bar"><AlertTriangle size={16} /> {err}</div>}
          <div className="v2-action-row">
            <button type="button" className="v2-btn v2-btn-primary v2-btn-lg" disabled={loading} onClick={() => startInterview()}>
              {loading ? <Loader2 size={20} className="spin" /> : <Mic size={20} />}
              {loading ? '考官正在就位…' : '开始模拟面试'}
            </button>
            {onExit && <button type="button" className="v2-btn v2-btn-ghost" onClick={onExit}><ArrowLeft size={16} /> 返回</button>}
          </div>
        </div>
      </div>
    )
  }

  if (step === 'report' && report) {
    return (
      <div className="v2-report-page">
        <div className="v2-iv-report-hero">
          <div className={`v2-iv-score-box tone-${report.grade === 'A' || report.grade === 'B' ? 'good' : (report.grade === 'C' ? 'warn' : 'danger')}`}>
            <strong>{report.score}</strong>
            <span>{report.grade} 级</span>
          </div>
          <div className="v2-iv-hero-text">
            <span className="v2-kicker">模拟面试结束 · 考官视角体检报告</span>
            <h2>{report.tag}</h2>
            <p>{report.summary}</p>
            <div className="v2-iv-mini-kpis">
              <span>考官：{report.persona_label}</span>
              <span>共答 {report.total_turns} 题</span>
              <span>平均每题 {report.avg_turn_s}s</span>
              <span>发挥不稳题数：{report.blank_count}</span>
            </div>
          </div>
        </div>

        <div className="v2-two-col">
          <div className="v2-panel-card">
            <h3><ThumbsUp size={17} className="c-green" /> 你的加分亮点</h3>
            <ul className="v2-clean-list green">
              {(report.strengths || []).slice(0, 5).map((s, i) => <li key={i}>{s}</li>)}
            </ul>
          </div>
          <div className="v2-panel-card">
            <h3><ShieldAlert size={17} className="c-amber" /> 反复暴露的风险点</h3>
            <ul className="v2-clean-list amber">
              {(report.risks || []).slice(0, 5).map((s, i) => <li key={i}>{s}</li>)}
            </ul>
          </div>
        </div>

        <div className="v2-panel-card">
          <div className="v2-panel-title">
            <h3>最需要补考的 {report.dangerous_questions?.length || 0} 道危险题</h3>
            <small>这些题连同表现不稳的追问已经自动存入本地「问答资产库」，可在自测复盘中长期查看</small>
          </div>
          <div className="v2-dq-list">
            {(report.dangerous_questions || []).map((d, i) => (
              <div key={i} className="v2-dq-item">
                <div className="v2-dq-head">
                  <span className="v2-chip v2-chip-amber">危险度 TOP {i + 1} · {d.score} 分</span>
                  <b>{d.question}</b>
                </div>
                <p className="v2-dq-reason">扣分原因：{d.reason}</p>
                <div className="v2-dq-ref"><b>参考答法骨架：</b>{d.reference_answer}</div>
              </div>
            ))}
          </div>
          <div className="v2-action-row">
            <button type="button" className="v2-btn v2-btn-primary" disabled={loading} onClick={() => startDangerPractice(report.dangerous_questions)}>
              <RotateCcw size={17} /> 就盯着这几道危险题再面一轮
            </button>
            <button
              type="button" className="v2-btn v2-btn-outline"
              onClick={async () => {
                const txt = `我的模拟面试报告（${report.score}分 · ${report.tag}）\n最需要补的 ${report.dangerous_questions?.length || 0} 道题：\n` +
                  (report.dangerous_questions || []).map((d, i) => `${i + 1}. ${d.question}\n   参考：${d.reference_answer}`).join('\n')
                await copyTextToClipboard(txt)
                setErr('复习清单已复制到剪贴板，可发给一起准备复试的同学互考！')
              }}
            >
              <FileText size={16} /> 复制危险题复习清单
            </button>
            <button type="button" className="v2-btn v2-btn-ghost" onClick={() => { setStep('setup'); setReport(null) }}>
              换个人设 / 换材料重新面
            </button>
          </div>
          {err && <div className="v2-ok-line">{err}</div>}
        </div>
      </div>
    )
  }

  // live
  const curPersona = PERSONAS.find((p) => p.id === persona) || PERSONAS[1]
  return (
    <div className="v2-iv-live">
      <div className="v2-live-topbar">
        <div className="v2-live-title"><Mic size={18} /> <b>{curPersona.label}</b></div>
        <span className="v2-progress-text">第 {turn} 题 / 共 {totalTurns} 题</span>
        <div className="v2-live-progress-track"><i style={{ width: `${((turn - (turnResult ? 0 : 1)) / totalTurns) * 100}%` }} /></div>
        <button type="button" className="v2-btn v2-btn-sm v2-btn-ghost" onClick={finishEarly}>提前结束并出报告</button>
      </div>

      <div className="v2-iv-question-card">
        <div className="v2-q-meta">
          <span className="v2-q-badge">考官提问 · 第 {turn} 题</span>
          <button type="button" className="v2-link-btn" onClick={() => speakQ(question)}>
            {speaking ? <Loader2 size={14} className="spin" /> : <Volume2 size={15} />} {speaking ? '考官正在说话…' : '让考官再念一遍'}
          </button>
        </div>
        <h2 className="v2-question-text">{question}</h2>
      </div>

      <div className="v2-answer-stage">
        {!turnResult ? (
          <div className="v2-mic-panel">
            <button
              type="button" className={`v2-mic-circle ${dict.isListening ? 'is-live' : ''}`}
              onClick={handleMic} disabled={evaluating}
            >
              {evaluating ? <Loader2 size={34} className="spin" /> : (dict.isListening ? <Check size={36} /> : <Mic size={36} />)}
            </button>
            <div className="v2-mic-label">
              {evaluating ? '考官正在听你的回答并记录问题…' : (dict.isListening ? '正在听你回答 · 说完点打勾（可继续说几段）' : '点击麦克风开始回答')}
            </div>
            <button type="button" className="v2-link-btn" onClick={() => setShowKeyboard((s) => !s)}>打字辅助</button>
          </div>
        ) : (
          <div className="v2-turn-score-badge">
            <span>本题得分</span>
            <strong className={turnResult.turn_score >= 72 ? 'c-green' : (turnResult.turn_score >= 58 ? 'c-amber' : 'c-red')}>
              {turnResult.turn_score}
            </strong>
          </div>
        )}

        <div className="v2-answer-box">
          <div className="v2-answer-label"><span>我的回答</span></div>
          <div className="v2-transcript-box is-quiz">
            {turnResult
              ? <p>{history[history.length - 1]?.answer || '（本题无语音内容）'}</p>
              : <p>{`${spokenText} ${dict.partial} ${typedText}`.trim() || <span className="v2-muted">建议用「结论先行 → 具体行动 → 量化结果」的顺序作答……</span>}</p>}
          </div>
          {showKeyboard && !turnResult && (
            <textarea className="v2-textarea v2-mt" rows={3} value={typedText} onChange={(e) => setTypedText(e.target.value)} placeholder="补充文字内容…" />
          )}
        </div>
      </div>

      {!turnResult ? (
        <div className="v2-action-row">
          <button type="button" className="v2-btn v2-btn-primary v2-btn-lg" disabled={evaluating} onClick={submitTurn}>
            {evaluating ? <Loader2 size={19} className="spin" /> : <Sparkles size={19} />}
            {evaluating ? '考官正在生成点评与下一题（约 5~15 秒）…' : '回答完毕，听考官点评'}
          </button>
        </div>
      ) : (
        <div className={`v2-result-card ${turnResult.turn_score >= 58 ? 'is-pass' : 'is-wrong'}`}>
          <div className="v2-result-head">
            <Award size={28} />
            <div>
              <h3>考官点评（{turnResult.turn_score} 分）</h3>
              <p>{turnResult.comment}</p>
            </div>
          </div>
          {turnResult.strengths?.length > 0 && (
            <div className="v2-tag-line"><Check size={14} className="c-green" /> 亮点：{turnResult.strengths.join(' · ')}</div>
          )}
          {turnResult.risks?.length > 0 && (
            <div className="v2-tag-line"><AlertTriangle size={14} className="c-amber" /> 风险：{turnResult.risks.join(' · ')}</div>
          )}
          <div className="v2-dq-ref v2-mt"><b>参考答法：</b>{turnResult.reference_answer}</div>
          <div className="v2-action-row">
            {!turnResult.done && (
              <button type="button" className="v2-btn v2-btn-primary v2-btn-lg" onClick={nextTurn}>
                听下一道追问 <ArrowRight size={19} />
              </button>
            )}
            {turnResult.done && (
              <div className="v2-loading-bar"><Loader2 size={16} className="spin" /> 整场面试结束，正在为你整理终局体检报告…</div>
            )}
          </div>
        </div>
      )}
      {err && <div className="v2-error-bar"><AlertTriangle size={16} /> {err}</div>}
    </div>
  )
}
