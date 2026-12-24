import React, { useCallback, useEffect, useRef, useState } from 'react'
import {
  AlertTriangle, ArrowLeft, ArrowRight, BookOpen, BrainCircuit, Check, CheckCircle2,
  Flame, Headphones, Keyboard, Loader2, Mic, RotateCcw, Sparkles, Trophy, Volume2, X,
} from 'lucide-react'
import { api } from '../../lib/api'
import { useCoachDictation } from '../../lib/coachDictation'
import { extractFileText, speakTextSequential } from '../../lib/speech'

const QUIZ_TPLS = [
  { id: 'cs_kaoyan_20', badge: '考研复试', title: '计算机考研复试高频 20 问', desc: '操作系统 / 网络 / 数据库 / 计组，每题 4~6 个得分点', accent: 'orange' },
  { id: 'maogai_must', badge: '期末急救', title: '期末思政必背大题包', desc: '12 道闭卷简答高频题，按阅卷关键词判分', accent: 'rose' },
  { id: 'english_oral', badge: '英语口语', title: '四六级 & 考研英语问答', desc: '8 道英文高频题，听英文题、说英文答要点', accent: 'sage' },
]

function fmtLeft(sec) {
  return `${Math.max(0, Math.ceil(sec))}s`
}

export default function QuizArena({ initialTemplateId = '', initialMode = '', initialIds = [], onExit }) {
  const [step, setStep] = useState('setup') // setup | playing | summary
  const [text, setText] = useState('')
  const [title, setTitle] = useState('')
  const [useLlm, setUseLlm] = useState(true)
  const [deckTitle, setDeckTitle] = useState('')
  const [deckId, setDeckId] = useState('')
  const [queue, setQueue] = useState([])
  const [qIndex, setQIndex] = useState(0)
  const [progress, setProgress] = useState({ total: 0, mastered: 0, unstable: 0, untouched: 0 })
  const [streak, setStreak] = useState(0)
  const [bestStreak, setBestStreak] = useState(0)

  // 单题作答状态
  const [phase, setPhase] = useState('answering') // answering | retry | result
  const [attempt, setAttempt] = useState(1)
  const [hintUsed, setHintUsed] = useState(false)
  const [spokenText, setSpokenText] = useState('')
  const [typedText, setTypedText] = useState('')
  const [showKeyboard, setShowKeyboard] = useState(false)
  const [previewHits, setPreviewHits] = useState([])
  const [result, setResult] = useState(null)
  const [retryLeftS, setRetryLeftS] = useState(15)
  const [roundStats, setRoundStats] = useState({ passed: 0, wrong: 0, wrongIds: [] })

  const [loading, setLoading] = useState(false)
  const [loadingLabel, setLoadingLabel] = useState('')
  const [evaluating, setEvaluating] = useState(false)
  const [autoRead, setAutoRead] = useState(true)
  const [speaking, setSpeaking] = useState(false)
  const [readingSkeleton, setReadingSkeleton] = useState(false)
  const [err, setErr] = useState('')

  const baseAnswerRef = useRef('')
  const ttsHandleRef = useRef(null)
  const readEpochRef = useRef(0)
  const dict = useCoachDictation()

  const current = queue[qIndex] || null

  const stopSpeech = useCallback(() => {
    readEpochRef.current += 1
    if (ttsHandleRef.current) {
      try { ttsHandleRef.current.stop() } catch (e) { /* ignore */ }
      ttsHandleRef.current = null
    }
    setSpeaking(false)
    setReadingSkeleton(false)
  }, [])

  const closeMicQuiet = useCallback(() => {
    dict.cancelCurrent()
    dict.setSending(false)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [dict.cancelCurrent, dict.setSending])

  // 考官语音读题：读题期间强制不向后端发送麦克风音频（物理防自激），读完后自动开始收音
  const readQuestionThenListen = useCallback(async (q, autoListen = true) => {
    stopSpeech()
    const myEpoch = readEpochRef.current
    closeMicQuiet()
    if (!q || !autoRead) return
    const handle = await speakTextSequential(q.question, { voice: 'xiaoya', onState: setSpeaking })
    if (myEpoch !== readEpochRef.current) { handle.stop(); return }
    ttsHandleRef.current = handle
    await handle.done
    if (myEpoch !== readEpochRef.current) return
    ttsHandleRef.current = null
    if (!autoListen) return
    try {
      await dict.beginPush(q.lang === 'en' ? 'en' : 'zh')
    } catch (e) {
      // 自动开麦被浏览器策略拦截时静默降级，用户可以手动点击麦克风
    }
  }, [autoRead, closeMicQuiet, dict, stopSpeech])

  // 组件卸载清理
  useEffect(() => {
    return () => {
      stopSpeech()
      dict.close()
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  const beginQueue = useCallback((items, opts = {}) => {
    stopSpeech()
    dict.cancelCurrent()
    setQueue(items)
    setDeckTitle(opts.title || '我的大题题库')
    setDeckId(opts.deckId || (items[0] && items[0].deck_id) || '')
    setQIndex(0)
    setStreak(0)
    setBestStreak(0)
    setRoundStats({ passed: 0, wrong: 0, wrongIds: [] })
    setPhase('answering')
    setAttempt(1)
    setHintUsed(false)
    setSpokenText('')
    setTypedText('')
    setResult(null)
    setPreviewHits([])
    baseAnswerRef.current = ''
    if (opts.progress) setProgress(opts.progress)
    else setProgress({ total: items.length, mastered: 0, unstable: items.length, untouched: items.length })
    setStep('playing')
  }, [dict, stopSpeech])

  // 当 step/题目变化时重置单题状态并朗读题干
  useEffect(() => {
    if (step !== 'playing' || !queue[qIndex]) return undefined
    setPhase('answering')
    setAttempt(1)
    setHintUsed(false)
    setSpokenText('')
    setTypedText('')
    setPreviewHits([])
    setResult(null)
    setRetryLeftS(15)
    baseAnswerRef.current = ''
    readQuestionThenListen(queue[qIndex], true)
    return () => { stopSpeech() }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [step, qIndex, queue])

  // 作答过程中实时命中得分点预览（只显示已命中，绝不暴露漏点）
  useEffect(() => {
    if (step !== 'playing' || phase !== 'answering' || !current || !current.item_id) return undefined
    const full = `${spokenText} ${dict.partial} ${typedText}`.trim()
    if (full.length < 4) return undefined
    const timer = window.setTimeout(() => {
      api.coachQuizPreview(current.item_id, full)
        .then((r) => setPreviewHits(r.hit_points || []))
        .catch(() => {})
    }, 900)
    return () => window.clearTimeout(timer)
  }, [dict.partial, typedText, spokenText, phase, step, current])

  const startTemplate = async (templateId) => {
    setLoading(true)
    setErr('')
    setLoadingLabel('正在装入题库…')
    try {
      const res = await api.coachQuizDeck({ template_id: templateId, use_llm: false })
      beginQueue(res.items, { title: res.title, deckId: res.deck_id, progress: res.progress })
    } catch (e) {
      setErr(e.message || '题库加载失败')
    } finally {
      setLoading(false)
      setLoadingLabel('')
    }
  }

  const startCustom = async () => {
    if (text.trim().length < 15) {
      setErr('请至少粘贴 15 个字以上的复习重点或题目清单（或直接点击上方现成题库）')
      return
    }
    setLoading(true)
    setErr('')
    setLoadingLabel(useLlm ? '本地 Qwen 正在拆 4~6 个阅卷得分点（约 5~20 秒）…' : '正在按规则拆得分点…')
    try {
      const res = await api.coachQuizDeck({ text, title, use_llm: useLlm })
      beginQueue(res.items, { title: res.title, deckId: res.deck_id, progress: res.progress })
    } catch (e) {
      setErr(e.message || '生成题库失败')
    } finally {
      setLoading(false)
      setLoadingLabel('')
    }
  }

  const handleFile = async (e) => {
    const file = e.target.files && e.target.files[0]
    if (!file) return
    try {
      const t = await extractFileText(file)
      setText(t)
      if (!title) setTitle(file.name.replace(/\.[^.]+$/, ''))
    } catch (err2) {
      setErr(err2.message || '文件解析失败')
    } finally {
      e.target.value = ''
    }
  }

  // 外部参数直达：一键模板 / 今日记忆债 / 错题本
  useEffect(() => {
    if (initialTemplateId) {
      startTemplate(initialTemplateId)
    } else if (initialMode === 'debt' || initialMode === 'wrong') {
      (async () => {
        setLoading(true)
        setLoadingLabel('正在拉取到期记忆债与错题…')
        try {
          let ids = initialIds || []
          if (!ids.length) {
            if (initialMode === 'debt') {
              const d = await api.coachMemoryDebt()
              ids = (d.due_item_ids && d.due_item_ids.length) ? d.due_item_ids : (d.wrong_item_ids || [])
            } else {
              const w = await api.coachWrongBook()
              ids = (w.items || []).map((x) => x.item_id)
            }
          }
          if (ids.length) {
            const res = await api.coachQuizItems({ ids })
            if (res.items && res.items.length) {
              beginQueue(res.items, { title: initialMode === 'debt' ? '今日记忆债 · 清债专场' : '错题本 · 硬骨头清零' })
              return
            }
          }
          setErr('当前没有待清理的到期题目，可以先选一套题库开练！')
        } catch (e) {
          setErr(e.message || '加载失败')
        } finally {
          setLoading(false)
          setLoadingLabel('')
        }
      })()
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [initialTemplateId, initialMode])

  // 15 秒提示倒计时：开口说话（有声音或 partial 增长）自动暂停，停下超过片刻继续走；归零自动亮骨架进错题本
  useEffect(() => {
    if (phase !== 'retry') return undefined
    const timer = window.setInterval(() => {
      const isVoicing = dict.isListening && (dict.level > 0.06 || dict.curPauseS < 0.3)
      if (isVoicing) return
      setRetryLeftS((prev) => {
        if (prev <= 1) {
          window.clearInterval(timer)
          return 0
        }
        return prev - 1
      })
    }, 1000)
    return () => window.clearInterval(timer)
  }, [phase, dict.isListening, dict.level, dict.curPauseS])

  // 倒计时归零触发骨架兜底（独立 effect 避免在 setState updater 内发请求）
  useEffect(() => {
    if (phase === 'retry' && retryLeftS === 0 && !evaluating && current) {
      submitFinal(true, baseAnswerRef.current)
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [retryLeftS, phase])

  const handleToggleMic = async () => {
    if (dict.isListening) {
      setLoadingLabel('')
      const out = await dict.endPush()
      const t = (out.text || '').trim()
      setSpokenText((prev) => (prev ? `${prev} ${t}` : t).trim())
      return
    }
    try {
      await dict.beginPush(current && current.lang === 'en' ? 'en' : 'zh')
    } catch (e) {
      setErr(e.message || '麦克风打开失败')
    }
  }

  const submitCurrent = async (giveUp = false) => {
    let combined = ''
    if (phase === 'retry') {
      const extra = `${spokenText} ${dict.partial} ${typedText}`.trim()
      combined = `${baseAnswerRef.current} ${extra}`.trim()
    } else {
      combined = `${spokenText} ${dict.partial} ${typedText}`.trim()
    }
    await submitFinal(giveUp, combined)
  }

  const submitFinal = async (giveUp, combinedText) => {
    if (evaluating || !current) return
    stopSpeech()
    if (dict.isListening) {
      try {
        const out = await dict.endPush()
        if (out.text) combinedText = `${combinedText} ${out.text}`.trim()
      } catch (e) { /* ignore */ }
    }
    setEvaluating(true)
    setErr('')
    try {
      const nextAttempt = phase === 'retry' ? 2 : attempt
      const res = await api.coachQuizEvaluate({
        deck_id: deckId,
        item_index: current.index ?? qIndex,
        item_id: current.item_id,
        answer_text: combinedText || '',
        attempt: nextAttempt,
        hint_used: hintUsed || phase === 'retry',
        give_up: !!giveUp,
      })
      if (res.progress) setProgress(res.progress)
      if (res.status === 'retry') {
        // 只给钩子，不给骨架；保存前段答案供合并
        baseAnswerRef.current = combinedText
        setAttempt(2)
        setHintUsed(true)
        setPhase('retry')
        setRetryLeftS(15)
        setSpokenText('')
        setTypedText('')
        setResult(res)
        // 语音轻轻读一下钩子词
        if (res.hook) {
          const h = await speakTextSequential(res.hook, { voice: 'xiaoya' })
          ttsHandleRef.current = h
          await h.done
        }
      } else {
        setPhase('result')
        setResult(res)
        setSpokenText(combinedText)
        if (res.status === 'passed') {
          const nextStreak = (hintUsed || phase === 'retry') ? 0 : streak + 1
          setStreak(nextStreak)
          setBestStreak((b) => Math.max(b, nextStreak))
          setRoundStats((s) => ({ ...s, passed: s.passed + 1 }))
        } else {
          setStreak(0)
          setRoundStats((s) => ({
            ...s,
            wrong: s.wrong + 1,
            wrongIds: s.wrongIds.includes(current.item_id) ? s.wrongIds : [...s.wrongIds, current.item_id],
          }))
          // 进错题本：自动把标准骨架念一遍加深记忆（把箭头换成停顿）
          if (autoRead && res.skeleton) {
            const readText = res.skeleton.replace(/→/g, '，')
            const h = await speakTextSequential(readText, { voice: 'xiaoya', onState: setReadingSkeleton })
            ttsHandleRef.current = h
            await h.done
            ttsHandleRef.current = null
          }
        }
      }
    } catch (e) {
      setErr(e.message || '判分失败，请重试')
    } finally {
      setEvaluating(false)
    }
  }

  const nextQuestion = () => {
    stopSpeech()
    dict.cancelCurrent()
    if (qIndex + 1 >= queue.length) {
      setStep('summary')
      return
    }
    setQIndex((i) => i + 1)
  }

  const retryWrongNow = async () => {
    const ids = roundStats.wrongIds
    if (!ids.length) return
    setLoading(true)
    try {
      const r = await api.coachQuizItems({ ids })
      beginQueue(r.items || [], { title: `${deckTitle} · 错题重考` })
    } catch (e) {
      setErr(e.message || '错题重考加载失败')
    } finally {
      setLoading(false)
    }
  }

  // ------------------------------------------------------------------ 渲染
  if (step === 'setup') {
    return (
      <div className="v2-setup">
        <div className="v2-scene-intro">
          <span className="v2-kicker">合书考官 · 像刷单词一样背专业课大题</span>
          <h2>看哪句都熟，合上书一句也说不出来？</h2>
          <p className="v2-lead">
            系统自动把重点拆成 4~6 个得分点。耳机念题、你开口答，按意思给分不死抠字。漏了只递一个 2~4 字的「钩子词」，15 秒还想不起来才给标准骨架并进错题本，自动按 1 / 3 / 7 天排复习。
          </p>
        </div>

        <div className="v2-tpl-grid">
          {QUIZ_TPLS.map((t) => (
            <div key={t.id} className={`v2-tpl-card accent-${t.accent}`}>
              <span className="v2-chip">{t.badge}</span>
              <h3>{t.title}</h3>
              <p>{t.desc}</p>
              <button type="button" className="v2-btn v2-btn-primary" disabled={loading} onClick={() => startTemplate(t.id)}>
                {loading && loadingLabel.includes('装入') ? <Loader2 size={16} className="spin" /> : <Sparkles size={16} />}
                一键开练，不用自己找题
              </button>
            </div>
          ))}
        </div>

        <div className="v2-paste-card">
          <div className="v2-paste-head">
            <h3>或者，粘贴老师划的期末重点</h3>
            <label className="v2-btn v2-btn-sm v2-btn-outline v2-file-btn">
              <BookOpen size={15} /> 上传文件（.txt / .docx）
              <input type="file" accept=".txt,.md,.docx" onChange={handleFile} hidden />
            </label>
          </div>
          <textarea
            className="v2-textarea"
            rows={7}
            value={text}
            onChange={(e) => setText(e.target.value)}
            placeholder={'支持两种格式：\n1）带题号和答案（最准）：\n1. 简述死锁产生的四个必要条件\n答：互斥、占有并等待、不可剥夺、循环等待……\n2. 进程和线程的区别？\n答：……\n\n也可以直接粘贴老师课件里的一段重点文字，系统会自动转成合书自测题。'}
          />
          <div className="v2-paste-options">
            <input
              type="text" className="v2-input" placeholder="题库名字（可选，例如：计组第 3 章）"
              value={title} onChange={(e) => setTitle(e.target.value)}
            />
            <label className="v2-check-line">
              <input type="checkbox" checked={useLlm} onChange={(e) => setUseLlm(e.target.checked)} />
              用本地 Qwen 精拆 4~6 个得分点（关闭则 0.2 秒规则拆点）
            </label>
          </div>
          {err && <div className="v2-error-bar"><AlertTriangle size={16} /> {err}</div>}
          {loading && loadingLabel && <div className="v2-loading-bar"><Loader2 size={16} className="spin" /> {loadingLabel}</div>}
          <div className="v2-action-row">
            <button type="button" className="v2-btn v2-btn-primary v2-btn-lg" disabled={loading} onClick={startCustom}>
              <Mic size={20} /> 生成题库，开始合书闯关
            </button>
            {onExit && <button type="button" className="v2-btn v2-btn-ghost" onClick={onExit}><ArrowLeft size={16} /> 返回</button>}
          </div>
        </div>

        <div className="v2-why-strip-3">
          <div><BrainCircuit size={20} /><b>只递钩子，不替你想</b><span>认知科学里的「提取练习效应」：自己想起来一次，胜过看十遍。</span></div>
          <div><Volume2 size={20} /><b>防依赖机制</b><span>靠提示才答对不算稳过，12 小时后还会抽查你独立能不能说。</span></div>
          <div><Trophy size={20} /><b>数据只存本机</b><span>掌握度、错题本全部记在你电脑本地 training.db，隐私不上云。</span></div>
        </div>
      </div>
    )
  }

  if (step === 'summary') {
    const answeredTotal = roundStats.passed + roundStats.wrong
    const accuracy = answeredTotal ? Math.round((roundStats.passed / answeredTotal) * 100) : 0
    return (
      <div className="v2-summary">
        <div className="v2-summary-hero">
          <Trophy size={40} />
          <h2>{roundStats.wrong === 0 ? '一套全稳过！这就是合书自由。' : '练完了，错题已经替你排进复习表。'}</h2>
          <p>{deckTitle}</p>
          <div className="v2-summary-kpis">
            <div><b>{answeredTotal}</b><span>本轮作答</span></div>
            <div><b>{roundStats.passed}</b><span>本轮拿下</span></div>
            <div><b>{roundStats.wrong}</b><span>卡壳进错题本</span></div>
            <div><b>{bestStreak}</b><span>最高连对 Streak</span></div>
            <div><b>{accuracy}%</b><span>本轮稳过率</span></div>
          </div>
        </div>

        <div className="v2-progress-card">
          <div className="v2-progress-head">
            <b>题库整体掌握进度</b>
            <span>共 {progress.total} 道：已稳过 {progress.mastered} 道 · 卡壳/待巩固 {progress.unstable} 道 · 未测 {progress.untouched} 道</span>
          </div>
          <div className="v2-progress-bar">
            <i className="is-green" style={{ width: `${progress.total ? (progress.mastered / progress.total) * 100 : 0}%` }} />
            <i className="is-amber" style={{ width: `${progress.total ? (progress.unstable / progress.total) * 100 : 0}%` }} />
          </div>
        </div>

        <div className="v2-action-row">
          {roundStats.wrongIds.length > 0 && (
            <button type="button" className="v2-btn v2-btn-primary v2-btn-lg" disabled={loading} onClick={retryWrongNow}>
              <RotateCcw size={18} /> 立即重考本轮卡壳题（{roundStats.wrongIds.length} 道）
            </button>
          )}
          <button type="button" className="v2-btn v2-btn-outline" onClick={() => { setStep('setup'); stopSpeech(); dict.close() }}>
            <BookOpen size={16} /> 换个题库 / 粘贴新重点
          </button>
        </div>
      </div>
    )
  }

  // playing
  const liveAnswer = phase === 'retry'
    ? `${baseAnswerRef.current} ${spokenText} ${dict.partial} ${typedText}`.trim()
    : `${spokenText} ${dict.partial} ${typedText}`.trim()

  return (
    <div className="v2-quiz-live">
      <div className="v2-live-topbar">
        <div className="v2-live-title">
          <BookOpen size={18} />
          <b>{deckTitle}</b>
        </div>
        <div className="v2-progress-text">
          第 {qIndex + 1}/{queue.length} 题
        </div>
        <div className={`v2-streak-pill ${streak >= 2 ? 'is-hot' : ''}`}>
          <Flame size={16} /> 连对 {streak}
        </div>
        <label className="v2-auto-read">
          <input type="checkbox" checked={autoRead} onChange={(e) => { setAutoRead(e.target.checked); if (!e.target.checked) stopSpeech() }} />
          自动语音念题
        </label>
        <button type="button" className="v2-btn v2-btn-sm v2-btn-ghost" onClick={() => { stopSpeech(); dict.cancelCurrent(); setStep('setup') }}>
          退出本轮
        </button>
      </div>

      <div className="v2-bank-progress-line">
        <span>全题库进度（{progress.total} 道）：已稳过 <b className="c-green">{progress.mastered}</b> 道 · 卡壳/待巩固 <b className="c-amber">{progress.unstable}</b> 道 · 未测 <b>{progress.untouched}</b> 道</span>
      </div>

      <div className="v2-question-card">
        <div className="v2-q-meta">
          <span className="v2-q-badge">第 {qIndex + 1} 题</span>
          <button type="button" className="v2-link-btn" onClick={() => readQuestionThenListen(current, false)}>
            {speaking ? <Loader2 size={14} className="spin" /> : <Volume2 size={15} />} {speaking ? '正在读题…' : '考官读题'}
          </button>
        </div>
        <h2 className="v2-question-text">{current?.question}</h2>
        <p className="v2-q-tip">共 {current?.points?.length || 0} 个得分点 · 按意思给分，不要求和原句一字不差</p>
      </div>

      {/* 作答区 */}
      <div className="v2-answer-stage">
        <div className="v2-mic-panel">
          {phase !== 'result' && (
            <>
              <button
                type="button"
                className={`v2-mic-circle ${dict.isListening ? 'is-live' : ''}`}
                onClick={handleToggleMic}
                disabled={evaluating}
                aria-label={dict.isListening ? '答完了' : '开始作答'}
              >
                {evaluating ? <Loader2 size={34} className="spin" /> : (dict.isListening ? <Check size={36} /> : <Mic size={36} />)}
              </button>
              <div className="v2-mic-label">
                {evaluating ? '考官正在按得分点评卷…' : (dict.isListening ? '正在听你回答 · 说完点上方打勾交卷' : (phase === 'retry' ? '点击麦克风，把想起来的部分接着说' : '点击麦克风，开始口述作答'))}
              </div>
              <div className="v2-sound-wave">
                {[0.4, 0.8, 1, 0.7, 0.5, 0.9, 0.6].map((k, i) => (
                  <i key={i} style={{ height: `${dict.isListening ? Math.max(6, Math.min(34, dict.level * 110 * k)) : 6}px` }} />
                ))}
              </div>
            </>
          )}
          <button type="button" className="v2-link-btn" onClick={() => setShowKeyboard((s) => !s)}>
            <Keyboard size={14} /> {showKeyboard ? '收起键盘输入' : '不方便说话？键盘作答'}
          </button>
        </div>

        <div className="v2-answer-box">
          <div className="v2-answer-label">
            <span>你的口述转写{phase === 'retry' ? '（首次作答已自动合并，可继续补充）' : ''}</span>
            {previewHits.length > 0 && <span className="c-green">已命中 {previewHits.length} 个得分点</span>}
          </div>
          <div className="v2-transcript-box is-quiz">
            {phase !== 'result' ? (
              <p>
                {liveAnswer || <span className="v2-muted">开口说出你能想到的关键词和解释……</span>}
              </p>
            ) : (
              <p>{result?.status === 'passed' ? `你的作答：${liveAnswer}` : `你的作答：${liveAnswer || '（未作答）'}`}</p>
            )}
          </div>
          {previewHits.length > 0 && phase !== 'result' && (
            <div className="v2-hit-chips">
              {previewHits.map((h) => <span key={h} className="v2-chip v2-chip-green"><Check size={12} /> {h}</span>)}
            </div>
          )}
          {showKeyboard && phase !== 'result' && (
            <textarea
              className="v2-textarea v2-mt" rows={3} value={typedText}
              onChange={(e) => setTypedText(e.target.value)} placeholder="在这里补充你刚才没说完的要点……"
            />
          )}
        </div>
      </div>

      {err && <div className="v2-error-bar"><AlertTriangle size={16} /> {err}</div>}

      {/* 状态动作区 */}
      {phase === 'answering' && (
        <div className="v2-action-row">
          <button type="button" className="v2-btn v2-btn-primary v2-btn-lg" disabled={evaluating} onClick={() => submitCurrent(false)}>
            <CheckCircle2 size={19} /> 答完了，交卷判分
          </button>
          <button type="button" className="v2-btn v2-btn-outline" disabled={evaluating} onClick={() => submitCurrent(true)}>
            完全想不起来，直接看骨架
          </button>
        </div>
      )}

      {phase === 'retry' && result && (
        <div className="v2-hook-card">
          <div className="v2-hook-head">
            <div>
              <span className="v2-hook-kicker">防依赖提示 · 只给你一个词</span>
              <p>{result.feedback}</p>
            </div>
            <div className={`v2-countdown-pill ${retryLeftS <= 5 ? 'is-urgent' : ''}`}>
              {fmtLeft(retryLeftS)}
              <small>想不起自动给骨架</small>
            </div>
          </div>
          <div className="v2-hook-word-wrap">
            <span>钩子词</span>
            <strong>{result.hook}</strong>
          </div>
          <div className="v2-countdown-bar">
            <i style={{ width: `${(retryLeftS / 15) * 100}%` }} />
          </div>
          <div className="v2-action-row">
            <button type="button" className="v2-btn v2-btn-primary" disabled={evaluating} onClick={() => submitCurrent(false)}>
              <Sparkles size={17} /> 我想起来了，补充后交卷
            </button>
            <button type="button" className="v2-btn v2-btn-outline" disabled={evaluating} onClick={() => submitCurrent(true)}>
              还是想不起来（进错题本）
            </button>
          </div>
          <small className="v2-muted-line">提示：你现在开口说话补充时，倒计时不会偷偷跑掉；只有卡住不说话时才倒计时。</small>
        </div>
      )}

      {phase === 'result' && result && (
        <div className={`v2-result-card ${result.status === 'passed' ? 'is-pass' : 'is-wrong'}`}>
          <div className="v2-result-head">
            {result.status === 'passed' ? <CheckCircle2 size={28} /> : <X size={28} />}
            <div>
              <h3>{result.status === 'passed' ? `过关！本题 ${result.score} 分` : '这题先记骨架，已放进错题本'}</h3>
              <p>{result.feedback}</p>
            </div>
          </div>

          {result.hit_points && result.hit_points.length > 0 && (
            <div className="v2-mb-12">
              <small className="v2-muted-line">你说到的得分点（{result.hit_count}/{result.total_points}）：</small>
              <div className="v2-hit-chips">
                {result.hit_points.map((h) => <span key={h} className="v2-chip v2-chip-green"><Check size={12} /> {h}</span>)}
              </div>
            </div>
          )}

          {result.status === 'wrong' && result.skeleton && (
            <div className="v2-skeleton-box">
              <div className="v2-skeleton-head">
                <span>标准骨架（先把这条线记住）</span>
                <button
                  type="button" className="v2-btn v2-btn-sm v2-btn-outline"
                  onClick={async () => {
                    const h = await speakTextSequential(result.skeleton.replace(/→/g, '，'), { voice: 'xiaoya', onState: setReadingSkeleton })
                    ttsHandleRef.current = h
                  }}
                >
                  <Volume2 size={14} /> {readingSkeleton ? '播放中…' : '念给我听'}
                </button>
              </div>
              <div className="v2-skeleton-text">{result.skeleton}</div>
            </div>
          )}

          {result.memory && (
            <div className="v2-memory-chip">
              <BrainCircuit size={16} />
              <span>
                记忆档案：掌握度 <b>{Math.round(result.memory.mastery)}%</b> · 下次复习：<b>{result.memory.next_review_label}</b>
                {result.status === 'passed' && result.memory.status === 'learning' ? '（靠提示过关，还不算彻底稳）' : ''}
              </span>
            </div>
          )}

          <div className="v2-action-row">
            <button type="button" className="v2-btn v2-btn-primary v2-btn-lg" onClick={nextQuestion}>
              {qIndex + 1 >= queue.length ? '查看本轮成绩单' : '下一题'} <ArrowRight size={19} />
            </button>
          </div>
        </div>
      )}
    </div>
  )
}
