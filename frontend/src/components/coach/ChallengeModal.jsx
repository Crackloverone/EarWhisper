import React, { useCallback, useEffect, useRef, useState } from 'react'
import {
  AlertTriangle, ArrowRight, Check, Copy, Download, Loader2, Mic, RefreshCw,
  Share2, Sparkles, Square, Trophy, Volume2, X,
} from 'lucide-react'
import { api } from '../../lib/api'
import { useAuth } from '../../lib/auth'
import { useCoachDictation } from '../../lib/coachDictation'
import { countUnits } from '../../lib/speech'
import { downloadDataUrl, copyTextToClipboard } from '../../lib/speech'
import { renderChallengePosterDataUrl } from '../../lib/poster'

const FALLBACK_TOPICS = [
  '你怎么看大学生用 AI 写作业？',
  '如果明天有一场完全没准备的比赛，你会怎么安排今天剩下的 24 小时？',
  '用一分钟说服面试官录用你，最大的理由是什么？',
  '你觉得大学里最值得花时间练的一项非专业技能是什么？',
  '线上学习和去教室线下学习，你更支持哪一种？',
  '如果让你给大一刚入学的自己提一个最真诚的建议，你会说什么？',
]

const SAMPLE_PASSAGE =
  '很多人觉得，厉害的人上台从来不紧张。其实恰恰相反，真正会演讲的人只是比你多准备了一步。他们不是把稿子背得一字不差，而是记住了故事的骨架。当你知道下一段要抛出一个例子、再给出自己的结论时，中间用什么词去连接，完全可以交给当下的自己。脱稿不是背得越死越好，而是手里有地图，心里有方向。'

export default function ChallengeModal({ onClose, onShortcut }) {
  const { user, openAuth } = useAuth()
  const [wantSaveAfterLogin, setWantSaveAfterLogin] = useState(false)
  const [savedLocal, setSavedLocal] = useState(false)
  const [saveErr, setSaveErr] = useState('')
  const [topics, setTopics] = useState(FALLBACK_TOPICS)
  const [topicIdx, setTopicIdx] = useState(() => Math.floor(Math.random() * 6))
  const [mode, setMode] = useState('free') // free 即兴话题 | script 跟稿流利度
  const [phase, setPhase] = useState('intro') // intro | live | result
  const [leftS, setLeftS] = useState(60)
  const [elapsedS, setElapsedS] = useState(0)
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState('')
  const [result, setResult] = useState(null)
  const [posterUrl, setPosterUrl] = useState('')
  const [copied, setCopied] = useState(false)
  const startRef = useRef(0)
  const finishingRef = useRef(false)
  const dict = useCoachDictation()

  useEffect(() => {
    api.coachChallengeTopics()
      .then((r) => { if (r && Array.isArray(r.topics) && r.topics.length) setTopics(r.topics) })
      .catch(() => {})
    return () => dict.close()
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  const topic = mode === 'script' ? '跟稿流利度挑战：朗读这段关于“脱稿”的短段落' : topics[topicIdx % topics.length]
  const refText = mode === 'script' ? SAMPLE_PASSAGE : ''

  const finish = useCallback(async () => {
    if (finishingRef.current) return
    finishingRef.current = true
    setBusy(true)
    setErr('')
    try {
      const st = await dict.stopContinuous()
      const stats = dict.getStats()
      const dur = Math.max(1, st.duration_s || (Date.now() - startRef.current) / 1000)
      const res = await api.coachChallengeEvaluate({
        topic: mode === 'script' ? '跟稿流利度挑战' : topic,
        transcript: st.transcript || '',
        duration_s: dur,
        max_pause_s: stats.maxPauseS,
        pause_count: stats.pauseCount,
        ref_text: refText,
      })
      setResult(res)
      try {
        setPosterUrl(renderChallengePosterDataUrl(res, window.location.origin))
      } catch (e) { setPosterUrl('') }
      dict.close()
      setPhase('result')
    } catch (e) {
      setErr(e.message || '生成体检卡失败，请重试')
    } finally {
      setBusy(false)
      finishingRef.current = false
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [dict, mode, topic, refText])

  useEffect(() => {
    if (!user || !wantSaveAfterLogin || !result) return
    let cancelled = false
    api.coachChallengeSave({ topic, result })
      .then(() => { if (!cancelled) { setWantSaveAfterLogin(false); setSavedLocal(true); setSaveErr('') } })
      .catch((e) => { if (!cancelled) { setWantSaveAfterLogin(false); setSaveErr(e.message || '保存失败') } })
    return () => { cancelled = true }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [user, wantSaveAfterLogin])

  const savedToBoard = !!user || savedLocal
  const pauseNum = Number(result?.max_pause_s || 0)
  const fillerNum = Number(result?.filler_count || 0)
  const cpmNum = Number(result?.cpm || 0)
  const recommendClinic = fillerNum >= 4 || cpmNum > 255 || (cpmNum > 0 && cpmNum < 150)

  const goShortcut = (target) => {
    if (onShortcut) {
      onShortcut(target)
    } else {
      window.location.hash = target ? `#/studio?tool=${encodeURIComponent(target)}` : '#/studio'
    }
  }

  useEffect(() => {
    if (phase !== 'live') return undefined
    const t = window.setInterval(() => {
      const sec = (Date.now() - startRef.current) / 1000
      setElapsedS(sec)
      const remain = Math.max(0, Math.ceil(60 - sec))
      setLeftS(remain)
      if (sec >= 60) {
        window.clearInterval(t)
        finish()
      }
    }, 250)
    return () => window.clearInterval(t)
  }, [phase, finish])

  const startChallenge = async () => {
    setErr('')
    setResult(null)
    setSavedLocal(false)
    setWantSaveAfterLogin(false)
    setSaveErr('')
    setPosterUrl('')
    finishingRef.current = false
    try {
      startRef.current = Date.now()
      setLeftS(60)
      setElapsedS(0)
      await dict.startContinuous('zh')
      setPhase('live')
    } catch (e) {
      setErr(e.message || '无法打开麦克风，请检查权限')
    }
  }

  const liveText = [...(dict.segments || []).map((s) => s.text), dict.partial].join('')
  const liveUnits = countUnits(liveText)
  const liveCpm = elapsedS >= 4 ? Math.round(liveUnits / (elapsedS / 60)) : 0
  const ringRatio = Math.max(0, Math.min(1, leftS / 60))
  const circumference = 2 * Math.PI * 118

  const handleCopy = async () => {
    if (!result) return
    const ok = await copyTextToClipboard(`${result.share_text}\n${window.location.origin}`)
    if (ok) {
      setCopied(true)
      window.setTimeout(() => setCopied(false), 2600)
    }
  }

  return (
    <div className="v2-modal-overlay" onMouseDown={(e) => { if (e.target === e.currentTarget) onClose() }}>
      <div className="v2-modal v2-challenge-modal" role="dialog" aria-label="60 秒口才挑战">
        <header className="v2-modal-head">
          <div className="v2-modal-brand">
            <span className="v2-dot-live" />
            <b>60 秒口才挑战</b>
            <span className="v2-tag-soft">不传稿 · 不登录 · 纯本地评测</span>
          </div>
          <button type="button" className="icon-btn" onClick={onClose} aria-label="关闭挑战">
            <X size={20} />
          </button>
        </header>

        {phase === 'intro' && (
          <div className="v2-ch-intro">
            <span className="v2-kicker">60 秒，测出你上台的真实状态</span>
            <h2>不用传稿，开口就测。</h2>
            <p className="v2-lead">
              给你一个话题，直接说 60 秒。结束后立刻生成你的「口才体检卡」：语速、最长卡壳、口头禅次数、逻辑丰富度，外加一句毫不留情的锐评。
            </p>

            <div className="v2-mode-tabs">
              <button type="button" className={mode === 'free' ? 'is-on' : ''} onClick={() => setMode('free')}>
                即兴话题挑战（不传稿）
              </button>
              <button type="button" className={mode === 'script' ? 'is-on' : ''} onClick={() => setMode('script')}>
                跟稿朗读挑战（给段短稿）
              </button>
            </div>

            <div className="v2-topic-card">
              <div className="v2-topic-top">
                <span>{mode === 'script' ? '朗读材料' : `今日抽题 · 第 ${(topicIdx % topics.length) + 1} 题`}</span>
                <button type="button" className="v2-link-btn" onClick={() => setTopicIdx((i) => (i + 1) % topics.length)}>
                  <RefreshCw size={14} /> 换一题
                </button>
              </div>
              {mode === 'free' ? (
                <h3 className="v2-topic-q">{topic}</h3>
              ) : (
                <p className="v2-passage">{SAMPLE_PASSAGE}</p>
              )}
              <div className="v2-hints-row">
                <span><b>① 观点</b> 一句话亮明态度</span>
                <span><b>② 理由 / 例子</b> 讲一个身边事或数据</span>
                <span><b>③ 收尾</b> 用「总之」收束观点</span>
              </div>
            </div>

            {err && <div className="v2-error-bar"><AlertTriangle size={16} /> {err}</div>}

            <div className="v2-big-mic-wrap">
              <button type="button" className="v2-big-mic-btn" onClick={startChallenge} disabled={busy}>
                <Mic size={34} />
                <span>{busy ? '正在打开麦克风…' : '点击麦克风，开始说 60 秒'}</span>
              </button>
              <small>浏览器会请求麦克风权限，请允许；数据不会上传到任何外部服务器。</small>
            </div>
          </div>
        )}

        {phase === 'live' && (
          <div className="v2-ch-live">
            <div className="v2-ch-timer-row">
              <div className="v2-ring-wrap">
                <svg width="260" height="260" viewBox="0 0 260 260">
                  <circle cx="130" cy="130" r="118" fill="none" stroke="#ede4d8" strokeWidth="16" />
                  <circle
                    cx="130" cy="130" r="118" fill="none"
                    stroke={leftS <= 10 ? '#c8502c' : '#2f7d54'} strokeWidth="16" strokeLinecap="round"
                    strokeDasharray={circumference} strokeDashoffset={circumference * (1 - ringRatio)}
                    transform="rotate(-90 130 130)"
                  />
                </svg>
                <div className="v2-ring-center">
                  <strong>{leftS}</strong>
                  <span>剩余秒数</span>
                </div>
              </div>
              <div className="v2-live-stats">
                <span className="v2-live-pill is-rec"><i /> 正在录音识别</span>
                <h3>{mode === 'script' ? '照着屏幕自然朗读即可' : topic}</h3>
                {mode === 'script' && <p className="v2-live-script">{SAMPLE_PASSAGE}</p>}
                <div className="v2-live-kpis">
                  <div><b>{liveUnits}</b><span>已说字数</span></div>
                  <div><b>{liveCpm}</b><span>实时字/分</span></div>
                  <div><b>{dict.maxPauseS.toFixed(1)}s</b><span>最长停顿</span></div>
                </div>
                {dict.curPauseS >= 3.5 && (
                  <div className="v2-warn-soft">停了一会儿了，试着用「换个角度说」把话接下去！</div>
                )}
              </div>
            </div>

            <div className="v2-transcript-box">
              {liveText ? (
                <p><span>{dict.segments.map((s) => s.text).join('')}</span><em>{dict.partial}</em></p>
              ) : (
                <p className="v2-muted">麦克风已打开，直接说出你的第一句话……</p>
              )}
            </div>
            {err && <div className="v2-error-bar"><AlertTriangle size={16} /> {err}</div>}
            <div className="v2-center-row">
              <button type="button" className="v2-btn v2-btn-dark" onClick={finish} disabled={busy}>
                {busy ? <Loader2 size={18} className="spin" /> : <Square size={16} />}
                {busy ? '正在生成体检卡…' : '我说完了，立即出体检卡'}
              </button>
            </div>
          </div>
        )}

        {phase === 'result' && result && (
          <div className="v2-ch-result">
            <div className="v2-ch-cards">
              <div className={`v2-report-main ${result.score >= 80 ? 'tone-green' : result.score >= 65 ? 'tone-orange' : 'tone-red'}`}>
                <div className="v2-score-head">
                  <div className="v2-score-num">{result.score}<small>分</small></div>
                  <div>
                    <span className="v2-tag-pill">{result.tag}</span>
                    <h3>{result.roast}</h3>
                  </div>
                </div>

                <div className="v2-metric-grid">
                  <div className="v2-metric-item">
                    <span>语速</span>
                    <strong>{result.cpm}<small> 字/分</small></strong>
                  </div>
                  <div className="v2-metric-item">
                    <span>最长一次卡壳</span>
                    <strong>{result.max_pause_s.toFixed(1)}<small> 秒</small></strong>
                  </div>
                  <div className="v2-metric-item">
                    <span>口头禅次数</span>
                    <strong>{result.filler_count}<small> 次</small></strong>
                  </div>
                  <div className="v2-metric-item">
                    <span>逻辑丰富度</span>
                    <strong className="is-sm">{result.logic_label}</strong>
                  </div>
                </div>

                <div className="v2-filler-detail">
                  {(result.fillers?.items || []).length > 0 ? (
                    result.fillers.items.slice(0, 5).map((it) => (
                      <span key={it.word} className="v2-chip v2-chip-amber">「{it.word}」× {it.count}</span>
                    ))
                  ) : (
                    <span className="v2-chip v2-chip-green"><Check size={13} /> 全场几乎没口头禅</span>
                  )}
                </div>

                <div className="v2-advice-list">
                  <b>教练给你的三条急救建议</b>
                  <ul>
                    {(result.advice || []).map((a, i) => <li key={i}>{a}</li>)}
                  </ul>
                </div>

                <div className="v2-share-box">
                  <Share2 size={18} />
                  <p>{result.share_text}</p>
                </div>

                {/* P0-4 挑战 → 个人看板 → 针对性训练闭环 */}
                <div className={`v210-ch-loop ${savedToBoard ? 'is-saved' : 'is-guest'}`}>
                  {savedToBoard ? (
                    <p className="v210-ch-save-ok"><Check size={16} /> 已自动存入你的个人数据看板（类别：60秒挑战），可随时回看进步曲线。</p>
                  ) : (
                    <div className="v210-ch-guest-row">
                      <p>当前为游客体验，本次成绩暂未保存。登录后可把这次成绩补存到个人看板，持续追踪口才进步。</p>
                      <button
                        type="button" className="v2-btn v2-btn-outline v2-btn-sm"
                        disabled={wantSaveAfterLogin}
                        onClick={() => { setSaveErr(''); setWantSaveAfterLogin(true); openAuth('login') }}
                      >
                        {wantSaveAfterLogin ? <Loader2 size={14} className="spin" /> : null}
                        {wantSaveAfterLogin ? '登录后自动保存…' : '登录并保存本次成绩'}
                      </button>
                    </div>
                  )}
                  {saveErr && <p className="v210-err-small">{saveErr}</p>}
                </div>

                <div className="v210-shortcut-box">
                  <b><Sparkles size={15} /> 测出问题不算完，针对我的短板去开练：</b>
                  <div className="v210-shortcut-grid">
                    <button type="button" className={`v210-shortcut-btn ${!recommendClinic || pauseNum >= 2.5 ? 'is-rec' : ''}`} onClick={() => goShortcut('')}>
                      <strong>去演讲台练脱稿抗卡壳 <ArrowRight size={15} /></strong>
                      <span>
                        {pauseNum >= 2.0
                          ? `你最长一次卡了 ${pauseNum.toFixed(1)} 秒，用耳语阶梯提示练“卡壳后能自己接回”`
                          : '选一篇稿子开练，体验卡壳瞬间只给关键词、不剧透整句的耳返提词'}
                      </span>
                      {(pauseNum >= 2.5 || !recommendClinic) && <em>针对你的短板推荐</em>}
                    </button>
                    <button type="button" className={`v210-shortcut-btn ${recommendClinic ? 'is-rec' : ''}`} onClick={() => goShortcut('clinic')}>
                      <strong>去急救室压稿练汇报 <ArrowRight size={15} /></strong>
                      <span>
                        {fillerNum >= 4
                          ? `刚才说了 ${fillerNum} 次口头禅，急救室帮你统计口水词并用 Qwen 压掉废话`
                          : cpmNum > 255
                            ? `语速 ${cpmNum} 字/分偏快，急救室帮你找到飙车区间并压稿留缓冲`
                            : '有 5 分钟汇报任务？测超时与口水词，一键生成精修稿带回提词台'}
                      </span>
                      {recommendClinic && <em>针对你的短板推荐</em>}
                    </button>
                  </div>
                </div>
              </div>

              {posterUrl && (
                <div className="v2-poster-preview">
                  <div className="v2-poster-title"><Sparkles size={15} /> 分享海报预览</div>
                  <img src={posterUrl} alt="口才体检卡海报" />
                </div>
              )}
            </div>

            <div className="v2-action-row">
              <button type="button" className="v2-btn v2-btn-primary" onClick={() => downloadDataUrl(posterUrl, `口才体检卡-${result.score}分.png`)}>
                <Download size={17} /> 保存体检卡图片
              </button>
              <button type="button" className="v2-btn v2-btn-outline" onClick={handleCopy}>
                {copied ? <Check size={17} /> : <Copy size={17} />} {copied ? '已复制，快去群里 @ 室友！' : '复制挑战文案发群'}
              </button>
              <button
                type="button" className="v2-btn v2-btn-ghost"
                onClick={() => { setTopicIdx((i) => (i + 1) % topics.length); setPhase('intro'); setResult(null) }}
              >
                <RefreshCw size={16} /> 换个话题再测
              </button>
            </div>
          </div>
        )}
      </div>
    </div>
  )
}
