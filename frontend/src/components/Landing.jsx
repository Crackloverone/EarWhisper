import React, { useCallback, useEffect, useRef, useState } from 'react'
import {
  ArrowRight,
  ArrowUpRight,
  BookOpen,
  Check,
  ChevronRight,
  Clock3,
  Database,
  Ear,
  EyeOff,
  Flame,
  Headphones,
  Lock,
  Mic2,
  Play,
  Quote,
  ShieldCheck,
  Sparkles,
  TimerReset,
  UserCheck,
  Volume2,
  Waves,
  Mic,
  AudioLines,
  GitBranch,
  Timer,
  Radio,
} from 'lucide-react'
import { Brand } from './Brand.jsx'
import { api } from '../lib/api'
import ChallengeModal from './coach/ChallengeModal'

const V2_MAIN_SCENES = [
  {
    id: 'interview',
    title: '模拟考官面试',
    tagline: '考官念题、你开口答，Qwen 顺着你的回答往下追问。',
    pain: '考研复试 / 求职 / 答辩前，先把最丢人的一次留给 AI。',
    action: '让考官考考我',
    icon: UserCheck,
    tone: 'orange',
    href: '#/coach?scene=interview',
  },
  {
    id: 'quiz',
    title: '期末合书刷题',
    tagline: '自动拆得分点，漏了只递一个「钩子词」，想不起 15 秒后才给骨架。',
    pain: '看十遍书不如合上书答一遍——提取练习才是记忆加速器。',
    action: '开始合书闯关',
    icon: BookOpen,
    tone: 'rose',
    href: '#/coach?scene=quiz',
  },
  {
    id: 'clinic',
    title: '5 分钟汇报急救',
    tagline: '照着稿子念就行：超时审判、口水词时间戳、一键压成 4:40 稿。',
    pain: '出一张能上热搜的急救成绩单，直接甩进小组群。',
    action: '测测我会不会超时',
    icon: Clock3,
    tone: 'amber',
    href: '#/coach?scene=clinic',
  },
  {
    id: 'studio',
    title: '传统提词与背诵',
    tagline: '卡壳才在耳边补一句，提词大脑精炼关键词，小爱同学语音控制。',
    pain: '正式上台 / 脱稿自测 / 长稿精背的专业提词台。',
    action: '进入提词工作台',
    icon: Mic2,
    tone: 'sage',
    href: '#/studio',
  },
]

const V2_TPL_CARDS = [
  { id: 'cs_kaoyan_20', scene: 'quiz', badge: '考研复试 · 20 题', title: '计算机考研复试高频 20 问', desc: '进程线程 / 死锁 / TCP / 索引事务，按得分点给分', tpl: 'cs_kaoyan_20' },
  { id: 'maogai_must', scene: 'quiz', badge: '期末急救 · 12 题', title: '期末毛概 / 思政必背大题包', desc: '闭卷简答高频骨架，漏点先递 2~4 字钩子', tpl: 'maogai_must' },
  { id: 'english_oral', scene: 'quiz', badge: '英语口语 · 8 题', title: '四六级 & 考研复试英语问答', desc: '考官用英文念题，你用英文答要点', tpl: 'english_oral' },
  { id: 'report_5min', scene: 'clinic', badge: '5 分钟 · 现成模板', title: '课堂 5 分钟汇报万能结构', desc: '痛点—方案—实测数据—成效—展望，拿来就能试讲', tpl: 'report_5min' },
]

const SCENES = [
  {
    key: 'defense',
    tag: '答辩',
    title: '毕业答辩',
    line: '讲到研究背景，台下突然安静得能听见心跳。',
    whisper: '首先，我想请大家想象一个场景……',
    tone: 'orange',
    icon: '🎓',
  },
  {
    key: 'interview',
    tag: '面试',
    title: '面试自我介绍',
    line: '说到第三个项目，名字就在嘴边，却怎么也想不起来。',
    whisper: '我负责从语音采集到界面呈现的完整链路。',
    tone: 'sage',
    icon: '💼',
  },
  {
    key: 'wedding',
    tag: '致辞',
    title: '婚礼致辞',
    line: '看着台下最好的朋友，准备了一周的话突然断了。',
    whisper: '婚姻不是一场盛大的仪式，而是很多个普通日子的相加。',
    tone: 'rose',
    icon: '💐',
  },
  {
    key: 'report',
    tag: '汇报',
    title: '项目汇报',
    line: '领导都在等下一句，你的大脑却只剩一片空白。',
    whisper: '目前，系统已经完成端到端演示……',
    tone: 'ink',
    icon: '📊',
  },
]

const COMPARE = [
  {
    name: '屏幕提词器 / 提词 App',
    mode: '眼睛看滚屏',
    attention: '占满视线',
    track: '要你盯着看',
    one: '只会滚，不会判断',
    cost: '免费 – 数百元',
  },
  {
    name: '语音翻页提词器',
    mode: '听到关键词翻页',
    attention: '仍要抬头看屏',
    track: '关键词级',
    one: '翻页后还是读屏',
    cost: '百元级',
  },
  {
    name: '通用语音助手',
    mode: '整段朗读',
    attention: '不占视线',
    track: '不知道你讲到第几行',
    one: '要么全念，要么不念',
    cost: '免费',
  },
  {
    name: '人工提词师',
    mode: '人在台下盯',
    attention: '不占视线',
    track: '人盯得准',
    one: '能补一句',
    cost: '数百元 / 小时',
  },
  {
    name: '耳语提词',
    mode: '戴上耳机听',
    attention: '完全不占',
    track: '逐词模糊对齐',
    one: '平时闭麦，卡顿才提',
    cost: '0 元 · 本地可用',
    highlight: true,
  },
]

const FLOW = [
  {
    no: '01',
    title: '正常讲 20 秒',
    desc: '投屏打开稿子，志愿者照常讲。屏幕上的句子跟着进度逐字点亮，评委看到的是从容。',
    visual: (
      <div className="flow-visual flow-progress">
        <span className="flow-cue-dim">各位老师好，我是今天的答辩人。</span>
        <span className="flow-cue-active">
          今天我答辩的题目是<mark>《基于深度学习</mark>
        </span>
        <div className="flow-bar"><i style={{ width: '46%' }} /></div>
      </div>
    ),
  },
  {
    no: '02',
    title: '故意停住 2 秒',
    desc: '讲到一半停住。屏幕上的「卡顿时长」跳到 2.0 秒，耳机里轻轻传出下一句，音箱同步外放，评委也听见。',
    visual: (
      <div className="flow-visual flow-stall">
        <div className="flow-timer">
          <span>卡顿时长</span>
          <strong>2.0<em>s</em></strong>
        </div>
        <div className="flow-whisper-bubble">
          <Volume2 size={16} />
          <span>基于深度学习的智能耳返提词系统。</span>
        </div>
      </div>
    ),
  },
  {
    no: '03',
    title: '加演：跳稿',
    desc: '志愿者故意跳过一整段。系统在关键词窗口里发现强匹配，自动重新对齐到新位置，接着提下一句。',
    visual: (
      <div className="flow-visual flow-jump">
        <div className="flow-jump-row"><span>第 03 句</span><i /><b>跳过两段</b><i /><span className="is-active">第 06 句</span></div>
        <div className="flow-chip"><GitBranch size={14} /> 已自动重新对齐</div>
      </div>
    ),
  },
  {
    no: '04',
    title: '加演：改口',
    desc: '临时换了个说法也不怕。字词不完全一样，关键词和编辑距离照样能把进度找回来，不会误判成卡壳。',
    visual: (
      <div className="flow-visual flow-paraphrase">
        <span className="flow-origin">“汇报讲到一半，突然大脑一片空白”</span>
        <span className="flow-arrow">→</span>
        <span className="flow-oral">“我先给大家还原一个画面，汇报到一半……”</span>
        <div className="flow-chip"><Check size={14} /> 关键词命中 · 继续跟踪</div>
      </div>
    ),
  },
]

const PIPELINE = [
  { icon: Mic, title: '麦克风收音', desc: '耳机近场拾音，16k 单声道流式送入' },
  { icon: AudioLines, title: 'VAD + 流式 ASR', desc: 'Silero VAD + sherpa-onnx Zipformer，本地离线' },
  { icon: GitBranch, title: '模糊对齐', desc: '关键词窗口 + 编辑距离，容忍改口、跳词、错字' },
  { icon: Timer, title: '卡顿检测', desc: '连续无新匹配 + 安静判定，阈值 1.5–2.5s 可调' },
  { icon: Sparkles, title: '提词大脑', desc: 'Ollama qwen 生成缺口提词，超时自动秒回原句' },
  { icon: Radio, title: '耳语播放', desc: '本地轻声合成，停顿到出声目标 < 1.5s' },
]

const TECH_NOTES = [
  {
    q: '讲的和稿子不一样？',
    a: '关键词窗口加编辑距离做模糊对齐，不要求逐字一致；跳了一整段会重新锚定，改口也能找回来。',
  },
  {
    q: '会不会乱提醒？',
    a: '停顿阈值 1.5–2.5 秒可调；语气词不算讲述，正在改口时先不打扰。说「我自己停一下」，再开口自动恢复。',
  },
  {
    q: '会不会太慢？',
    a: '端侧流式识别 + 本地音频缓存 + qwen 常驻预热；触发到出声实测约 0.1–0.4 秒，目标小于 1.5 秒。',
  },
  {
    q: '现场太吵怎么办？',
    a: '耳机麦克风近场收音；评委提问时一键暂停。支持「跳过」「重来」「停」三个语音指令。',
  },
]

function HeroVisual({ onTryWhisper, previewing }) {
  return (
    <div className="hero-visual" aria-label="耳语提词工作台预览">
      <div className="hv-orbit hv-orbit-a" />
      <div className="hv-orbit hv-orbit-b" />
      <div className="hv-dots" />

      <div className="hv-badge hv-badge-a">
        <span className="hv-pulse" />
        停顿 2.0s 才开口
      </div>
      <div className="hv-badge hv-badge-b">
        <span>触发到出声</span>
        <b>0.18s</b>
      </div>

      <div className="hv-window">
        <div className="hv-topbar">
          <div className="hv-traffic"><i /><i /><i /></div>
          <span className="hv-title">耳语提词 · 毕业答辩现场</span>
          <span className="hv-live"><i />正在聆听</span>
        </div>

        <div className="hv-gauge">
          <div className="hv-gauge-copy">
            <span>卡顿时长</span>
            <b>2.0<em>s</em></b>
          </div>
          <div className="hv-gauge-track">
            <i />
            <span className="hv-gauge-tick t1">1.5s</span>
            <span className="hv-gauge-tick t2">2.0s</span>
            <span className="hv-gauge-tick t3">2.5s</span>
          </div>
          <span className="hv-gauge-chip">已触发耳语</span>
        </div>

        <div className="hv-cue hv-cue-prev">
          <span className="hv-cue-label">上一句</span>
          <p>各位老师好，我是今天的答辩人。</p>
        </div>
        <div className="hv-cue hv-cue-cur">
          <span className="hv-cue-label">02 / 10 · 当前</span>
          <p>
            今天我答辩的题目是
            <br />
            <span className="is-spoken">《基于深度学习的</span>
            <mark>智能耳返提词系统》</mark>
            <span className="hv-caret" />
          </p>
        </div>
        <div className="hv-cue hv-cue-next">
          <span className="hv-cue-label">下一句</span>
          <p>首先，我想请大家想象一个场景：汇报讲到一半，突然大脑一片空白……</p>
        </div>

        <div className="hv-heard">
          <Waves size={15} />
          <span className="hv-heard-label">实时听到</span>
          <span className="hv-heard-text">今天我答辩的题目是智能耳返提词系统</span>
        </div>
      </div>

      <div className="hv-whisper">
        <button
          type="button"
          className={`hv-whisper-play ${previewing ? 'is-playing' : ''}`}
          onClick={onTryWhisper}
          aria-label="试听耳语"
        >
          {previewing ? <AudioLines size={18} /> : <Volume2 size={18} />}
        </button>
        <div className="hv-whisper-copy">
          <span>耳机里轻轻传来 · 第 03 句</span>
          <p>基于深度学习的智能耳返提词系统。</p>
        </div>
        <div className="hv-wave" aria-hidden="true">
          {[8, 16, 22, 12, 18, 26, 14, 20, 10, 16].map((h, i) => (
            <i key={i} style={{ height: h, animationDelay: `${i * 0.08}s` }} />
          ))}
        </div>
      </div>

      <div className="hv-seal">
        <Ear size={20} />
        <div><b>只用耳朵</b><span>把眼神还给观众</span></div>
      </div>
    </div>
  )
}

export default function Landing({ onOpenStudio, onTrySample }) {
  const [previewing, setPreviewing] = useState(false)
  const [showChallenge, setShowChallenge] = useState(false)
  const [memoryDebt, setMemoryDebt] = useState(null)
  const audioRef = useRef(null)

  const openStudio = useCallback(() => onOpenStudio(), [onOpenStudio])

  useEffect(() => {
    api.coachMemoryDebt()
      .then((d) => setMemoryDebt(d))
      .catch(() => {})
  }, [])

  const goHref = (href) => { window.location.hash = href }

  const scrollTo = (id) => {
    const el = document.getElementById(id)
    if (el) el.scrollIntoView({ behavior: 'smooth', block: 'start' })
  }

  const handleTryWhisper = async () => {
    if (previewing) {
      if (audioRef.current) audioRef.current.pause()
      setPreviewing(false)
      return
    }
    try {
      setPreviewing(true)
      const res = await fetch('/api/tts/preview')
      const data = await res.json()
      if (data && data.audio_url) {
        const audio = new Audio(data.audio_url)
        audioRef.current = audio
        audio.onended = () => setPreviewing(false)
        await audio.play()
      } else {
        setPreviewing(false)
        openStudio()
      }
    } catch (e) {
      setPreviewing(false)
      openStudio()
    }
  }

  return (
    <div className="landing">
      <header className="site-nav">
        <Brand onClick={() => window.scrollTo({ top: 0, behavior: 'smooth' })} />
        <nav className="site-links" aria-label="页面导航">
          <a href="#v2-scenes" onClick={(e) => { e.preventDefault(); scrollTo('v2-scenes') }}>四大训练场景</a>
          <a href="#v2-templates" onClick={(e) => { e.preventDefault(); scrollTo('v2-templates') }}>现成题库</a>
          <a href="#how" onClick={(e) => { e.preventDefault(); scrollTo('how') }}>提词技术原理</a>
        </nav>
        <div className="site-actions">
          <span className="offline-chip"><i />本地离线可用</span>
          <button type="button" className="nav-cta" onClick={openStudio}>
            打开提词台 <ArrowUpRight size={16} />
          </button>
        </div>
      </header>

      <main>
        <section className="hero">
          <div className="hero-copy">
            <div className="eyebrow">
              <span className="eyebrow-line" />
              EARWHISPER · 耳返式提词系统
            </div>
            <h1>
              只在你卡壳时，
              <br />
              <span className="hero-em">轻轻说下一句。</span>
            </h1>
            <p className="hero-sub">
              把稿子交给手机，戴上任意一副带麦克风的耳机。它实时听你讲到哪，平时闭麦，
              <strong>你停顿超过 2 秒</strong>，才在耳边补上下一句。
            </p>
            <div className="hero-cta">
              <button type="button" className="btn btn-primary btn-lg v2-hero-mega-cta" onClick={() => setShowChallenge(true)}>
                <Mic size={20} /> 不传稿 · 60 秒测口才 <ArrowRight size={18} />
              </button>
              <button type="button" className="btn btn-ghost btn-lg" onClick={() => scrollTo('v2-scenes')}>
                四大场景直接开练 <ChevronRight size={17} />
              </button>
              <button type="button" className="v2-text-link-hero" onClick={openStudio}>
                传统耳返提词台 <ArrowUpRight size={15} />
              </button>
            </div>
            <ul className="hero-meta">
              <li><Check size={15} /> 不登录、不传稿也能直接测</li>
              <li><Check size={15} /> 数据只存你电脑本地</li>
              <li><Check size={15} /> 普通有线 / 蓝牙耳机即可</li>
            </ul>
          </div>
          <HeroVisual onTryWhisper={handleTryWhisper} previewing={previewing} />
        </section>

        {/* v2.0 大学生极简产品层 */}
        <section className="v2-home-section" id="v2-scenes">
          <div className="v2-home-banner">
            <div className="v2-banner-left">
              <span className="v2-banner-badge"><Flame size={14} /> 宿舍 / 图书馆都能玩 · 30 秒进入状态</span>
              <h2>期末合不上书、汇报老超时、面试一追问就慌？</h2>
              <p>不用准备复杂设置。选一个场景，点「开始」，开口说就行——专业算法开关已帮你调成最优并折叠收好。</p>
            </div>
            <button type="button" className="v2-banner-challenge-btn" onClick={() => setShowChallenge(true)}>
              <span className="v2-ch-btn-icon"><Mic size={24} /></span>
              <span>
                <b>60 秒免传稿口才挑战</b>
                <small>进来就测，出「口才体检卡」海报</small>
              </span>
              <ArrowRight size={20} />
            </button>
          </div>

          {/* 今日记忆债：个人进步档案 */}
          <div className="v2-debt-card">
            <div className="v2-debt-left">
              <div className="v2-debt-title">
                <Database size={18} />
                <b>今日记忆债 · 个人进步档案</b>
                <span className="v2-privacy-pill"><Lock size={12} /> 纯本地存储 · 无账号 · 隐私不上传</span>
              </div>
              {memoryDebt && memoryDebt.due_count > 0 ? (
                <>
                  <h3 className="v2-debt-headline">{memoryDebt.headline}</h3>
                  <p className="v2-debt-sub">掌握度圆环：绿 = 稳、黄 = 快忘了、红 = 卡壳重灾区。到期题按遗忘规律排好，点开直接重考。</p>
                </>
              ) : memoryDebt && memoryDebt.tracked_questions > 0 ? (
                <>
                  <h3 className="v2-debt-headline">{memoryDebt.headline}</h3>
                  <p className="v2-debt-sub">右侧圆环实时显示最近练习的掌握度（红 = 卡壳重灾区、黄 = 快忘了、绿 = 稳过）；系统会在到期当天自动提醒重考。</p>
                </>
              ) : (
                <>
                  <h3 className="v2-debt-headline">纸质书不会告诉你，哪 11 道题其实你根本没背全。</h3>
                  <p className="v2-debt-sub">每刷一道题，系统会在本地记下你的掌握度和遗忘曲线，到快忘的时候提醒你回来清「记忆债」。</p>
                </>
              )}
              <div className="v2-debt-actions">
                {memoryDebt && memoryDebt.due_count > 0 && (
                  <button type="button" className="v2-btn v2-btn-primary" onClick={() => goHref('#/coach?scene=quiz&mode=debt')}>
                    <Flame size={16} /> 一键清掉记忆债（约 {memoryDebt.estimated_minutes} 分钟）
                  </button>
                )}
                {memoryDebt && memoryDebt.wrong_count > 0 && (
                  <button type="button" className="v2-btn v2-btn-outline" onClick={() => goHref('#/coach?scene=quiz&mode=wrong')}>
                    重考错题本（{memoryDebt.wrong_count} 道）
                  </button>
                )}
                <button type="button" className="v2-btn v2-btn-sm v2-btn-ghost" onClick={() => goHref('#/coach?scene=quiz')}>
                  去期末合书刷题 <ArrowRight size={14} />
                </button>
              </div>
            </div>
            {memoryDebt && (memoryDebt.rings || []).length > 0 && (
              <div className="v2-rings-grid">
                {memoryDebt.rings.slice(0, 6).map((r) => {
                  const pct = Math.max(8, Math.min(100, Math.round(r.mastery)))
                  const color = r.color === 'green' ? '#2f7d54' : (r.color === 'yellow' ? '#c2841a' : '#c8502c')
                  const circ = 2 * Math.PI * 24
                  return (
                    <div key={r.item_id} className="v2-ring-item" title={r.question}>
                      <div className="v2-mini-ring">
                        <svg width="58" height="58" viewBox="0 0 58 58">
                          <circle cx="29" cy="29" r="24" fill="none" stroke="#ece4d8" strokeWidth="6" />
                          <circle
                            cx="29" cy="29" r="24" fill="none" stroke={color} strokeWidth="6" strokeLinecap="round"
                            strokeDasharray={circ} strokeDashoffset={circ * (1 - pct / 100)}
                            transform="rotate(-90 29 29)"
                          />
                        </svg>
                        <b style={{ color }}>{pct}</b>
                      </div>
                      <p>{r.question}</p>
                      <small>{r.status_label} · {r.next_review_label}</small>
                    </div>
                  )
                })}
              </div>
            )}
          </div>

          <div className="v2-scenes-4-grid">
            {V2_MAIN_SCENES.map((s) => {
              const Icon = s.icon
              return (
                <article key={s.id} className={`v2-main-scene-card tone-${s.tone}`}>
                  <div className="v2-msc-top">
                    <span className="v2-msc-icon"><Icon size={24} /></span>
                    <span className="v2-msc-tag">极简模式 · 一键开始</span>
                  </div>
                  <h3>{s.title}</h3>
                  <p className="v2-msc-tagline">{s.tagline}</p>
                  <p className="v2-msc-pain">{s.pain}</p>
                  <button type="button" className="v2-msc-btn" onClick={() => goHref(s.href)}>
                    {s.action} <ArrowRight size={17} />
                  </button>
                </article>
              )
            })}
          </div>

          {/* 一键即用题库模板 */}
          <div id="v2-templates" className="v2-tpl-home-head">
            <div>
              <span className="section-kicker">不用自己找稿 · 点一下直接开练</span>
              <h2>先把别人已经整理好的题库练起来。</h2>
            </div>
            <span className="v2-muted-line">也支持随时粘贴老师划的重点，自动生成专属题库</span>
          </div>
          <div className="v2-tpl-home-grid">
            {V2_TPL_CARDS.map((t) => (
              <div key={t.id} className="v2-home-tpl-card">
                <span className="v2-chip">{t.badge}</span>
                <h4>{t.title}</h4>
                <p>{t.desc}</p>
                <button
                  type="button" className="v2-home-tpl-link"
                  onClick={() => goHref(`#/coach?scene=${t.scene}&tpl=${t.tpl}`)}
                >
                  点一下直接开练 <ArrowRight size={15} />
                </button>
              </div>
            ))}
          </div>
        </section>
        {/* v2.0 极简产品层结束 */}

        <section className="metrics-band" aria-label="核心指标">
          <div className="metric">
            <strong>&lt; 1.5<em>s</em></strong>
            <span>触发到出声</span>
            <small>模型热启动 + 本地 TTS 缓存</small>
          </div>
          <div className="metric">
            <strong>2.0<em>s</em></strong>
            <span>默认停顿阈值</span>
            <small>1.5 – 2.5 秒随场景可调</small>
          </div>
          <div className="metric">
            <strong>0</strong>
            <span>注册 / 训练 / 硬件</span>
            <small>普通耳机，打开网页就能用</small>
          </div>
          <div className="metric">
            <strong>100<em>%</em></strong>
            <span>本地推理可选</span>
            <small>断网也能识别、对齐、提示</small>
          </div>
        </section>

        <section className="section why" id="why">
          <div className="section-head">
            <div>
              <span className="section-kicker">01 / 为什么看了就想用</span>
              <h2>所有人都怕同一个瞬间：<br /><em>背到一半，大脑空白。</em></h2>
            </div>
            <p className="section-lead">
              台下安静两秒，耳机里轻轻传来下一句，他接着讲下去。
              这个画面一出来，在场的学生和老师都会想：<strong>“我答辩时也需要这个。”</strong>
            </p>
          </div>

          <div className="scene-grid">
            {SCENES.map((s) => (
              <article key={s.key} className={`scene-card tone-${s.tone}`}>
                <div className="scene-top">
                  <span className="scene-tag">{s.tag}</span>
                  <span className="scene-icon" aria-hidden="true">{s.icon}</span>
                </div>
                <h3>{s.title}</h3>
                <p className="scene-line">{s.line}</p>
                <div className="scene-whisper">
                  <Volume2 size={14} />
                  <span>{s.whisper}</span>
                </div>
                <button type="button" className="scene-link" onClick={() => onOpenStudio({ sample: `sample-${s.key}` })}>
                  用这个场景试一试 <ChevronRight size={15} />
                </button>
              </article>
            ))}
          </div>

          <div className="why-strip">
            <div className="why-quote-mark"><Quote size={26} /></div>
            <p>
              <span>台上演示时，</span>志愿者讲着讲着卡住，全场安静两秒，耳机里轻轻传来下一句，他接着讲下去。
            </p>
            <div className="why-strip-tags">
              <span><EyeOff size={15} /> 不看屏</span>
              <span><Headphones size={15} /> 不占手</span>
              <span><TimerReset size={15} /> 不打断眼神交流</span>
            </div>
          </div>
        </section>

        <section className="section compare" id="compare">
          <div className="section-head compact">
            <div>
              <span className="section-kicker">02 / 市面为什么没有能替代它的</span>
              <h2>现有产品要么用眼睛看，<br />要么靠人盯。</h2>
            </div>
            <p className="section-lead">
              没有一类是<strong>“实时跟着你听，只在你卡住时用耳朵补一句”</strong>的闭环系统。
              耳语提词补上的，正是“听”的这一半。
            </p>
          </div>

          <div className="compare-table" role="table" aria-label="提词产品对比">
            <div className="compare-row compare-head" role="row">
              <div>产品</div>
              <div>怎么用</div>
              <div>占用注意力</div>
              <div>知道你讲到哪</div>
              <div>卡壳时只补一句</div>
              <div>成本</div>
            </div>
            {COMPARE.map((row) => (
              <div key={row.name} className={`compare-row ${row.highlight ? 'is-us' : ''}`} role="row">
                <div className="compare-name" data-label="产品">
                  {row.highlight && <span className="us-dot" />}
                  {row.name}
                  {row.highlight && <span className="us-badge">本文系统</span>}
                </div>
                <div data-label="怎么用">{row.mode}</div>
                <div data-label="占用注意力">{row.attention}</div>
                <div data-label="知道你讲到哪">{row.track}</div>
                <div data-label="卡壳时只补一句">{row.one}</div>
                <div data-label="成本">{row.cost}</div>
              </div>
            ))}
          </div>
        </section>

        <section className="section demo-flow" id="demo">
          <div className="section-head compact">
            <div>
              <span className="section-kicker">03 / 答辩现场怎么演</span>
              <h2>60 秒，把“卡壳”变成<br />全场记住的名场面。</h2>
            </div>
            <p className="section-lead">
              先投屏稿子，正常讲 20 秒；再故意停住，让全场看见卡顿时长跳到 2 秒，
              耳机里传出下一句，外放到音箱。再加演一次跳稿、一次改口。
            </p>
          </div>

          <div className="flow-grid">
            {FLOW.map((f) => (
              <article key={f.no} className="flow-card">
                <div className="flow-no">{f.no}</div>
                <h3>{f.title}</h3>
                <p>{f.desc}</p>
                {f.visual}
              </article>
            ))}
          </div>

          <div className="flow-cta">
            <div>
              <b>不用等到台上。</b>
              <span>打开提词台，选一篇示例稿，点「开始提词」，两秒后就能听见第一句耳语。</span>
            </div>
            <button type="button" className="btn btn-dark" onClick={openStudio}>
              现在就试一次 <ArrowRight size={17} />
            </button>
          </div>
        </section>

        <section className="section pipeline" id="how">
          <div className="pipeline-glow" aria-hidden="true" />
          <div className="pipeline-head">
            <div>
              <span className="section-kicker light">04 / 它是怎么工作的</span>
              <h2>一条只为“卡壳”而生的<br /><em>实时闭环。</em></h2>
            </div>
            <p>
              麦克风收音 → VAD 与流式 ASR → 与稿子做模糊对齐（允许跳段、改口）→
              卡顿检测 → TTS 生成耳语版下一句 → 耳机播放。每一步都为“及时”和“准确”让路。
            </p>
          </div>

          <div className="pipeline-track">
            {PIPELINE.map((p, i) => {
              const Icon = p.icon
              return (
                <React.Fragment key={p.title}>
                  <div className="pipe-node">
                    <div className="pipe-icon"><Icon size={21} /></div>
                    <span className="pipe-step">0{i + 1}</span>
                    <h3>{p.title}</h3>
                    <p>{p.desc}</p>
                  </div>
                  {i < PIPELINE.length - 1 && <span className="pipe-arrow" aria-hidden="true">→</span>}
                </React.Fragment>
              )
            })}
          </div>

          <div className="tech-grid">
            {TECH_NOTES.map((t) => (
              <div key={t.q} className="tech-card">
                <h4>{t.q}</h4>
                <p>{t.a}</p>
              </div>
            ))}
          </div>

          <div className="stack-row">
            <span>本地优先技术栈</span>
            {['sherpa-onnx Zipformer', 'Silero VAD', 'Ollama · Qwen2.5', 'Windows 离线 TTS', 'FastAPI + WebSocket', 'OpenAI 兼容 API'].map((s) => (
              <i key={s}>{s}</i>
            ))}
          </div>
        </section>

        <section className="final-cta">
          <div className="final-cta-mark" aria-hidden="true"><Ear size={44} /></div>
          <span className="section-kicker">READY WHEN YOU ARE</span>
          <h2>下一次大脑空白时，<br /><em>让耳朵替你接上。</em></h2>
          <p>不用买设备，不用注册，不用训练声音。把稿子交给它，戴上耳机就开始。</p>
          <div className="final-cta-actions">
            <button type="button" className="btn btn-primary btn-lg" onClick={openStudio}>
              打开提词台 <ArrowRight size={18} />
            </button>
            <button type="button" className="btn btn-ghost btn-lg" onClick={() => onOpenStudio({ sample: 'sample-defense' })}>
              直接用答辩示例试试
            </button>
          </div>
        </section>
      </main>

      <footer className="site-footer">
        <div className="footer-brand">
          <Brand />
          <p>只在你卡壳时才开口的耳返提词器。把注意力还给观众。</p>
        </div>
        <div className="footer-meta">
          <span>本地离线识别</span><i />
          <span>普通耳机即可</span><i />
          <span>无需注册</span>
          <small>© 2026 EarWhisper · 耳语提词</small>
        </div>
      </footer>
      {showChallenge && <ChallengeModal onClose={() => setShowChallenge(false)} />}
    </div>
  )
}