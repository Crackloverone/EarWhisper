import React, { useState } from 'react'
import { ArrowRight, BookOpen, Clock3, Flame, Mic2, UserCheck } from 'lucide-react'
import QuizArena from './QuizArena'
import InterviewArena from './InterviewArena'
import ClinicArena from './ClinicArena'
import ChallengeModal from './ChallengeModal'

const SCENES = [
  { id: 'interview', title: '模拟考官面试', sub: '考官提问 · Qwen 追问点评', icon: UserCheck, accent: 'orange' },
  { id: 'quiz', title: '期末合书刷题', sub: '漏点只递 1 个钩子词', icon: BookOpen, accent: 'rose' },
  { id: 'clinic', title: '5 分钟汇报急救', sub: '超时审判 · 口水词 · 压稿', icon: Clock3, accent: 'amber' },
  { id: 'studio', title: '传统提词与背诵', sub: '提词大脑 · 小爱同学 · 脱稿自测', icon: Mic2, accent: 'sage' },
]

export default function CoachHub({ initialParams = {} }) {
  const initialScene = SCENES.some((s) => s.id === initialParams.scene && s.id !== 'studio') ? initialParams.scene : 'quiz'
  const [activeScene, setActiveScene] = useState(initialScene)
  const [sceneSeed, setSceneSeed] = useState({ tpl: initialParams.tpl || '', mode: initialParams.mode || '' })
  const [showChallenge, setShowChallenge] = useState(false)

  const goScene = (sceneId) => {
    if (sceneId === 'studio') {
      window.location.hash = '#/studio'
      return
    }
    setActiveScene(sceneId)
    setSceneSeed({ tpl: '', mode: '' })
    try { window.history.replaceState(null, '', `#/coach?scene=${sceneId}`) } catch (e) { /* ignore */ }
    window.scrollTo({ top: 0, behavior: 'smooth' })
  }

  return (
    <div className="v2-hub">
      <header className="v2-hub-nav">
        <div className="v2-hub-brand" onClick={() => { window.location.hash = '#/' }} role="button" tabIndex={0}>
          <span className="v2-logo-x">X</span>
          <div>
            <b>EarWhisper 训练场</b>
            <small>像刷单词一样练开口 · 本地数据不上云</small>
          </div>
        </div>
        <nav className="v2-hub-links">
          <button type="button" onClick={() => { window.location.hash = '#/' }}>返回首页</button>
          <button type="button" onClick={() => setShowChallenge(true)} className="v2-nav-challenge-btn">
            <Flame size={15} /> 60 秒挑战
          </button>
          <button type="button" onClick={() => { window.location.hash = '#/studio' }} className="v2-nav-ghost">
            传统工作台 <ArrowRight size={14} />
          </button>
        </nav>
      </header>

      <div className="v2-hub-tabs-wrap">
        <div className="v2-hub-tabs">
          {SCENES.map((s) => {
            const Icon = s.icon
            return (
              <button
                key={s.id} type="button"
                className={`v2-hub-tab ${activeScene === s.id ? 'is-active' : ''}`}
                onClick={() => goScene(s.id)}
              >
                <Icon size={18} />
                <div><b>{s.title}</b><span>{s.sub}</span></div>
              </button>
            )
          })}
        </div>
      </div>

      <main className="v2-hub-body">
        {activeScene === 'interview' && (
          <InterviewArena key={`iv-${sceneSeed.tpl}`} initialTemplateId={sceneSeed.tpl} onExit={() => goScene('quiz')} />
        )}
        {activeScene === 'quiz' && (
          <QuizArena
            key={`quiz-${sceneSeed.tpl}-${sceneSeed.mode}`}
            initialTemplateId={sceneSeed.tpl}
            initialMode={sceneSeed.mode}
            onExit={() => { window.location.hash = '#/' }}
          />
        )}
        {activeScene === 'clinic' && (
          <ClinicArena key={`cl-${sceneSeed.tpl}`} initialTemplateId={sceneSeed.tpl} onExit={() => goScene('quiz')} />
        )}
      </main>

      {showChallenge && <ChallengeModal onClose={() => setShowChallenge(false)} />}
    </div>
  )
}
