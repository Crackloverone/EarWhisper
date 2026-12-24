import { useCallback, useEffect, useState } from 'react'
import {
  BookOpen, Check, Cpu, Gauge, HardDrive, Headphones, Layers, Loader2, Mic, Play,
  RefreshCw, RotateCcw, ShieldCheck, SlidersHorizontal, Sparkles, Trash2, Volume2, X, Zap,
  HeartHandshake,
} from 'lucide-react'
import { api } from '../lib/api'
import { AudioCapture, recordPcmClip } from '../lib/audio'
import { cx } from '../lib/format'
import { whisperPlayer } from '../lib/player'

const VOICES = [
  { id: 'xiaoya', name: '小雅', style: '清柔女声', desc: '快速神经语音，自然清晰，卡顿时几乎立刻开口' },
  { id: 'xiaoyu', name: '小语', style: '自然女声', desc: 'MeloTTS 神经语音，语气更细腻；配合滑动前瞻预合成也能秒级开口' },
  { id: 'en_lessac', name: 'Lessac', style: '英文自然女声', desc: 'English Piper 神经语音，朗读英文地道自然；双语稿英文句会自动切换' },
  { id: 'kokoro_xiaoxiao', name: 'Kokoro 晓晓', style: '温暖自然女声', desc: 'Kokoro-82M 高自然度音色；CPU 合成较慢，由前瞻预合成与缓存隐藏延迟' },
  { id: 'kokoro_heart', name: 'Kokoro Heart', style: '亲和女声', desc: 'Kokoro af_heart 自然音色，适合轻松脱稿演讲与搭档式提醒' },
]

const SPEEDS = [
  { v: -1, label: '稍慢' },
  { v: 0, label: '标准' },
  { v: 1, label: '稍快' },
]

const PANS = [
  { v: 'left', label: '仅左耳' },
  { v: 'both', label: '双耳' },
  { v: 'right', label: '仅右耳' },
]

const BRAIN_PERSONAS = [
  { id: 'warm', label: '温暖搭档', desc: '像懂你脾气的同桌：刚卡住时递一个画面钩子（比如“想想国难当头时…”），让你自己想起原句，而不是替你念字。' },
  { id: 'coach', label: '导演点拨', desc: '像舞台导演：不念台词，只点逻辑走向（比如“顺着风雨，讲到有人扛起国家”），干脆利落，把表达留给你。' },
  { id: 'eloquent', label: '金句灵感', desc: '像文案搭档：给你一句更顺口、更有感染力的说法引子，接住就能往下讲。' },
]

const HINT_MODE_LIST = [
  { id: 'resume_stop', label: '随讲停止', short: '随讲停止', desc: '随讲停止：重新开口后立刻停止当前提示（当前方案）', slider: null },
  { id: 'fixed', label: '固定字数', short: '固定字数', desc: '固定提示字数：你已经重新开口，也会把这一小段读完', slider: true, sliderTitle: '固定提示字数', sliderHint: '每次提示从卡住的位置起，按原稿顺序念满设定字数；中文按字、英文按词。字数可拖动滑块或直接输入（1–60）。即使你重新开口，也会先把这一段读完再停。' },
]
const HINT_MODE_IDS = HINT_MODE_LIST.map((m) => m.id)

function normalizeHintMode(mode) {
  return HINT_MODE_IDS.includes(mode) ? mode : 'resume_stop'
}

function Switch({ checked, onChange, disabled }) {
  return (
    <button
      type="button"
      role="switch"
      aria-checked={checked}
      disabled={disabled}
      className={cx('switch', checked && 'is-on')}
      onClick={() => !disabled && onChange(!checked)}
    >
      <i />
    </button>
  )
}

export default function SettingsSheet({
  config, updateConfig, onSwitchScene, uiPrefs, updateUiPrefs, health, speakerState,
  sessionStarted, onRefreshLlm, onRefreshHealth, onResetSpeaker, onRememberSpeaker,
  perfStats, notify, onClose, brainStatus = null,
}) {
  const [previewing, setPreviewing] = useState(false)
  const [refreshing, setRefreshing] = useState(false)
  const [devices, setDevices] = useState({ inputs: [], outputs: [], canSetSinkId: false, hasLabels: false })
  const [loadingDevices, setLoadingDevices] = useState(false)
  const [cacheStats, setCacheStats] = useState(null)
  const [clearingCache, setClearingCache] = useState(false)
  const [enrolling, setEnrolling] = useState(false)
  const [enrollProgress, setEnrollProgress] = useState(0)
  const [enrollLevel, setEnrollLevel] = useState(0)
  const [clearingProfile, setClearingProfile] = useState(false)
  const [kwsDraft, setKwsDraft] = useState(config.kws_custom_keywords || '')
  const [proMode, setProMode] = useState(() => {
    try { return localStorage.getItem('earwhisper_settings_pro') === '1' } catch (e) { return false }
  })
  const switchSettingsMode = (pro) => {
    setProMode(pro)
    try { localStorage.setItem('earwhisper_settings_pro', pro ? '1' : '0') } catch (e) { /* ignore */ }
    if (pro) {
      window.setTimeout(() => {
        const el = document.getElementById('sheet-section-pro-algo')
        if (el) el.scrollIntoView({ behavior: 'smooth', block: 'start' })
      }, 60)
    }
  }

  useEffect(() => {
    setKwsDraft(config.kws_custom_keywords || '')
  }, [config.kws_custom_keywords])

  const loadDevices = useCallback(async (requestPermission = false) => {
    setLoadingDevices(true)
    try {
      const info = await AudioCapture.listDevices({ requestPermission })
      setDevices(info)
    } catch (e) {
      if (requestPermission) notify(e.message || '无法读取音频设备列表', 'error')
    } finally {
      setLoadingDevices(false)
    }
  }, [notify])

  const loadCacheStats = useCallback(async () => {
    try {
      const res = await api.ttsCacheStats()
      if (res && res.cache) setCacheStats(res.cache)
    } catch (e) { /* ignore */ }
  }, [])

  useEffect(() => {
    loadDevices(false)
    loadCacheStats()
    if (onRefreshHealth) onRefreshHealth()
    const onDeviceChange = () => loadDevices(false)
    if (navigator.mediaDevices && navigator.mediaDevices.addEventListener) {
      navigator.mediaDevices.addEventListener('devicechange', onDeviceChange)
    }
    return () => {
      whisperPlayer.stop()
      if (navigator.mediaDevices && navigator.mediaDevices.removeEventListener) {
        navigator.mediaDevices.removeEventListener('devicechange', onDeviceChange)
      }
    }
  }, [loadCacheStats, loadDevices, onRefreshHealth])

  async function handlePreview(voice = config.voice, speed = config.speed) {
    setPreviewing(true)
    try {
      const res = await api.ttsPreview(voice, speed)
      if (!res || !res.ok || !res.audio_url) throw new Error((res && res.error) || '本地语音合成暂不可用')
      const unsub = whisperPlayer.subscribe((st) => {
        if (!st.playing) {
          setPreviewing(false)
          unsub()
        }
      })
      const ok = await whisperPlayer.playUrl(`${res.audio_url}?t=${Date.now()}`, {
        id: `preview-${Date.now()}`,
        manual: true,
        options: {
          volume: uiPrefs.whisperVolume,
          pan: uiPrefs.whisperPan,
          sinkId: uiPrefs.outputDeviceId,
        },
      })
      if (!ok) {
        unsub()
        setPreviewing(false)
        notify('试听音频播放失败', 'error')
      }
    } catch (e) {
      setPreviewing(false)
      notify(e.message || '试听失败', 'error')
    }
  }

  async function handleRefreshLlm() {
    setRefreshing(true)
    try {
      await onRefreshLlm()
      notify('已重新检测本地模型', 'ok')
    } catch (e) {
      notify(e.message || '刷新模型状态失败', 'error')
    } finally {
      setRefreshing(false)
    }
  }

  async function handleClearCache() {
    setClearingCache(true)
    try {
      const res = await api.clearTtsCache()
      if (res && res.cache) setCacheStats(res.cache)
      if (onRefreshHealth) await onRefreshHealth()
      const removed = (res && res.removed_files) || 0
      const freedMb = (res && res.freed_mb) || 0
      notify(removed > 0 ? `已清理 ${removed} 条缓存音频，释放 ${freedMb} MB` : '音频缓存本来就是空的', 'ok')
    } catch (e) {
      notify(e.message || '清理缓存失败', 'error')
    } finally {
      setClearingCache(false)
    }
  }

  async function handleEnrollSpeaker() {
    if (enrolling) return
    setEnrolling(true)
    setEnrollProgress(0)
    setEnrollLevel(0)
    try {
      const pcm = await recordPcmClip({
        deviceId: uiPrefs.micDeviceId,
        durationMs: 3000,
        onProgress: (p) => setEnrollProgress(p),
        onLevel: (lv) => setEnrollLevel(lv),
      })
      await api.enrollSpeakerProfile(pcm)
      if (onRefreshHealth) await onRefreshHealth()
      if (onResetSpeaker) onResetSpeaker(true)
      await loadDevices(false)
      notify('个人声纹已录制并保存，开场将直接锁定本人声音', 'ok')
    } catch (e) {
      notify(e.message || '声纹录制失败，请检查麦克风权限后重试', 'error')
    } finally {
      setEnrolling(false)
      setEnrollProgress(0)
      setEnrollLevel(0)
    }
  }

  async function handleClearSpeakerProfile() {
    setClearingProfile(true)
    try {
      await api.clearSpeakerProfile()
      if (onRefreshHealth) await onRefreshHealth()
      if (onResetSpeaker) onResetSpeaker(false)
      notify('已清除预录声纹，开场将改用读稿自动锁定模式', 'ok')
    } catch (e) {
      notify(e.message || '清除声纹失败', 'error')
    } finally {
      setClearingProfile(false)
    }
  }

  const llm = health && health.models && health.models.llm
  const ollama = (llm && llm.ollama) || {}
  const llmReady = !!(ollama.available || (llm && llm.api && llm.api.available))
  const models = (health && health.models) || {}
  const speakerModel = models.speaker || {}
  const speakerProfile = speakerModel.profile || {}
  const speakerAvailable = !!speakerModel.available
  const semanticModel = models.semantic || {}
  const cache = cacheStats || (models.tts && models.tts.cache) || null
  const voices = (models.tts && models.tts.voices && models.tts.voices.length)
    ? models.tts.voices
    : VOICES.map((v) => ({ id: v.id, name: v.name, style: v.style }))

  const threshold = Number(config.threshold) || 2
  const sceneMode = ['speech', 'defense', 'recite'].includes(config.scene_mode) ? config.scene_mode : 'speech'
  const reciteReminderMode = config.recite_reminder_mode === 'active' ? 'active' : 'passive'
  const reciteActiveReminder = sceneMode === 'recite' && reciteReminderMode === 'active'
  const reciteStrategy = config.recite_strategy === 'legacy' ? 'legacy' : 'coach'
  const reciteCoachActive = sceneMode === 'recite' && reciteStrategy === 'coach'
  const reciteEvalMode = config.recite_eval_mode === 'strict' ? 'strict' : 'key_points'
  const changeSceneMode = (mode) => {
    if (onSwitchScene) {
      onSwitchScene(mode)
      return
    }
    const patch = { scene_mode: mode }
    if (mode === 'recite') {
      if (Number(config.repeat_limit) === 2) patch.repeat_limit = 3
    }
    updateConfig(patch)
    if (notify) notify(mode === 'recite' ? '已切到背诵助记模式' : mode === 'defense' ? '已切到答辩模式' : '已切到演讲提词模式', 'ok')
  }
  const hintMode = normalizeHintMode(config.hint_mode)
  const hintModeMeta = HINT_MODE_LIST.find((m) => m.id === hintMode) || HINT_MODE_LIST[0]
  const hintChars = Math.max(1, Math.min(60, Math.round(Number(config.hint_chars) || 16)))
  const speakerThreshold = Number(config.speaker_threshold) || 0.36
  const speakerLangAdaptive = !!(speakerState && speakerState.adaptive)
  const volumeRaw = Number(uiPrefs.whisperVolume)
  const volumeValue = Number.isFinite(volumeRaw) ? Math.max(0, Math.min(1, volumeRaw)) : 0.85
  const volumePct = Math.round(volumeValue * 100)
  const countdownRaw = Number(uiPrefs.startCountdown)
  const startCountdown = Number.isFinite(countdownRaw) ? Math.max(0, Math.min(10, Math.round(countdownRaw))) : 3
  const llmPrewarmed = ollama.prewarmed && !ollama.warming

  const speakerEffectiveThreshold = speakerState && speakerState.threshold != null
    ? Number(speakerState.threshold)
    : (speakerLangAdaptive ? speakerThreshold * 0.86 : speakerThreshold)
  const speakerStatusLabel = speakerState && speakerState.status
    ? ({ enrolling: '采集中', verifying: '校验中', verified: '已锁定本人', rejected: '疑似非本人' }[speakerState.status] || speakerState.status)
    : ''
  const speakerSim = speakerState && speakerState.last_similarity != null
    ? Number(speakerState.last_similarity).toFixed(2)
    : null

  const speakerStatusText = !speakerAvailable
    ? (speakerModel.error || '声纹模型未就绪')
    : !config.speaker_enabled
      ? '已关闭：所有人的声音都会进入识别'
      : speakerProfile.has_profile
        ? `已预录本人声纹（${speakerProfile.duration_seconds || 3}s），开场直接锁定，防主持人误录`
        : speakerState && speakerState.enrolled
          ? '本场已自动锁定你的声纹'
          : '未预录：已开启防开场误录，等你读到稿件正文后才会锁定声纹'

  return (
    <div className="sheet-overlay" onMouseDown={(e) => { if (e.target === e.currentTarget) onClose() }}>
      <aside className="settings-sheet" role="dialog" aria-label="耳语提词设置">
        <header className="sheet-head">
          <div>
            <span className="panel-kicker">偏好与模型</span>
            <h2>调成你的节奏</h2>
          </div>
          <button type="button" className="icon-btn" onClick={onClose} aria-label="关闭设置">
            <X size={18} />
          </button>
        </header>

        <div className="sheet-body">
          <section className="sheet-section ss-mode-banner">
            <div className="ss-mode-row">
              <div className="ss-mode-copy">
                <b>{proMode ? '专业调参模式' : '简洁模式（推荐普通同学）'}</b>
                <span>
                  {proMode
                    ? '已展开全部底层算法参数：KWS、声学融合、Schema、声纹阈值、重叠保护等均可调'
                    : '只保留场景、提醒节奏、音色与提词大脑。KWS / AEC3 / 声纹阈值 / 声学开关已自动收好'}
                </span>
              </div>
              <div className="ss-mode-pills" role="group" aria-label="设置显示模式">
                <button
                  type="button"
                  className={cx('ss-mode-pill', !proMode && 'is-on')}
                  onClick={() => switchSettingsMode(false)}
                  aria-pressed={!proMode}
                >简洁模式</button>
                <button
                  type="button"
                  className={cx('ss-mode-pill', proMode && 'is-on')}
                  onClick={() => switchSettingsMode(true)}
                  aria-pressed={proMode}
                >专业调参</button>
              </div>
            </div>
          </section>
          <section className="sheet-section">
            <div className="sheet-section-title">
              <BookOpen size={15} />
              <span>使用场景</span>
              <b>{sceneMode === 'defense' ? '答辩模式' : sceneMode === 'recite' ? '背诵助记' : '演讲提词'}</b>
            </div>
            <p className="sheet-hint">演讲提词适合看稿讲、卡顿补下一句；背诵助记会收起稿件，可按被动卡顿或主动语音方式递进提醒；答辩模式一键全程录音，结束后自动离线转写、声纹区分学生与评委，并结合答辩稿生成纠错后的结构化答辩纪要。</p>
            <div className="scene-mode-grid">
              <button
                type="button"
                className={cx('scene-mode-btn', sceneMode === 'speech' && 'is-on')}
                onClick={() => changeSceneMode('speech')}
              >
                <b>演讲 / 汇报提词</b>
                <span>看稿跟读，卡顿提示下一句</span>
              </button>
              <button
                type="button"
                className={cx('scene-mode-btn', sceneMode === 'defense' && 'is-on')}
                onClick={() => changeSceneMode('defense')}
              >
                <b>答辩模式</b>
                <span>全程录音、离线转写、声纹区分、智能纪要</span>
              </button>
              <button
                type="button"
                className={cx('scene-mode-btn', sceneMode === 'recite' && 'is-on')}
                onClick={() => changeSceneMode('recite')}
              >
                <b>背诵助记</b>
                <span>遮稿背诵，被动卡顿 / 主动语音提醒</span>
              </button>
            </div>
            {sceneMode === 'speech' ? (
              <>
                <div className="sheet-row">
                  <div>
                    <b>脱稿自测模式（演讲耳返教练）</b>
                    <span>{config.self_test ? '已开启：隐藏原句只给论点大纲，三信号识别卡壳并逐级提示，训练档案写入本地 training.db' : '关闭：常规跟读提词。开启后训练戴耳返自测，正式上场凭真本事脱稿'}</span>
                  </div>
                  <div className="seg-control">
                    <button type="button" className={cx(!config.self_test && 'is-on')} onClick={() => updateConfig({ self_test: false })}>关闭</button>
                    <button type="button" className={cx(!!config.self_test && 'is-on')} onClick={() => updateConfig({ self_test: true })}>开启自测</button>
                  </div>
                </div>
                {config.self_test ? (
                  <>
                    <div className="sheet-row">
                      <div><b>自测卡壳触发阈值</b><span>三信号（静音 / 水词填充 / 绕圈重复）达到该时长后给提示（水词与绕圈不受静音条件限制）</span></div>
                      <div className="seg-control">
                        {[1.2, 1.6, 2.2, 3.0].map((v) => (
                          <button key={v} type="button" className={cx(Math.abs(Number(config.self_test_stall_threshold || 1.6) - v) < 0.01 && 'is-on')} onClick={() => updateConfig({ self_test_stall_threshold: v })}>{v}s</button>
                        ))}
                      </div>
                    </div>
                    <div className="sheet-row">
                      <div><b>防依赖提示阶梯</b><span>先思路大纲 → 关键词槽位 → 短桥接 → 半句骨架 → 原句兜底，配合策略自学习</span></div>
                      <div className="seg-control">
                        <button type="button" className={cx(config.self_test_ladder !== false && 'is-on')} onClick={() => updateConfig({ self_test_ladder: true })}>开启</button>
                        <button type="button" className={cx(config.self_test_ladder === false && 'is-on')} onClick={() => updateConfig({ self_test_ladder: false })}>关闭</button>
                      </div>
                    </div>
                    <div className="sheet-row">
                      <div><b>老师/非讲者说话自动闭耳语</b><span>声纹判定非本人时立即停耳语、不推进稿本，并把提问离线转写进问答资产</span></div>
                      <div className="seg-control">
                        <button type="button" className={cx(config.self_test_teacher_close !== false && 'is-on')} onClick={() => updateConfig({ self_test_teacher_close: true })}>开启</button>
                        <button type="button" className={cx(config.self_test_teacher_close === false && 'is-on')} onClick={() => updateConfig({ self_test_teacher_close: false })}>关闭</button>
                      </div>
                    </div>
                    <div className="sheet-row">
                      <div><b>提示策略自学习</b><span>根据历史接回成功率自动偏好更有效的提示方式（ε-greedy 少量探索）</span></div>
                      <div className="seg-control">
                        <button type="button" className={cx(config.self_test_auto_policy !== false && 'is-on')} onClick={() => updateConfig({ self_test_auto_policy: true })}>开启</button>
                        <button type="button" className={cx(config.self_test_auto_policy === false && 'is-on')} onClick={() => updateConfig({ self_test_auto_policy: false })}>关闭</button>
                      </div>
                    </div>
                  </>
                ) : null}
                <div className="sheet-row">
                  <div><b>本人开口插话即停（barge-in）</b><span>耳语播报中你直接接话时立即停播并继续录入对齐，同时自动防耳语回声自打断</span></div>
                  <div className="seg-control">
                    <button type="button" className={cx(config.barge_in_enabled !== false && 'is-on')} onClick={() => updateConfig({ barge_in_enabled: true })}>开启</button>
                    <button type="button" className={cx(config.barge_in_enabled === false && 'is-on')} onClick={() => updateConfig({ barge_in_enabled: false })}>关闭</button>
                  </div>
                </div>
                <div className="sheet-row">
                  <div><b>局部滑动解码热词</b><span>只向 ASR 解码注入当前句附近术语与人工纠错词，减少远处无关热词干扰</span></div>
                  <div className="seg-control">
                    <button type="button" className={cx(!!config.local_hotwords && 'is-on')} onClick={() => updateConfig({ local_hotwords: true })}>开启</button>
                    <button type="button" className={cx(!config.local_hotwords && 'is-on')} onClick={() => updateConfig({ local_hotwords: false })}>关闭</button>
                  </div>
                </div>
                <div className="sheet-row">
                  <div><b>对齐防误跳二次确认</b><span>跨句跳段须新语音证据二次确认并输出候选置信差，降低相似句误跳</span></div>
                  <div className="seg-control">
                    <button type="button" className={cx(!!config.align_strict_jump && 'is-on')} onClick={() => updateConfig({ align_strict_jump: true })}>开启</button>
                    <button type="button" className={cx(!config.align_strict_jump && 'is-on')} onClick={() => updateConfig({ align_strict_jump: false })}>关闭</button>
                  </div>
                </div>
              </>
            ) : null}
            {sceneMode === 'recite' ? (
              <>
                <div className="sheet-row">
                  <div>
                    <b>背诵提醒方式</b>
                    <span>
                      {reciteActiveReminder
                        ? '主动提醒：停顿时不自动出声，只有说「小爱同学，提醒」才提示接下来未背诵的部分'
                        : '被动提醒：停顿超过阈值自动递进提示，也可说「小爱同学，提醒」'}
                    </span>
                  </div>
                  <div className="seg-control">
                    <button
                      type="button"
                      className={cx(reciteReminderMode === 'passive' && 'is-on')}
                      onClick={() => updateConfig({ recite_reminder_mode: 'passive' })}
                    >
                      被动提醒
                    </button>
                    <button
                      type="button"
                      className={cx(reciteReminderMode === 'active' && 'is-on')}
                      onClick={() => updateConfig({ recite_reminder_mode: 'active' })}
                    >
                      主动提醒
                    </button>
                  </div>
                </div>
                <div className="sheet-row">
                  <div>
                    <b>提示策略</b>
                    <span>
                      {reciteStrategy === 'coach'
                        ? '记忆教练：先留思考时间逼大脑回忆，卡壳再按「语义线索 → 首字引子 → 完整句」逐级给，不直接报答案'
                        : '经典直提：按固定字数给字词引子（首字引子 → 补充更多 → 完整句）'}
                    </span>
                  </div>
                  <div className="seg-control">
                    <button
                      type="button"
                      className={cx(reciteStrategy === 'coach' && 'is-on')}
                      onClick={() => updateConfig({ recite_strategy: 'coach' })}
                    >
                      记忆教练
                    </button>
                    <button
                      type="button"
                      className={cx(reciteStrategy === 'legacy' && 'is-on')}
                      onClick={() => updateConfig({ recite_strategy: 'legacy' })}
                    >
                      经典直提
                    </button>
                  </div>
                </div>
                {reciteStrategy === 'coach' ? (
                  <>
                    <div className="sheet-row">
                      <div>
                        <b>评测标准</b>
                        <span>
                          {reciteEvalMode === 'strict'
                            ? '严格逐字：按原句字句吻合度评分，适合古诗词、法条、定义原文'
                            : '语义得分点：允许换说法，按关键意思要点是否讲到评分，适合思政与专业课'}
                        </span>
                      </div>
                      <div className="seg-control">
                        <button
                          type="button"
                          className={cx(reciteEvalMode === 'key_points' && 'is-on')}
                          onClick={() => updateConfig({ recite_eval_mode: 'key_points' })}
                        >
                          得分点
                        </button>
                        <button
                          type="button"
                          className={cx(reciteEvalMode === 'strict' && 'is-on')}
                          onClick={() => updateConfig({ recite_eval_mode: 'strict' })}
                        >
                          逐字
                        </button>
                      </div>
                    </div>
                    <div className="sheet-row">
                      <div>
                        <b>结束后大模型综合评分</b>
                        <span>整篇背诵结束后，由本地 Qwen 阅读你实际说出的整篇转写，给出总分、四维小分、总评与优先重背清单</span>
                      </div>
                      <Switch
                        checked={config.recite_llm_score !== false}
                        onChange={(v) => updateConfig({ recite_llm_score: v })}
                      />
                    </div>
                  </>
                ) : null}
                <div className="sheet-row">
                  <div>
                    <b>背诵时遮住稿件</b>
                    <span>提词台与左侧稿本会模糊遮住，按记忆往下背；需要看稿可随时点「显示稿件」</span>
                  </div>
                  <Switch checked={uiPrefs.reciteVeil !== false} onChange={(v) => updateUiPrefs({ reciteVeil: v })} />
                </div>
              </>
            ) : null}

            <div className="sheet-row" style={{ marginTop: 14 }}>
              <div>
                <b>首次开讲倒计时</b>
                <span>点击开始后先显示并语音播报倒计时，再自动开启麦克风；每次重新开讲都会生效，0 秒为立即开始（倒计时中可按 Esc 取消）</span>
              </div>
              <b>{startCountdown} 秒</b>
            </div>
            <input
              type="range"
              className="range range-orange"
              min="0"
              max="10"
              step="1"
              value={startCountdown}
              onChange={(e) => updateUiPrefs({ startCountdown: Math.max(0, Math.min(10, Math.round(Number(e.target.value) || 0))) })}
              aria-label="首次开讲倒计时"
            />
            <div className="range-ticks">
              <span>0 秒 立即开始</span>
              <span>3 秒 推荐</span>
              <span>10 秒 从容准备</span>
            </div>
          </section>

          <section className="sheet-section">
            <div className="sheet-section-title">
              <Gauge size={15} />
              <span>
                {reciteActiveReminder
                  ? '主动提醒'
                  : reciteCoachActive ? '思考保护' : (sceneMode === 'recite' ? '卡顿触发' : '耳语触发')}
              </span>
              <b>{reciteActiveReminder ? '仅语音触发' : `${threshold.toFixed(1)} 秒`}</b>
            </div>
            <p className="sheet-hint">
              {reciteActiveReminder
                ? '主动提醒已开启：停顿时不会自动出声；只有说「小爱同学，提醒」才会提示接下来未背诵的部分。阈值在切回被动提醒后生效。'
                : reciteCoachActive
                  ? '停顿时先留出这段思考时间让你主动回忆（说「嗯 / 那个 / 怎么说」等犹豫词还会自动延长保护），仍接不上再按提示策略递进耳语。'
                  : '连续这么久没有匹配到新词，才判定为卡壳。讲者故意停顿可以点头停一下，不会被打扰。'}
            </p>
            <input
              type="range"
              className="range range-orange"
              min="1.0"
              max={reciteCoachActive ? '6.0' : '2.5'}
              step="0.1"
              value={Math.min(threshold, reciteCoachActive ? 6.0 : 2.5)}
              disabled={reciteActiveReminder}
              onChange={(e) => updateConfig({ threshold: Number(e.target.value) })}
              aria-label={reciteCoachActive ? '思考保护时长' : '卡顿阈值'}
            />
            <div className="range-ticks" style={reciteActiveReminder ? { opacity: 0.45 } : undefined}>
              {reciteCoachActive ? (
                <>
                  <span>1.0s 更敏感</span>
                  <span>2.0s 默认</span>
                  <span>4.0s 从容</span>
                  <span>6.0s 深思考</span>
                </>
              ) : (
                <>
                  <span>1.0s 更敏感</span>
                  <span>2.0s 推荐</span>
                  <span>2.5s 更克制</span>
                </>
              )}
            </div>

            <div className="sheet-row">
              <div>
                <b>提示模式{sceneMode === 'recite' ? '（仅演讲提词）' : ''}</b>
                <span>{sceneMode === 'recite' ? '背诵模式使用专属递进提示，这里的选择会在切回演讲时生效' : hintModeMeta.desc}</span>
              </div>
            </div>
            <div className={cx('hint-mode-grid', sceneMode === 'recite' && 'is-dimmed')}>
              {HINT_MODE_LIST.map((m) => (
                <button
                  type="button"
                  key={m.id}
                  className={cx('hint-mode-btn', hintMode === m.id && 'is-on')}
                  onClick={() => updateConfig({ hint_mode: m.id })}
                >
                  {m.label}
                </button>
              ))}
            </div>

            {hintModeMeta.slider ? (
              <div className="sheet-slider-block">
                <div className="sheet-slider-head">
                  <b>{hintModeMeta.sliderTitle}</b>
                  <label className="hint-chars-custom">
                    <input
                      type="number"
                      min="1"
                      max="60"
                      step="1"
                      value={hintChars}
                      onChange={(e) => {
                        const raw = Number(e.target.value)
                        if (!Number.isFinite(raw)) return
                        updateConfig({ hint_chars: Math.max(1, Math.min(60, Math.round(raw))) })
                      }}
                      aria-label="自定义固定提示字数"
                    />
                    <span>字 / 词</span>
                  </label>
                </div>
                <input
                  type="range"
                  className="range range-orange"
                  min="1"
                  max="60"
                  step="1"
                  value={hintChars}
                  onChange={(e) => updateConfig({ hint_chars: Number(e.target.value) })}
                  aria-label={hintModeMeta.sliderTitle}
                />
                <div className="range-ticks">
                  <span>1 极简</span>
                  <span>16 推荐</span>
                  <span>60 完整</span>
                </div>
                <p className="sheet-hint">{hintModeMeta.sliderHint}</p>
              </div>
            ) : null}

            <div className="sheet-row">
              <div>
                <b>同一句最多提醒</b>
                <span>
                  {reciteCoachActive
                    ? (Number(config.repeat_limit) <= 1
                      ? '记忆教练：思考保护后首次卡壳直接给首字引子'
                      : Number(config.repeat_limit) === 2
                        ? '记忆教练：第 1 次给语义线索，第 2 次给完整句兜底'
                        : '记忆教练：语义线索（意思提示不露原词）→ 首字引子 → 完整句（推荐）')
                    : sceneMode === 'recite'
                      ? (Number(config.repeat_limit) <= 1
                        ? '背诵：直接提示完整句'
                        : Number(config.repeat_limit) === 2
                          ? '背诵：第 1 次给首字引子，第 2 次补完整句'
                          : '背诵：首字引子 → 补充更多 → 完整句')
                      : '超过次数后，等你自己接上或说「跳过」'}
                </span>
              </div>
              <div className="seg-control">
                {[1, 2, 3].map((n) => (
                  <button
                    type="button"
                    key={n}
                    className={cx(Number(config.repeat_limit) === n && 'is-on')}
                    onClick={() => updateConfig({ repeat_limit: n })}
                  >
                    {n} 次
                  </button>
                ))}
              </div>
            </div>

            <div className="sheet-row">
              <div>
                <b>允许耳语提示</b>
                <span>关掉后只跟踪讲述、不出声，适合先彩排走位</span>
              </div>
              <Switch checked={!!config.whisper_enabled} onChange={(v) => updateConfig({ whisper_enabled: v })} />
            </div>
            <div className="sheet-row">
              <div>
                <b>自动播放耳语</b>
                <span>关掉后只在右侧显示提示文字，点重播才出声</span>
              </div>
              <Switch checked={!!uiPrefs.autoWhisper} onChange={(v) => updateUiPrefs({ autoWhisper: v })} />
            </div>
          </section>

          {proMode && (
          <section className="sheet-section" id="sheet-section-pro-algo">
            <div className="sheet-section-title">
              <Gauge size={15} />
              <span>声学与大模型底层增强</span>
              <b>v2.0.0</b>
            </div>
            <p className="sheet-hint">
              WebRTC AEC3（桌面端）消除外放回声并支持双讲插话；KWS 独立声学通道不依赖 ASR 文本即可命中口令；重叠保护在老师/多人同讲时自动闭耳语；情绪与融合特征只作参考，不做硬触发。
            </p>
            <div className="sheet-row">
              <div>
                <b>KWS 独立关键词快通道</b>
                <span>旁路 ASR 直检「我的演讲到此结束」「小爱同学」，边播报边识别也不漏触发</span>
              </div>
              <Switch checked={config.kws_enabled !== false} onChange={(v) => updateConfig({ kws_enabled: v })} />
            </div>
            <div style={{ margin: '6px 0 10px 0' }}>
              <input
                type="text"
                value={kwsDraft}
                placeholder="自定义口令（建议4字以上，逗号分隔）：重来一次,跳过这句"
                onChange={(e) => setKwsDraft(e.target.value)}
                onBlur={() => updateConfig({ kws_custom_keywords: kwsDraft.trim() })}
                onKeyDown={(e) => { if (e.key === 'Enter') e.currentTarget.blur() }}
                style={{ width: '100%', boxSizing: 'border-box', padding: '7px 10px', borderRadius: 8, border: '1px solid rgba(0,0,0,.14)', fontSize: 12.5 }}
                aria-label="自定义KWS关键词"
              />
              <small style={{ display: 'block', marginTop: 4, color: 'rgba(0,0,0,.52)' }}>
                2 字极短词在开放词表 KWS 中检出率偏低，建议 4 字及以上；失焦或回车保存
              </small>
            </div>
            <div className="sheet-row">
              <div>
                <b>声学-文本融合卡壳判定</b>
                <span>融合语气迟疑、停顿比与容错水词分析，降低把「那个/就是」误判为正常讲述的概率</span>
              </div>
              <Switch checked={config.stall_fusion_enabled !== false} onChange={(v) => updateConfig({ stall_fusion_enabled: v })} />
            </div>
            <div className="sheet-row">
              <div>
                <b>重叠语音保护（师生同讲闭耳语）</b>
                <span>pyannote 检测两人同时说话立即闭耳语并优先收录老师提问</span>
              </div>
              <Switch checked={config.overlap_guard_enabled !== false} onChange={(v) => updateConfig({ overlap_guard_enabled: v })} />
            </div>
            <div className="sheet-row">
              <div>
                <b>SenseVoice 情绪与事件参考</b>
                <span>离线声学识别语气情绪与语速软参考，在脱稿自测舞台显示（粗粒度参考不作硬触发）</span>
              </div>
              <Switch checked={config.sensevoice_enabled !== false} onChange={(v) => updateConfig({ sensevoice_enabled: v })} />
            </div>
            <div className="sheet-row">
              <div>
                <b>大模型输出与回声</b>
                <span>精炼关键词 / 搭档卡 / 复盘建议 / 整篇评分已启用 Ollama JSON Schema 约束解码 + 语义护栏双层校验；桌面端回声模式默认 WebRTC AEC3（设置「回声消除」中可切回 NLMS）</span>
              </div>
            </div>
          </section>
          )}

          <section className="sheet-section">
            <div className="sheet-section-title">
              <Headphones size={15} />
              <span>耳语音色与听感</span>
              <button
                type="button"
                className="btn btn-sm btn-ghost sheet-mini-btn"
                onClick={() => handlePreview(config.voice, config.speed)}
                disabled={previewing}
              >
                {previewing ? <Loader2 size={13} className="spin" /> : <Play size={13} />}
                试听当前
              </button>
            </div>
            <div className="voice-grid">
              {voices.map((v) => {
                const meta = VOICES.find((x) => x.id === v.id) || { desc: '' }
                const on = config.voice === v.id
                return (
                  <button
                    type="button"
                    key={v.id}
                    className={cx('voice-card', on && 'is-on')}
                    onClick={() => updateConfig({ voice: v.id })}
                  >
                    <span className="voice-radio">{on ? <Check size={12} /> : null}</span>
                    <span className="voice-copy">
                      <b>{v.name}</b>
                      <em>{v.style} · {v.id}</em>
                      <small>{meta.desc}</small>
                    </span>
                  </button>
                )
              })}
            </div>

            <div className="sheet-row">
              <div>
                <b>语速</b>
                <span>耳语版通常比正常语速略慢一点更清楚</span>
              </div>
              <div className="seg-control">
                {SPEEDS.map((s) => (
                  <button
                    type="button"
                    key={s.v}
                    className={cx(Number(config.speed) === s.v && 'is-on')}
                    onClick={() => updateConfig({ speed: s.v })}
                  >
                    {s.label}
                  </button>
                ))}
              </div>
            </div>

            <div className="sheet-slider-block">
              <div className="sheet-slider-head">
                <b>耳语音量</b>
                <span>{volumePct === 0 ? '已静音（M 恢复）' : `${volumePct}%`}</span>
              </div>
              <input
                type="range"
                className="range range-orange"
                min="0"
                max="1.0"
                step="0.05"
                value={volumeValue}
                onChange={(e) => updateUiPrefs({ whisperVolume: Number(e.target.value) })}
                aria-label="耳语音量"
              />
            </div>

            <div className="sheet-row">
              <div>
                <b>声道分配（单耳耳返）</b>
                <span>戴双耳时可只让一只耳听提词，另一只耳听现场</span>
              </div>
              <div className="seg-control">
                {PANS.map((p) => (
                  <button
                    type="button"
                    key={p.v}
                    className={cx((uiPrefs.whisperPan || 'both') === p.v && 'is-on')}
                    onClick={() => updateUiPrefs({ whisperPan: p.v })}
                  >
                    {p.label}
                  </button>
                ))}
              </div>
            </div>

            <div className="sheet-device-box">
              <div className="sheet-device-head">
                <b>本地麦克风与耳机设备</b>
                <button
                  type="button"
                  className="btn btn-sm btn-ghost sheet-mini-btn"
                  onClick={() => loadDevices(!devices.hasLabels)}
                  disabled={loadingDevices}
                >
                  {loadingDevices ? <Loader2 size={12} className="spin" /> : <RefreshCw size={12} />}
                  {devices.hasLabels ? '刷新设备列表' : '授权读取本地麦克风'}
                </button>
              </div>
              <p className="sheet-hint" style={{ margin: '0 0 8px' }}>
                {devices.hasLabels
                  ? `已检测到 ${devices.inputs.length} 个本地麦克风；切换后即时生效（正在收音时自动无缝热切换），普通演讲、背诵和答辩模式共用此选择。`
                  : '浏览器首次需点击右上角「授权读取本地麦克风」后才能列出本机全部麦克风名称并自由指定。'}
              </p>
              <label className="sheet-select-field">
                <span><Mic size={12} /> 收音麦克风</span>
                <select
                  value={uiPrefs.micDeviceId || ''}
                  onChange={(e) => updateUiPrefs({ micDeviceId: e.target.value })}
                >
                  <option value="">跟随系统默认麦克风</option>
                  {uiPrefs.micDeviceId && !devices.inputs.some((d) => d.deviceId === uiPrefs.micDeviceId) ? (
                    <option value={uiPrefs.micDeviceId}>已选麦克风（点右上角刷新查看名称）</option>
                  ) : null}
                  {devices.inputs.map((d) => (
                    <option key={d.deviceId} value={d.deviceId}>{d.label}</option>
                  ))}
                </select>
              </label>
              <label className="sheet-select-field">
                <span><Headphones size={12} /> 耳语输出耳机</span>
                <select
                  value={uiPrefs.outputDeviceId || ''}
                  onChange={(e) => updateUiPrefs({ outputDeviceId: e.target.value })}
                  disabled={!devices.canSetSinkId}
                >
                  <option value="">
                    {devices.canSetSinkId ? '跟随系统默认输出' : '当前浏览器不支持切换输出设备'}
                  </option>
                  {uiPrefs.outputDeviceId && !devices.outputs.some((d) => d.deviceId === uiPrefs.outputDeviceId) ? (
                    <option value={uiPrefs.outputDeviceId}>已选输出设备（点右上角刷新查看名称）</option>
                  ) : null}
                  {devices.outputs.map((d) => (
                    <option key={d.deviceId} value={d.deviceId}>{d.label}</option>
                  ))}
                </select>
              </label>
            </div>
          </section>

          {proMode && (
          <section className="sheet-section" id="sheet-section-speaker-gate">
            <div className="sheet-section-title">
              <ShieldCheck size={15} />
              <span>声纹门控</span>
              <b>{speakerAvailable ? (config.speaker_enabled ? `${speakerEffectiveThreshold.toFixed(2)}${speakerLangAdaptive ? ' 自适应' : ''}` : '已关闭') : '未就绪'}</b>
            </div>
            <p className="sheet-hint">{speakerStatusText}</p>
            {speakerAvailable && config.speaker_enabled && speakerState ? (
              <div className="speaker-live-status">
                <span className={cx('speaker-status-pill', speakerState.status === 'verified' && 'is-ok', speakerState.status === 'rejected' && 'is-bad')}>
                  {speakerStatusLabel || '待机'}
                </span>
                <span>当前阈值 <b>{speakerEffectiveThreshold.toFixed(2)}</b>{speakerLangAdaptive ? `（英文自适应 ×0.86，基础 ${speakerThreshold.toFixed(2)}）` : ''}</span>
                {speakerSim ? <span>最近相似度 <b>{speakerSim}</b></span> : null}
                {speakerLangAdaptive ? <span className="speaker-adapt-note">擦边相似只视为本半句不确定，不回滚已读进度</span> : null}
              </div>
            ) : null}

            <div className="sheet-row">
              <div>
                <b>只听讲者本人（过滤旁人/评委）</b>
                <span>非讲者声音不会推进进度，避免插话误触发</span>
              </div>
              <Switch
                checked={!!config.speaker_enabled && speakerAvailable}
                disabled={!speakerAvailable}
                onChange={(v) => updateConfig({ speaker_enabled: v })}
              />
            </div>

            {speakerAvailable && config.speaker_enabled ? (
              <>
                <div className="sheet-slider-block">
                  <div className="sheet-slider-head">
                    <b>声纹匹配阈值</b>
                    <span>{speakerThreshold.toFixed(2)}</span>
                  </div>
                  <input
                    type="range"
                    className="range range-orange"
                    min="0.22"
                    max="0.55"
                    step="0.02"
                    value={speakerThreshold}
                    onChange={(e) => updateConfig({ speaker_threshold: Number(e.target.value) })}
                    aria-label="声纹匹配阈值"
                  />
                  <div className="range-ticks">
                    <span>0.22 宽松（不易误拒）</span>
                    <span>0.36 推荐</span>
                    <span>0.55 严格（强过滤）</span>
                  </div>
                </div>

                <div className="speaker-enroll-card">
                  <div className="speaker-enroll-copy">
                    <b>上台前预录 3 秒本人声纹（防开场误录主持人）</b>
                    <span>
                      {enrolling
                        ? '请对着耳机正常朗读：「各位老师好，下面开始我的汇报……」'
                        : (speakerProfile.has_profile
                          ? '已保存在本机 data/speaker_profile.json，开场即刻生效'
                          : '不预录也能用：系统会等你读到稿件正文后再自动锁定本人声纹')}
                    </span>
                  </div>
                  {enrolling ? (
                    <div className="speaker-enroll-meter">
                      <div className="speaker-enroll-track">
                        <i style={{ width: `${Math.round(enrollProgress * 100)}%` }} />
                      </div>
                      <span className="speaker-enroll-lv">
                        <i style={{ width: `${Math.round(enrollLevel * 100)}%` }} />
                      </span>
                    </div>
                  ) : null}
                  <div className="speaker-enroll-actions">
                    <button
                      type="button"
                      className="btn btn-sm btn-primary"
                      onClick={handleEnrollSpeaker}
                      disabled={enrolling}
                    >
                      {enrolling ? <Loader2 size={13} className="spin" /> : <Mic size={13} />}
                      {enrolling ? `录制中 ${Math.max(1, Math.ceil((1 - enrollProgress) * 3))}s…` : (speakerProfile.has_profile ? '重新录制 3 秒声纹' : '预录 3 秒声纹')}
                    </button>
                    {speakerProfile.has_profile ? (
                      <button
                        type="button"
                        className="btn btn-sm btn-ghost"
                        onClick={handleClearSpeakerProfile}
                        disabled={clearingProfile || enrolling}
                      >
                        <Trash2 size={13} /> 清除档案
                      </button>
                    ) : null}
                    {sessionStarted && onRememberSpeaker ? (
                      <button
                        type="button"
                        className="btn btn-sm btn-ghost"
                        onClick={() => onRememberSpeaker()}
                        disabled={enrolling}
                        title="讲稿语言切换、换麦或嗓音变化导致声纹误拒时，点这里重新采集本场声纹"
                      >
                        <ShieldCheck size={13} /> 重新记住我的声音
                      </button>
                    ) : null}
                    {sessionStarted && onResetSpeaker ? (
                      <button
                        type="button"
                        className="btn btn-sm btn-quiet"
                        onClick={() => { onResetSpeaker(!!speakerProfile.has_profile); notify('已重置本场声纹状态', 'ok') }}
                        disabled={enrolling}
                      >
                        <RotateCcw size={13} /> 重置本场
                      </button>
                    ) : null}
                  </div>
                </div>
              </>
            ) : null}
          </section>
          )}

          <section className="sheet-section">
            <div className="sheet-section-title">
              <Sparkles size={15} />
              <span>提词大脑</span>
              <button
                type="button"
                className="btn btn-sm btn-ghost sheet-mini-btn"
                onClick={handleRefreshLlm}
                disabled={refreshing}
              >
                {refreshing ? <Loader2 size={13} className="spin" /> : <RefreshCw size={13} />}
                刷新状态
              </button>
            </div>
            <p className="sheet-hint">选「灵魂搭档」后，核心提词不再照念原稿：大模型提前把每句加工成画面线索、思路引子、口语接话和救场圆场句并预合成语音；卡顿时像真人搭档一样根据你卡了几次、讲到哪了在耳边递话。「智能提句 / 精炼关键词 / 原句直提」保留原逻辑。</p>

            <div className="brain-list">
              <button
                type="button"
                className={cx('brain-card brain-card-hero', config.llm_mode === 'brain' && 'is-on')}
                onClick={() => updateConfig({ llm_mode: 'brain' })}
              >
                <span className="brain-icon"><HeartHandshake size={16} /></span>
                <span className="brain-copy">
                  <b>提词大脑 · 灵魂搭档（不照念原稿 · 有灵魂的提醒）</b>
                  <small>
                    {llmReady
                      ? '像懂你的搭档在耳边递话：忘词给画面钩子、卡壳顺思路、反复接不上帮你圆场；提前备课并预合成语音，卡顿即说零等待'
                      : '未检测到本地大模型：先用非逐字要点搭档卡兜底，模型上线后自动升级为 Qwen 备课'}
                  </small>
                </span>
                <span className={cx('brain-dot', llmReady && 'is-ready')} />
              </button>
              <button
                type="button"
                className={cx('brain-card', config.llm_mode === 'auto' && 'is-on')}
                onClick={() => updateConfig({ llm_mode: 'auto' })}
              >
                <span className="brain-icon"><Sparkles size={16} /></span>
                <span className="brain-copy">
                  <b>智能提句（Ollama · {ollama.model || 'qwen2.5:3b'}）</b>
                  <small>
                    {ollama.available
                      ? (ollama.warming ? '模型正在预热中，热身后约 200ms 出声' : (llmPrewarmed ? '本地模型已就绪并预热，断网也能用' : '本地模型在线，首次调用会稍慢'))
                      : '未检测到 Ollama，将自动使用原句直提'}
                  </small>
                </span>
                <span className={cx('brain-dot', ollama.available && 'is-ready')} />
              </button>
              <button
                type="button"
                className={cx('brain-card', config.llm_mode === 'condensed' && 'is-on')}
                onClick={() => updateConfig({ llm_mode: 'condensed' })}
              >
                <span className="brain-icon"><Sparkles size={16} /></span>
                <span className="brain-copy">
                  <b>精炼关键词（LLM 提前按段落生成）</b>
                  <small>
                    {llmReady
                      ? '开讲前把每句压成关键词，例如「山河破碎，仁人志士，义无反顾」；卡顿时直接提示，未生成时回退原句'
                      : '未检测到可用模型，将自动回退原句直提'}
                  </small>
                </span>
                <span className={cx('brain-dot', llmReady && 'is-ready')} />
              </button>
              {llm && llm.api && llm.api.available ? (
                <button
                  type="button"
                  className={cx('brain-card', config.llm_mode === 'api' && 'is-on')}
                  onClick={() => updateConfig({ llm_mode: 'api' })}
                >
                  <span className="brain-icon"><CloudIcon /></span>
                  <span className="brain-copy">
                    <b>云端 API 模型（{llm.api.model || 'OpenAI 兼容'}）</b>
                    <small>已在 .env 中配置，按配置的接口调用</small>
                  </span>
                  <span className="brain-dot is-ready" />
                </button>
              ) : null}
              <button
                type="button"
                className={cx('brain-card', config.llm_mode === 'script' && 'is-on')}
                onClick={() => updateConfig({ llm_mode: 'script' })}
              >
                <span className="brain-icon"><Zap size={16} /></span>
                <span className="brain-copy">
                  <b>原句直提（不经过大模型）</b>
                  <small>直接从原稿里截出紧接其后的文字，配合前瞻缓存 &lt;50ms 出声</small>
                </span>
              </button>
            </div>
            {config.llm_mode === 'brain' ? (
              <div className="brain-subpanel">
                <div className="brain-sub-head">
                  <b>搭档人设 · 决定你刚卡壳时怎么点你</b>
                  <span>切换即时生效，不用重新备课</span>
                </div>
                <div className="seg-control brain-persona-seg">
                  {BRAIN_PERSONAS.map((p) => (
                    <button
                      key={p.id}
                      type="button"
                      className={cx(config.brain_persona === p.id && 'is-on')}
                      onClick={() => updateConfig({ brain_persona: p.id })}
                    >
                      {p.label}
                    </button>
                  ))}
                </div>
                <p className="brain-persona-desc">
                  {(BRAIN_PERSONAS.find((p) => p.id === config.brain_persona) || BRAIN_PERSONAS[0]).desc}
                </p>
                <div className="sheet-row">
                  <div>
                    <b>允许「意思到了就行」的口语接话</b>
                    <span>第二次还没接上时，给一句意思与原稿一致、但更好说出口的表达，不死磕原文字</span>
                  </div>
                  <Switch
                    checked={config.brain_paraphrase_ok !== false}
                    onChange={(v) => updateConfig({ brain_paraphrase_ok: v })}
                  />
                </div>
                <div className="sheet-row">
                  <div>
                    <b>冷场救场圆场句</b>
                    <span>同一句反复接不上或手动喊「提示一下」时，给一句自然过渡话，把冷场变成刻意的停顿强调</span>
                  </div>
                  <Switch
                    checked={config.brain_rescue_ok !== false}
                    onChange={(v) => updateConfig({ brain_rescue_ok: v })}
                  />
                </div>
                <div className="brain-prep-status">
                  {brainStatus && Number(brainStatus.total) > 0
                    ? (brainStatus.running
                      ? `搭档备课中：已写好 ${brainStatus.ready || 0}/${brainStatus.total} 句（${brainStatus.model || 'Qwen'}），已备好的句子即刻生效`
                      : (Number(brainStatus.ready) > 0
                        ? `搭档提词卡已就绪 ${brainStatus.ready}/${brainStatus.total}（${brainStatus.model || 'Qwen'}），其余句用要点提示补位` 
                        : '搭档提词卡备课中：当前先用本地非逐字要点卡兜底，Qwen 写好后自动替换并预合成'))
                    : '开讲后自动后台备课搭档提词卡，并把常用提示提前合成好语音'}
                </div>
                {sceneMode === 'recite' ? (
                  <p className="brain-boundary-hint" style={{ color: '#c2410c', fontWeight: 600 }}>
                    当前为背诵模式：灵魂搭档已接管卡壳提醒，忘词时给画面线索与思路点拨，不再蹦「前 3 字原句」。若想用「首字引子→完整句」记忆阶梯，可切回上方其他提词方式。
                  </p>
                ) : null}
                <p className="brain-boundary-hint">搭档会判断：这句是否已讲了大半（只接后半句落点）、你是否顺着意思跳到了后面（直接顺接新位置）、卡了几次（决定轻点还是救场）。适用范围：演讲、陈述与背诵均生效（显式选中即接管核心提词）。</p>
              </div>
            ) : null}
          </section>

          <section className="sheet-section">
            <div className="sheet-section-title">
              <Sparkles size={15} />
              <span>语音助手「小爱同学」</span>
              <b>唤醒词</b>
            </div>
            <p className="sheet-hint">开口说「小爱同学 + 指令」，助手会口头回应并自动定位。不需要唤醒词的老指令（跳过 / 重来 / 停）仍然兼容。</p>
            <div className="assistant-cmd-grid">
              <span><b>重新开始</b>从第一句重新讲 / 背</span>
              <span><b>从第二段开始</b>按段落序号定位</span>
              <span><b>从「研究背景」开始</b>按内容关键词定位</span>
              <span><b>提示一下 / 提醒</b>立刻提示接下来未背诵的部分；背诵主动模式下唯一语音触发方式</span>
              <span><b>下一句 / 上一句</b>手动跳过或回退</span>
              <span><b>重来这句</b>回到当前句开头</span>
              <span><b>暂停</b>暂停监听并收起耳语</span>
            </div>
            <p className="sheet-hint">用「小爱同学，暂停」暂停后麦克风保持待机监听，说「小爱同学，继续」「小爱同学，从第三段开始」或「小爱同学，提示一下」会自动恢复；手动按空格 / 点「暂停」才会真正关闭麦克风，需要用空格或按钮恢复。</p>
          </section>

          <section className="sheet-section">
            <div className="sheet-section-title">
              <SlidersHorizontal size={15} />
              <span>运行与演示</span>
            </div>
            <div className="sheet-row">
              <div>
                <b>演示模式（不占用麦克风）</b>
                <span>在提词台注入「讲一句 / 跳稿 / 改口 / 语音指令」，模拟真实收音。答辩彩排与投屏演示时打开</span>
              </div>
              <Switch checked={!!uiPrefs.demoMode} onChange={(v) => updateUiPrefs({ demoMode: v })} />
            </div>
            {uiPrefs.demoMode ? (
              <div className="sheet-callout">
                <Cpu size={15} />
                <p>演示模式下不会请求麦克风权限，音频采集不会启动；切回真实模式后重新点「开始提词」即可。</p>
              </div>
            ) : null}
          </section>

          <section className="sheet-section">
            <div className="sheet-section-title">
              <Layers size={15} />
              <span>本地链路与缓存</span>
            </div>
            <div className="model-grid">
              <div className="model-cell">
                <i className={cx('model-dot', models.asr && (models.asr.asr_ready || models.asr.ready) && 'is-ready')} />
                <div><b>流式 ASR</b><span>{models.asr ? (models.asr.asr_model || models.asr.name || 'Zipformer 中文流式') : '加载中'}</span></div>
              </div>
              <div className="model-cell">
                <i className={cx('model-dot', models.vad && models.vad.ready && 'is-ready')} />
                <div><b>VAD 断句</b><span>Silero VAD · 512 帧</span></div>
              </div>
              <div className="model-cell">
                <i className={cx('model-dot', models.tts && models.tts.available && 'is-ready')} />
                <div><b>耳语 TTS</b><span>{models.tts && models.tts.available ? (models.tts.engine || '神经语音 · 本地离线') : '浏览器 speechSynthesis 兜底'}</span></div>
              </div>
              <div className="model-cell">
                <i className={cx('model-dot', ollama.available && 'is-ready')} />
                <div><b>提词 LLM</b><span>{ollama.available ? `Ollama · ${ollama.model}` : '未连接，原句兜底'}</span></div>
              </div>
              <div className="model-cell">
                <i className={cx('model-dot', speakerAvailable && config.speaker_enabled && 'is-ready')} />
                <div><b>声纹门控</b><span>{speakerAvailable ? (speakerProfile.has_profile ? '预录声纹已就绪' : '3D-Speaker 自动防误录') : '未启用'}</span></div>
              </div>
              <div className="model-cell">
                <i className={cx('model-dot', (semanticModel.available || semanticModel.multilingual_available) && 'is-ready')} />
                <div>
                  <b>语义兜底</b>
                  <span>
                    中文 {semanticModel.available ? 'bge-small-zh 就绪' : (semanticModel.loading ? '加载中…' : '按需')}
                    {' · '}
                    英文/多语 {semanticModel.multilingual_available ? `${semanticModel.multilingual_model || 'bge-m3'} 就绪` : (semanticModel.multilingual_error ? '暂不可用（字面匹配兜底）' : '按需加载')}
                  </span>
                </div>
              </div>
            </div>

            {perfStats ? (
              <div className="perf-sheet-grid">
                <div><span>音频→ASR</span><b>{perfStats.last_asr_ms != null ? `${Math.round(perfStats.last_asr_ms)} ms` : '—'}</b></div>
                <div><span>识别→对齐</span><b>{perfStats.last_align_ms != null ? `${Math.round(perfStats.last_align_ms)} ms` : '—'}</b></div>
                <div><span>收音→对齐</span><b>{perfStats.last_e2e_ms != null ? `${Math.round(perfStats.last_e2e_ms)} ms` : '—'}</b></div>
                <div><span>提示→播放</span><b>{perfStats.last_play_ms != null ? `${Math.round(perfStats.last_play_ms)} ms` : '—'}</b></div>
                <div><span>进程 CPU</span><b>{perfStats.cpu_percent != null ? `${Number(perfStats.cpu_percent).toFixed(0)}%` : '—'}</b></div>
                <div><span>备路解码 / 音素推进</span><b>{perfStats.alt_decodes || 0} / {perfStats.phonetic_matches || 0}</b></div>
              </div>
            ) : null}

            <div className="cache-bar">
              <div className="cache-bar-copy">
                <b><HardDrive size={13} /> 耳语音频缓存（LRU 自动淘汰）</b>
                <span>
                  {cache
                    ? `已缓存 ${cache.files} 条 · ${cache.total_mb} MB（上限 ${cache.max_files} 条 / ${cache.max_mb} MB）`
                    : '滑动前瞻预合成会自动复用已缓存音频'}
                </span>
              </div>
              <button
                type="button"
                className="btn btn-sm btn-ghost"
                onClick={handleClearCache}
                disabled={clearingCache || (cache && cache.files === 0)}
              >
                {clearingCache ? <Loader2 size={13} className="spin" /> : <Trash2 size={13} />}
                清理缓存
              </button>
            </div>
          </section>
        </div>
      </aside>
    </div>
  )
}

function CloudIcon() {
  return <Volume2 size={16} />
}
