import { useEffect, useMemo, useRef, useState } from 'react'
import { ArrowLeft, Check, CircleAlert, LoaderCircle, RotateCcw, Sparkles } from 'lucide-react'
import { Brand } from './Brand'
import { api } from '../lib/api'

const INITIAL = {
  current: '祝你们长长久久，一生幸福。',
  spoken: '祝你福如东海，寿比南山。',
  next: '接下来，我介绍系统的整体设计与实现。',
}

export default function SemanticLab({ onHome }) {
  const [current, setCurrent] = useState(INITIAL.current)
  const [spoken, setSpoken] = useState(INITIAL.spoken)
  const [next, setNext] = useState(INITIAL.next)
  const [progress, setProgress] = useState(20)
  const [minScore, setMinScore] = useState(0.72)
  const [lead, setLead] = useState(0.08)
  const [nliThreshold, setNliThreshold] = useState(0.90)
  const [scores, setScores] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [model, setModel] = useState('bge-small-zh-v1.5')
  const [latency, setLatency] = useState(0)
  const [providers, setProviders] = useState([])
  const [provider, setProvider] = useState('auto')
  const [timeoutMs, setTimeoutMs] = useState(5000)
  const [expectedSame, setExpectedSame] = useState(false)
  const [llmResult, setLlmResult] = useState(null)
  const [llmLoading, setLlmLoading] = useState(false)
  const [llmError, setLlmError] = useState('')
  const sequence = useRef(0)
  const judgeSequence = useRef(0)

  useEffect(() => {
    api.health().then((health) => {
      const list = health?.models?.llm?.providers || []
      setProviders(list)
      if (!list.some((item) => item.id === 'ollama') && list.some((item) => item.id === 'api')) setProvider('api')
    }).catch(() => setProviders([]))
  }, [])

  useEffect(() => {
    const id = ++sequence.current
    const timer = window.setTimeout(async () => {
      if (current.trim().length < 2 || spoken.trim().length < 2 || (next.trim() && next.trim().length < 2)) {
        setScores(null)
        setError('每段文本至少输入 2 个字符')
        return
      }
      setLoading(true)
      setError('')
      try {
        const result = await api.scoreSemanticLab({
          current_sentence: current,
          spoken_text: spoken,
          next_sentences: next.trim() ? [next] : [],
        })
        if (id !== sequence.current) return
        setScores(result)
        setLatency(result.latency_ms)
        setModel(result.model || 'bge-small-zh-v1.5')
      } catch (err) {
        if (id === sequence.current) setError(err.message || '语义模型暂不可用')
      } finally {
        if (id === sequence.current) setLoading(false)
      }
    }, 220)
    return () => window.clearTimeout(timer)
  }, [current, spoken, next])

  useEffect(() => {
    const id = ++judgeSequence.current
    const timer = window.setTimeout(async () => {
      if (current.trim().length < 2 || spoken.trim().length < 2) {
        setLlmResult(null)
        setLlmError('请先输入当前句和实际说法')
        return
      }
      setLlmLoading(true)
      setLlmError('')
      try {
        const result = await api.judgeSemanticLab({
          current_sentence: current,
          spoken_text: spoken,
          provider,
          timeout_ms: timeoutMs,
        })
        if (id === judgeSequence.current) setLlmResult(result)
      } catch (err) {
        if (id === judgeSequence.current) {
          setLlmResult(null)
          setLlmError(err.message || 'LLM 判断失败')
        }
      } finally {
        if (id === judgeSequence.current) setLlmLoading(false)
      }
    }, 500)
    return () => window.clearTimeout(timer)
  }, [current, spoken, provider, timeoutMs])

  const result = useMemo(() => {
    if (!scores?.scores?.length) return null
    const currentScore = scores.scores[0]?.score ?? 0
    const nextScore = Math.max(0, ...scores.scores.slice(1).map((item) => item.score))
    const scoreLead = currentScore - nextScore
    const passProgress = progress >= 20
    const passScore = currentScore >= minScore
    const passLead = scoreLead >= lead
    const nliProbabilities = scores.nli?.probabilities || null
    const nliAccepted = Boolean(nliProbabilities && nliProbabilities.entailment >= nliThreshold)
    const bgeAccepted = passProgress && passScore && passLead
    return { currentScore, nextScore, scoreLead, passProgress, passScore, passLead, nliProbabilities, nliAccepted,
      bgeAccepted, accepted: bgeAccepted && nliAccepted }
  }, [scores, progress, minScore, lead])

  const reset = () => {
    setCurrent(INITIAL.current)
    setSpoken(INITIAL.spoken)
    setNext(INITIAL.next)
    setProgress(20)
    setMinScore(0.72)
    setLead(0.08)
    setNliThreshold(0.90)
    setTimeoutMs(5000)
    setExpectedSame(false)
  }

  const scoreRows = scores?.scores || []

  return (
    <div className="semantic-lab">
      <header className="lab-nav">
        <Brand onClick={onHome} />
        <div className="lab-nav-meta"><span className="lab-dot" />BGE + NLI + LLM 对照实验</div>
        <button type="button" className="lab-back" onClick={onHome} title="返回首页" aria-label="返回首页"><ArrowLeft size={17} /></button>
      </header>

      <main className="lab-main">
        <div className="lab-heading">
          <div>
            <span className="lab-eyebrow"><Sparkles size={14} /> MATCH LAB / 语义判定</span>
            <h1>当前句讲完了吗？</h1>
            <p>比较向量相似度规则与 LLM 对“是否表达同一核心意思”的判断，调节参数并检查误判。</p>
          </div>
          <button type="button" className="lab-reset" onClick={reset} title="恢复默认参数"><RotateCcw size={15} />恢复默认</button>
        </div>

        <section className="lab-workbench">
          <div className="lab-inputs">
            <label className="lab-field">
              <span><b>当前句</b><small>稿件中正在讲的句子</small></span>
              <textarea value={current} onChange={(e) => setCurrent(e.target.value)} maxLength={500} rows={4} />
              <small className="lab-count">{current.length}/500</small>
            </label>
            <label className="lab-field lab-spoken-field">
              <span><b>实际说法</b><small>ASR 最近识别到的内容</small></span>
              <textarea value={spoken} onChange={(e) => setSpoken(e.target.value)} maxLength={500} rows={4} />
              <small className="lab-count">{spoken.length}/500</small>
            </label>
            <label className="lab-field lab-next-field">
              <span><b>下一句对照</b><small>用于测量是否更像后续内容，可留空</small></span>
              <textarea value={next} onChange={(e) => setNext(e.target.value)} maxLength={500} rows={3} placeholder="输入稿件中的下一句" />
              <small className="lab-count">{next.length}/500</small>
            </label>
          </div>

          <aside className="lab-controls">
            <div className="lab-controls-head"><h2>判定参数</h2><span>实时试算</span></div>
            <Slider label="当前句对齐进度（模拟）" value={progress} min={0} max={100} step={1} display={`${progress}%`} help="模拟当前游标位置；线上完成判断要求至少 20%。" onChange={setProgress} />
            <Slider label="当前句最低相似度" value={minScore} min={0.5} max={0.99} step={0.01} display={minScore.toFixed(2)} help="当前句 BGE 分数必须达到此值。" onChange={setMinScore} />
            <Slider label="领先下一句的最小分差" value={lead} min={0} max={0.3} step={0.01} display={lead.toFixed(2)} help="当前句分数减去下一句分数需达到此值。" onChange={setLead} />
            <Slider label="NLI 蕴含分数门槛" value={nliThreshold} min={0.5} max={0.99} step={0.01} display={nliThreshold.toFixed(2)} help="当前句完成需要同时通过 BGE 和 NLI 两个门槛。" onChange={setNliThreshold} />
            <label className="lab-select-field"><span>LLM 提供方</span><select value={provider} onChange={(e) => setProvider(e.target.value)}>
              <option value="auto">自动选择</option>
              {providers.map((item) => <option key={item.id} value={item.id}>{item.name} · {item.model}</option>)}
            </select></label>
            <Slider label="LLM 超时预算" value={timeoutMs} min={500} max={15000} step={500} display={`${(timeoutMs / 1000).toFixed(1)}s`} help="本地小模型冷启动可能需要更长时间。" onChange={setTimeoutMs} />
            <div className="lab-formula">完成判定：进度 ≥ 20%，且 BGE 当前句分数、领先分差和 NLI 蕴含分数均达标。</div>
          </aside>
        </section>

        <section className="lab-label-row">
          <div><b>人工标注</b><small>这两句话实际上表达的是同一个核心意思吗？</small></div>
          <div className="lab-label-toggle" role="group" aria-label="人工语义标注">
            <button type="button" className={!expectedSame ? 'is-selected' : ''} aria-pressed={!expectedSame} onClick={() => setExpectedSame(false)}>不是同一个意思</button>
            <button type="button" className={expectedSame ? 'is-selected' : ''} aria-pressed={expectedSame} onClick={() => setExpectedSame(true)}>是同一个意思</button>
          </div>
        </section>

        <div className="lab-score-comparison">
        <section className="lab-results" aria-live="polite">
          <div className="lab-result-top">
            <div><span className="lab-section-label">EMBEDDING OUTPUT</span><h2>BGE 相似度</h2></div>
            <div className="lab-model-meta">{loading && <LoaderCircle className="lab-spin" size={15} />}{latency ? `${latency} ms` : '等待模型评分'}</div>
          </div>
          {error ? <div className="lab-error"><CircleAlert size={17} />{error}</div> : (
            <div className="lab-score-list">
              {[
                { label: '当前句', item: scoreRows[0] },
                { label: '下一句', item: scoreRows[1] },
              ].filter((row) => row.item).map(({ label, item }) => (
                <div className="lab-score-row" key={label}>
                  <div className="lab-score-label"><span>{label}</span><b>{item.score.toFixed(3)}</b></div>
                  <div className="lab-score-track"><i className={label === '当前句' ? 'is-current' : 'is-next'} style={{ width: `${Math.max(0, Math.min(100, item.score * 100))}%` }} /></div>
                  <p>{item.text}</p>
                </div>
              ))}
              {!scoreRows.length && !loading && <div className="lab-pending">输入两段文本后自动计算模型分数</div>}
            </div>
          )}
          {result && !error && (
            <div className={`lab-decision ${result.accepted ? 'is-pass' : 'is-hold'}`}>
              <div className="lab-decision-icon">{result.accepted ? <Check size={21} /> : <CircleAlert size={20} />}</div>
              <div className="lab-decision-copy">
                <span>系统判断</span>
                <strong>{result.accepted ? '联合判断通过：当前句已表达完，接到下一句' : '联合判断未通过：暂不自动推进'}</strong>
                <small>BGE {result.currentScore.toFixed(3)} · 分差 {result.scoreLead.toFixed(3)} · NLI 蕴含 {result.nliProbabilities?.entailment?.toFixed(3) ?? '不可用'}</small>
              </div>
            </div>
          )}
          {result && !result.bgeAccepted && (
            <div className="lab-gates">
              <Gate pass={result.passProgress} label={`进度门槛：${progress}% ≥ 20%`} />
              <Gate pass={result.passScore} label={`相似度：${result.currentScore.toFixed(3)} ≥ ${minScore.toFixed(2)}`} />
              <Gate pass={result.passLead} label={`分差：${result.scoreLead.toFixed(3)} ≥ ${lead.toFixed(2)}`} />
            </div>
          )}
          {result && <AccuracyCard title="BGE 单项规则" expected={expectedSame} predicted={result.bgeAccepted} />}
          <p className="lab-note">BGE 输出的是相似度；实际当前句完成判断还要求 NLI 蕴含门槛通过。</p>
        </section>

        <section className="lab-nli-result" aria-live="polite">
          <div className="lab-llm-top"><div><span className="lab-section-label">NATURAL LANGUAGE INFERENCE</span><h2>NLI 蕴含判断</h2></div><div className="lab-model-meta">{scores?.nli ? `${scores.nli.model} · ${scores.nli.latency_ms} ms` : loading ? '正在计算' : '等待模型'}</div></div>
          <p className="lab-llm-prompt-note">前提：稿件当前句　→　假设：实际说法。蕴含分数表示模型认为实际说法与当前句意思相符。</p>
          {scores?.nli ? (
            <>
              <div className="lab-nli-grid">
                {[
                  ['蕴含', 'entailment', 'is-entailment'],
                  ['中立', 'neutral', 'is-neutral'],
                  ['矛盾', 'contradiction', 'is-contradiction'],
                ].map(([label, key, className]) => (
                  <div className="lab-nli-score" key={key}>
                    <div className="lab-score-label"><span>{label}</span><b>{scores.nli.probabilities[key].toFixed(3)}</b></div>
                    <div className="lab-score-track"><i className={className} style={{ width: `${scores.nli.probabilities[key] * 100}%` }} /></div>
                  </div>
                ))}
              </div>
              <div className={`lab-decision ${result?.nliAccepted ? 'is-pass' : 'is-hold'}`}>
                <div className="lab-decision-icon">{result?.nliAccepted ? <Check size={21} /> : <CircleAlert size={20} />}</div>
                <div className="lab-decision-copy"><span>NLI 模型分类：{scores.nli.label}</span><strong>{result?.nliAccepted ? `蕴含分数达到 ${nliThreshold.toFixed(2)}（仅供实验观察）` : `未达到实验门槛 ${nliThreshold.toFixed(2)}（仅供实验观察）`}</strong><small>{scores.nli.direction}</small></div>
              </div>
              <AccuracyCard title="NLI 阈值模拟" expected={expectedSame} predicted={result?.nliAccepted} />
            </>
          ) : <div className="lab-error"><CircleAlert size={17} />{scores?.nli_error || 'NLI 模型尚未就绪；请确认本地模型文件已安装。'}</div>}
          <p className="lab-note">NLI 与 BGE 同时用于当前句完成判断。NLI 仍可能把具体内容不同的表达判为蕴含，阈值可在设置中调整。</p>
        </section>
        </div>

        <section className="lab-llm-result" aria-live="polite">
          <div className="lab-llm-top"><div><span className="lab-section-label">LLM SEMANTIC JUDGE</span><h2>意思表达完整了吗？</h2></div><div className="lab-model-meta">{llmLoading && <LoaderCircle className="lab-spin" size={15} />}{llmResult ? `${llmResult.provider} · ${llmResult.model} · ${llmResult.latency_ms} ms` : llmLoading ? '正在判断' : '等待判断'}</div></div>
          <p className="lab-llm-prompt-note">模型比较两句话表达的具体意思；主题相同但关键信息不同，不算表达完成。</p>
          {llmError ? <div className="lab-error"><CircleAlert size={17} />{llmError}{providers.length === 0 && '。请在设置中配置 Ollama 或兼容 API。'}</div> : llmResult ? (
            <div className={`lab-decision ${llmResult.completed ? 'is-pass' : 'is-hold'}`}>
              <div className="lab-decision-icon">{llmResult.completed ? <Check size={21} /> : <CircleAlert size={20} />}</div>
              <div className="lab-decision-copy"><span>LLM 原始判断</span><strong>{llmResult.completed ? '同意：当前句的核心意思已表达' : '不同意：不能确认当前句已表达完'}</strong><small>{llmResult.reason || '模型未提供解释'}</small></div>
            </div>
          ) : !llmLoading && <div className="lab-pending">输入两段文本，等待 LLM 做语义判断</div>}
          {llmResult && <AccuracyCard title="LLM" expected={expectedSame} predicted={llmResult.completed} />}
          <p className="lab-note">LLM 判断通常比 BGE 慢，且能力取决于选择的模型。若实际运行中让 LLM 参与自动推进，应增加超时、结果缓存和保守的失败策略。</p>
        </section>
      </main>
    </div>
  )
}

function Slider({ label, value, min, max, step, display, help, onChange }) {
  return (
    <label className="lab-slider">
      <span className="lab-slider-head"><b>{label}</b><output>{display}</output></span>
      <input type="range" value={value} min={min} max={max} step={step} onChange={(e) => onChange(Number(e.target.value))} />
      <small>{help}</small>
    </label>
  )
}

function Gate({ pass, label }) {
  return <span className={pass ? 'lab-gate is-pass' : 'lab-gate'}>{pass ? <Check size={13} /> : <CircleAlert size={13} />}{label}</span>
}

function AccuracyCard({ title, expected, predicted }) {
  const correct = expected === predicted
  return <div className={`lab-accuracy ${correct ? 'is-correct' : 'is-wrong'}`}><b>{title} {correct ? '本例判断正确' : '本例误判'}</b><span>人工标注：{expected ? '同义' : '不同义'} · 模型判断：{predicted ? '推进' : '不推进'}</span></div>
}
