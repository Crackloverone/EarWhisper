import { useCallback, useEffect, useState } from 'react'
import Landing from './components/Landing'
import Studio from './components/Studio'

function parseHash() {
  const rawFull = window.location.hash || '#/'
  const raw = rawFull.replace(/^#/, '') || '/'
  const [path, query = ''] = raw.split('?')
  const params = new URLSearchParams(query)
  return {
    path: path || '/',
    sample: params.get('sample') || '',
    scene: params.get('scene') || '',
    tpl: params.get('tpl') || '',
    mode: params.get('mode') || '',
    tool: params.get('tool') || '',
    rawFull,
  }
}

function legacyCoachTarget(route) {
  const query = (route.rawFull.split('?')[1] || '')
  const scene = new URLSearchParams(query).get('scene') || ''
  if (scene === 'interview') return '#/studio?tool=interview'
  if (scene === 'clinic') return '#/studio?tool=clinic'
  return '#/studio'
}

export default function App() {
  const [route, setRoute] = useState(parseHash)

  useEffect(() => {
    const onHash = () => setRoute(parseHash())
    window.addEventListener('hashchange', onHash)
    return () => window.removeEventListener('hashchange', onHash)
  }, [])

  // 旧版「训练场」#/coach 链接兼容跳转：面试/急救进演讲台对应标签，其余（含已删除的合书）进提词台
  useEffect(() => {
    if (route.path.startsWith('/coach')) {
      const target = legacyCoachTarget(route)
      window.location.replace(window.location.pathname + window.location.search + target)
      setRoute(parseHash())
    }
  }, [route])

  const goStudio = useCallback((arg) => {
    if (arg && typeof arg === 'object' && arg.sample) {
      window.location.hash = `#/studio?sample=${encodeURIComponent(arg.sample)}`
    } else if (arg && typeof arg === 'object' && arg.tool) {
      window.location.hash = `#/studio?tool=${encodeURIComponent(arg.tool)}`
    } else {
      window.location.hash = '#/studio'
    }
  }, [])

  const goHome = useCallback(() => {
    window.location.hash = '#/'
  }, [])

  if (route.path.startsWith('/coach')) {
    return null
  }

  return route.path.startsWith('/studio')
    ? (
      <Studio
        key={route.path}
        sampleId={route.sample}
        workTool={route.tool}
        onHome={goHome}
      />
    )
    : <Landing onOpenStudio={goStudio} onTrySample={goStudio} />
}
