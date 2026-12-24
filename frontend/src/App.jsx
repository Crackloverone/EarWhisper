import { useCallback, useEffect, useState } from 'react'
import Landing from './components/Landing'
import Studio from './components/Studio'
import CoachHub from './components/coach/CoachHub'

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
    rawFull,
  }
}

export default function App() {
  const [route, setRoute] = useState(parseHash)

  useEffect(() => {
    const onHash = () => setRoute(parseHash())
    window.addEventListener('hashchange', onHash)
    return () => window.removeEventListener('hashchange', onHash)
  }, [])

  const goStudio = useCallback((arg) => {
    const sample = arg && arg.sample ? arg.sample : ''
    window.location.hash = sample ? `#/studio?sample=${encodeURIComponent(sample)}` : '#/studio'
  }, [])

  const goHome = useCallback(() => {
    window.location.hash = '#/'
  }, [])

  if (route.path.startsWith('/studio')) {
    return <Studio sampleId={route.sample} onHome={goHome} />
  }
  if (route.path.startsWith('/coach')) {
    return (
      <CoachHub
        key={route.rawFull}
        initialParams={{ scene: route.scene, tpl: route.tpl, mode: route.mode }}
      />
    )
  }
  return <Landing onOpenStudio={goStudio} onOpenStudioHome={goStudio} />
}
