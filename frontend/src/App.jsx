import { useCallback, useEffect, useState } from 'react'
import Landing from './components/Landing'
import Studio from './components/Studio'

function parseHash() {
  const raw = window.location.hash.replace(/^#/, '') || '/'
  const [path, query = ''] = raw.split('?')
  const params = new URLSearchParams(query)
  return { path: path || '/', sample: params.get('sample') || '' }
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
  return <Landing onOpenStudio={goStudio} onOpenStudioHome={goStudio} />
}