import React from 'react'
import { createRoot } from 'react-dom/client'
import App from './App'
import { AuthProvider } from './lib/auth'
import './styles/base.css'
import './styles/landing.css'
import './styles/studio.css'
import './styles/transcript.css'
import './styles/coach-v2.css'
import './styles/user-center.css'

createRoot(document.getElementById('root')).render(
  <React.StrictMode>
    <AuthProvider>
      <App />
    </AuthProvider>
  </React.StrictMode>,
)