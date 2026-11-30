import React, { useState, useEffect } from 'react'
import Hero from './components/Hero.jsx'
import UploadSection from './components/UploadSection.jsx'
import ResultSection from './components/ResultSection.jsx'
import ModelDashboard from './components/ModelDashboard.jsx'
import AboutSection from './components/AboutSection.jsx'
import Disclaimer from './components/Disclaimer.jsx'
import Navbar from './components/Navbar.jsx'
import { fetchHealth, fetchModelInfo } from './api.js'

export default function App() {
  const [prediction, setPrediction]     = useState(null)
  const [modelInfo, setModelInfo]       = useState(null)
  const [uploadedFile, setUploadedFile] = useState(null)
  const [backendStatus, setBackendStatus] = useState('checking') // 'checking' | 'ready' | 'loading' | 'offline'

  useEffect(() => {
    let cancelled = false

    async function checkBackend() {
      try {
        const health = await fetchHealth()
        if (cancelled) return
        if (health.model_loaded) {
          setBackendStatus('ready')
          // Also fetch model info
          try {
            const info = await fetchModelInfo()
            if (!cancelled) setModelInfo(info)
          } catch {
            // model-info failing is non-fatal
          }
        } else {
          // Backend is up but model is still loading (e.g. downloading from HF Hub)
          setBackendStatus('loading')
          // Retry in 8 seconds
          setTimeout(checkBackend, 8000)
        }
      } catch {
        if (cancelled) return
        setBackendStatus('offline')
      }
    }

    checkBackend()
    return () => { cancelled = true }
  }, [])

  return (
    <div className="min-h-screen bg-slate-950">
      <Navbar />

      {/* Backend status banner */}
      {backendStatus === 'loading' && (
        <div className="fixed bottom-4 left-1/2 -translate-x-1/2 z-50
                        bg-amber-900/90 border border-amber-700 text-amber-200
                        rounded-xl px-5 py-3 text-sm flex items-center gap-3 shadow-xl">
          <svg className="w-4 h-4 animate-spin flex-shrink-0" fill="none" viewBox="0 0 24 24">
            <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4"/>
            <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4z"/>
          </svg>
          Backend is warming up — model loading from Hugging Face Hub. Please wait…
        </div>
      )}
      {backendStatus === 'offline' && (
        <div className="fixed bottom-4 left-1/2 -translate-x-1/2 z-50
                        bg-red-900/90 border border-red-700 text-red-200
                        rounded-xl px-5 py-3 text-sm shadow-xl">
          ⚠ Backend is offline or unreachable. Check deployment status.
        </div>
      )}

      <main>
        <Hero />
        <section id="analyze" className="py-16 px-4 max-w-5xl mx-auto">
          <UploadSection
            onPrediction={setPrediction}
            onFileSelected={setUploadedFile}
          />
          {prediction && (
            <ResultSection
              prediction={prediction}
              uploadedFile={uploadedFile}
            />
          )}
        </section>
        <section id="performance">
          <ModelDashboard modelInfo={modelInfo} />
        </section>
        <section id="about">
          <AboutSection />
        </section>
        <Disclaimer />
      </main>

      <footer className="border-t border-slate-800 py-6 text-center text-slate-500 text-sm">
        MedInsight © {new Date().getFullYear()} — Educational Research Prototype
      </footer>
    </div>
  )
}
