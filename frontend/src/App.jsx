import React, { useState, useEffect } from 'react'
import Hero from './components/Hero.jsx'
import UploadSection from './components/UploadSection.jsx'
import ResultSection from './components/ResultSection.jsx'
import ModelDashboard from './components/ModelDashboard.jsx'
import AboutSection from './components/AboutSection.jsx'
import Disclaimer from './components/Disclaimer.jsx'
import Navbar from './components/Navbar.jsx'
import { fetchModelInfo } from './api.js'

export default function App() {
  const [prediction, setPrediction] = useState(null)
  const [modelInfo, setModelInfo]   = useState(null)
  const [uploadedFile, setUploadedFile] = useState(null)

  useEffect(() => {
    fetchModelInfo()
      .then(setModelInfo)
      .catch(() => setModelInfo(null))
  }, [])

  return (
    <div className="min-h-screen bg-slate-950">
      <Navbar />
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
