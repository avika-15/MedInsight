import React, { useState, useEffect } from 'react'

export default function Navbar() {
  const [scrolled, setScrolled] = useState(false)

  useEffect(() => {
    const onScroll = () => setScrolled(window.scrollY > 20)
    window.addEventListener('scroll', onScroll)
    return () => window.removeEventListener('scroll', onScroll)
  }, [])

  return (
    <nav className={`fixed top-0 left-0 right-0 z-50 transition-all duration-300
      ${scrolled ? 'bg-slate-950/95 backdrop-blur-md border-b border-slate-800' : 'bg-transparent'}`}>
      <div className="max-w-6xl mx-auto px-4 py-4 flex items-center justify-between">
        {/* Logo */}
        <a href="#" className="flex items-center gap-2 group">
          <div className="w-8 h-8 rounded-lg bg-gradient-to-br from-blue-500 to-teal-500 
                          flex items-center justify-center text-white font-bold text-sm">
            MI
          </div>
          <span className="font-bold text-white text-lg">
            Med<span className="text-blue-400">Insight</span>
          </span>
        </a>

        {/* Links */}
        <div className="hidden md:flex items-center gap-6 text-sm text-slate-400">
          <a href="#analyze" className="hover:text-white transition-colors">Analyze</a>
          <a href="#performance" className="hover:text-white transition-colors">Performance</a>
          <a href="#about" className="hover:text-white transition-colors">About</a>
          <a
            href="https://github.com/avika-15/MedInsight"
            target="_blank"
            rel="noopener noreferrer"
            className="hover:text-white transition-colors"
          >
            GitHub ↗
          </a>
        </div>

        {/* CTA */}
        <a
          href="#analyze"
          className="btn-primary text-sm py-2 px-4"
        >
          Try it →
        </a>
      </div>
    </nav>
  )
}
