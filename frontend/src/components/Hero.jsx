import React from 'react'

export default function Hero() {
  return (
    <section className="relative min-h-screen flex flex-col items-center justify-center
                        px-4 pt-20 pb-16 overflow-hidden">
      {/* Background gradient blobs */}
      <div className="absolute inset-0 overflow-hidden pointer-events-none">
        <div className="absolute -top-40 -left-40 w-96 h-96 bg-blue-700/20 rounded-full blur-3xl" />
        <div className="absolute top-1/3 -right-20 w-80 h-80 bg-teal-700/15 rounded-full blur-3xl" />
        <div className="absolute bottom-10 left-1/4 w-72 h-72 bg-indigo-700/10 rounded-full blur-3xl" />
      </div>

      <div className="relative z-10 text-center max-w-4xl mx-auto">
        {/* Badge */}
        <div className="inline-flex items-center gap-2 bg-blue-900/40 border border-blue-700/50
                        rounded-full px-4 py-1.5 text-blue-300 text-sm mb-8">
          <span className="w-2 h-2 rounded-full bg-green-400 animate-pulse" />
          Research Prototype — Not for clinical use
        </div>

        {/* Headline */}
        <h1 className="text-5xl md:text-7xl font-extrabold text-white leading-tight mb-6">
          Chest X-Ray{' '}
          <span className="gradient-text">AI Analysis</span>
        </h1>

        <p className="text-xl md:text-2xl text-slate-400 max-w-2xl mx-auto leading-relaxed mb-10">
          Deep learning–powered classification of chest X-rays into{' '}
          <span className="text-red-400 font-medium">COVID-19</span>,{' '}
          <span className="text-green-400 font-medium">Normal</span>, and{' '}
          <span className="text-yellow-400 font-medium">Viral Pneumonia</span>.
        </p>

        {/* Stats row */}
        <div className="flex flex-wrap justify-center gap-6 mb-12">
          {[
            { label: 'Training images', value: '15,153' },
            { label: 'Model architectures', value: '4' },
            { label: 'Classes', value: '3' },
            { label: 'Dataset', value: 'Kaggle' },
          ].map(({ label, value }) => (
            <div key={label} className="card text-center min-w-[120px]">
              <div className="text-2xl font-bold gradient-text">{value}</div>
              <div className="text-slate-500 text-xs mt-1">{label}</div>
            </div>
          ))}
        </div>

        {/* CTA */}
        <a href="#analyze" className="btn-primary text-lg inline-block">
          Analyze an X-Ray →
        </a>
      </div>

      {/* Scroll indicator */}
      <div className="absolute bottom-8 left-1/2 -translate-x-1/2 animate-bounce">
        <svg className="w-6 h-6 text-slate-600" fill="none" stroke="currentColor" viewBox="0 0 24 24">
          <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M19 9l-7 7-7-7" />
        </svg>
      </div>
    </section>
  )
}
