import React from 'react'
import React, { useState, useEffect } from 'react'
import {
  RadarChart, Radar, PolarGrid, PolarAngleAxis, PolarRadiusAxis, Tooltip,
  BarChart, Bar, XAxis, YAxis, CartesianGrid, Cell, ResponsiveContainer, LabelList,
} from 'recharts'

const CLASS_STYLES = {
  COVID: {
    bg: 'bg-red-900/30',
    border: 'border-red-600/60',
    text: 'text-red-300',
    badge: 'bg-red-900/50 text-red-300 border border-red-700/50',
    bar: '#ef4444',
    icon: '🦠',
  },
  Normal: {
    bg: 'bg-green-900/30',
    border: 'border-green-600/60',
    text: 'text-green-300',
    badge: 'bg-green-900/50 text-green-300 border border-green-700/50',
    bar: '#10b981',
    icon: '✅',
  },
  Viral_Pneumonia: {
    bg: 'bg-yellow-900/30',
    border: 'border-yellow-600/60',
    text: 'text-yellow-300',
    badge: 'bg-yellow-900/50 text-yellow-300 border border-yellow-700/50',
    bar: '#f59e0b',
    icon: '🫁',
  },
}

function ConfidenceMeter({ value }) {
  const pct = Math.round(value * 100)
  const color = pct > 85 ? '#10b981' : pct > 60 ? '#f59e0b' : '#ef4444'
  return (
    <div className="w-full">
      <div className="flex justify-between text-xs text-slate-400 mb-1">
        <span>Confidence</span>
        <span className="font-mono font-semibold" style={{ color }}>{pct}%</span>
      </div>
      <div className="h-2 bg-slate-800 rounded-full overflow-hidden">
        <div
          className="h-full rounded-full transition-all duration-700"
          style={{ width: `${pct}%`, backgroundColor: color }}
        />
      </div>
    </div>
  )
}

export default function ResultSection({ prediction, uploadedFile }) {
  const [previewUrl, setPreviewUrl] = useState(null)

  // Create and revoke object URL properly to avoid memory leaks
  useEffect(() => {
    if (!uploadedFile) {
      setPreviewUrl(null)
      return
    }
    const url = URL.createObjectURL(uploadedFile)
    setPreviewUrl(url)
    return () => URL.revokeObjectURL(url)
  }, [uploadedFile])

  if (!prediction) return null

  const { predicted_class, confidence, probabilities, model_architecture } = prediction
  const style = CLASS_STYLES[predicted_class] || CLASS_STYLES['Normal']

  // Chart data
  const barData = probabilities.map(p => ({
    name: p.class_name.replace('_', ' '),
    probability: parseFloat((p.probability * 100).toFixed(1)),
    rawClass: p.class_name,
  }))

  const radarData = probabilities.map(p => ({
    class: p.class_name.replace('_', ' '),
    value: parseFloat((p.probability * 100).toFixed(1)),
  }))

  return (
    <div id="result" className="mt-10 animate-slide-up">
      <h2 className="text-2xl font-bold text-white mb-6">Analysis Result</h2>

      <div className="grid md:grid-cols-2 gap-6 mb-6">
        {/* Main result card */}
        <div className={`card border-2 ${style.border} ${style.bg}`}>
          <div className="flex items-start justify-between mb-4">
            <div>
              <p className="text-slate-400 text-sm mb-1">Predicted Condition</p>
              <div className="flex items-center gap-3">
                <span className="text-3xl">{style.icon}</span>
                <h3 className={`text-3xl font-bold ${style.text}`}>
                  {predicted_class.replace('_', ' ')}
                </h3>
              </div>
            </div>
            <span className={`text-xs px-3 py-1 rounded-full ${style.badge}`}>
              {model_architecture}
            </span>
          </div>

          <ConfidenceMeter value={confidence} />

          <div className="mt-4 pt-4 border-t border-slate-800">
            <p className="text-slate-500 text-xs">
              All class probabilities (descending):
            </p>
            <div className="mt-2 space-y-1">
              {probabilities.map(p => (
                <div key={p.class_name} className="flex justify-between text-sm">
                  <span className={
                    p.class_name === predicted_class
                      ? `font-semibold ${style.text}`
                      : 'text-slate-400'
                  }>
                    {p.class_name.replace('_', ' ')}
                  </span>
                  <span className="font-mono text-slate-300">
                    {(p.probability * 100).toFixed(2)}%
                  </span>
                </div>
              ))}
            </div>
          </div>
        </div>

        {/* Image preview */}
        <div className="card flex flex-col items-center justify-center">
          {previewUrl && (
            <img
              src={previewUrl}
              alt="Analyzed X-Ray"
              className="max-h-56 max-w-full rounded-lg object-contain border border-slate-700"
            />
          )}
          <p className="text-slate-500 text-xs mt-3">Analyzed image</p>
        </div>
      </div>

      {/* Charts row */}
      <div className="grid md:grid-cols-2 gap-6">
        {/* Bar chart */}
        <div className="card">
          <h4 className="text-slate-300 font-semibold mb-4">Class Probabilities</h4>
          <ResponsiveContainer width="100%" height={200}>
            <BarChart data={barData} margin={{ top: 10, right: 10, left: -10, bottom: 0 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
              <XAxis dataKey="name" tick={{ fill: '#94a3b8', fontSize: 11 }} />
              <YAxis tick={{ fill: '#94a3b8', fontSize: 11 }} domain={[0, 100]}
                     tickFormatter={(v) => `${v}%`} />
              <Tooltip
                formatter={(v) => [`${v}%`, 'Probability']}
                contentStyle={{ backgroundColor: '#0f172a', border: '1px solid #334155' }}
                labelStyle={{ color: '#e2e8f0' }}
              />
              <Bar dataKey="probability" radius={[4, 4, 0, 0]}>
                {barData.map((entry) => (
                  <Cell
                    key={entry.rawClass}
                    fill={CLASS_STYLES[entry.rawClass]?.bar || '#6366f1'}
                  />
                ))}
                <LabelList
                  dataKey="probability"
                  position="top"
                  formatter={(v) => `${v}%`}
                  style={{ fill: '#94a3b8', fontSize: 11 }}
                />
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>

        {/* Radar chart */}
        <div className="card">
          <h4 className="text-slate-300 font-semibold mb-4">Confidence Radar</h4>
          <ResponsiveContainer width="100%" height={200}>
            <RadarChart data={radarData}>
              <PolarGrid stroke="#1e293b" />
              <PolarAngleAxis dataKey="class" tick={{ fill: '#94a3b8', fontSize: 11 }} />
              <PolarRadiusAxis angle={90} domain={[0, 100]} tick={{ fill: '#475569', fontSize: 9 }} />
              <Radar
                name="Probability"
                dataKey="value"
                stroke="#3b82f6"
                fill="#3b82f6"
                fillOpacity={0.25}
              />
              <Tooltip
                formatter={(v) => [`${v}%`, 'Probability']}
                contentStyle={{ backgroundColor: '#0f172a', border: '1px solid #334155' }}
              />
            </RadarChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Disclaimer */}
      <div className="mt-4 p-4 bg-amber-900/20 border border-amber-700/40 rounded-xl
                      flex items-start gap-3">
        <span className="text-amber-400 text-lg flex-shrink-0">⚠</span>
        <p className="text-amber-300/80 text-sm">
          This result is generated by an AI research prototype and is{' '}
          <strong>not a medical diagnosis</strong>. Always consult a qualified
          healthcare professional for any medical concerns.
        </p>
      </div>
    </div>
  )
}
