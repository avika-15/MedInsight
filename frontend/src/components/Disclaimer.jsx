import React from 'react'

export default function Disclaimer() {
  return (
    <section className="px-4 py-10 bg-slate-900/70 border-t border-slate-800">
      <div className="max-w-4xl mx-auto">
        <div className="flex items-start gap-4 p-6 bg-amber-950/40 border border-amber-800/50 rounded-2xl">
          <span className="text-2xl flex-shrink-0">⚠️</span>
          <div>
            <h3 className="text-amber-300 font-bold mb-2">Medical Disclaimer</h3>
            <p className="text-amber-200/70 text-sm leading-relaxed">
              MedInsight is an <strong>educational research prototype</strong> developed to demonstrate
              deep learning techniques applied to medical imaging. It is{' '}
              <strong>not a clinically validated diagnostic tool</strong> and must not be used for
              medical diagnosis, treatment decisions, or any clinical purpose.
            </p>
            <p className="text-amber-200/70 text-sm leading-relaxed mt-2">
              The model was trained on a publicly available dataset and has known limitations including
              class imbalance, limited data diversity, and no external validation. AI predictions can be
              incorrect. <strong>Always consult a qualified medical professional</strong> for any health concerns.
            </p>
          </div>
        </div>
      </div>
    </section>
  )
}
