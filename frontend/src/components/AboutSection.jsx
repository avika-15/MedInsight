import React from 'react'

const PIPELINE_STEPS = [
  {
    num: '01',
    title: 'Dataset',
    desc: 'COVID-19 Radiography Database (Kaggle) — 15,153 chest X-rays across 3 classes. Cleaned for corrupted/duplicate images, stratified 70/15/15 split.',
    icon: '🗄️',
  },
  {
    num: '02',
    title: 'Preprocessing',
    desc: 'Images resized to 224×224. Architecture-specific ImageNet normalization. Augmentation: horizontal flip, brightness, contrast jitter.',
    icon: '🔧',
  },
  {
    num: '03',
    title: 'Training',
    desc: 'Two-phase transfer learning on Google Colab T4 GPU. Phase A: frozen base, train head. Phase B: unfreeze top layers, fine-tune.',
    icon: '🧠',
  },
  {
    num: '04',
    title: 'Evaluation',
    desc: 'Models compared on accuracy, macro F1, precision, recall, ROC-AUC. Best model exported to Hugging Face Hub.',
    icon: '📊',
  },
  {
    num: '05',
    title: 'Backend',
    desc: 'FastAPI + TensorFlow-CPU. Model loaded once at startup from HF Hub. REST API with /predict, /health, /model-info.',
    icon: '⚡',
  },
  {
    num: '06',
    title: 'Deployment',
    desc: 'Backend on Render Web Service. Frontend as Render Static Site. Free tier with CORS configured.',
    icon: '🚀',
  },
]

export default function AboutSection() {
  return (
    <section className="py-16 px-4 max-w-5xl mx-auto">
      <h2 className="text-3xl font-bold text-white mb-2">About MedInsight</h2>
      <p className="text-slate-400 mb-10 max-w-2xl">
        An end-to-end deep learning project demonstrating large-scale dataset handling,
        multi-model experimentation, full-stack development, and cloud deployment.
      </p>

      {/* Pipeline */}
      <div className="grid md:grid-cols-2 lg:grid-cols-3 gap-5 mb-12">
        {PIPELINE_STEPS.map((step) => (
          <div key={step.num} className="card hover:border-slate-700 transition-colors">
            <div className="flex items-center gap-3 mb-3">
              <span className="text-2xl">{step.icon}</span>
              <div>
                <span className="text-xs text-slate-600 font-mono">{step.num}</span>
                <h4 className="text-white font-semibold">{step.title}</h4>
              </div>
            </div>
            <p className="text-slate-400 text-sm leading-relaxed">{step.desc}</p>
          </div>
        ))}
      </div>

      {/* Dataset credit */}
      <div className="card">
        <h3 className="text-white font-semibold mb-3">Dataset Attribution</h3>
        <p className="text-slate-400 text-sm leading-relaxed">
          This project uses the{' '}
          <a
            href="https://www.kaggle.com/datasets/tawsifurrahman/covid19-radiography-database"
            target="_blank"
            rel="noopener noreferrer"
            className="text-blue-400 hover:underline"
          >
            COVID-19 Radiography Database
          </a>{' '}
          by Tawsifur Rahman et al. (Qatar University / University of Dhaka), licensed under CC BY 4.0.
        </p>
        <p className="text-slate-500 text-xs mt-2 italic">
          Rahman, T., et al. "Exploring the Effect of Image Enhancement Techniques on COVID-19 Detection
          using Chest X-ray Images." <em>Computers in Biology and Medicine</em>, 132, 2021.{' '}
          <a href="https://doi.org/10.1016/j.compbiomed.2021.104319"
             target="_blank" rel="noopener noreferrer"
             className="text-blue-500 hover:underline">
            DOI: 10.1016/j.compbiomed.2021.104319
          </a>
        </p>
      </div>
    </section>
  )
}
