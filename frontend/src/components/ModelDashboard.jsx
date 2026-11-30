import React from 'react'

const METRIC_DESCS = {
  accuracy:          { label: 'Accuracy',   color: 'text-blue-400' },
  macro_f1:          { label: 'Macro F1',   color: 'text-teal-400' },
  macro_precision:   { label: 'Precision',  color: 'text-purple-400' },
  macro_recall:      { label: 'Recall',     color: 'text-pink-400' },
  roc_auc:           { label: 'ROC-AUC',    color: 'text-yellow-400' },
}

const ARCHITECTURE_INFO = {
  vgg16: {
    name: 'VGG16',
    desc: 'Deep conv network with 16 weight layers. The original project baseline.',
    params: '138M total / ~21M trainable',
  },
  resnet50: {
    name: 'ResNet50',
    desc: 'Residual connections allow training very deep networks (50 layers).',
    params: '25M total / ~2M trainable',
  },
  densenet121: {
    name: 'DenseNet121',
    desc: 'Dense skip connections: each layer receives features from all predecessors.',
    params: '8M total / ~1M trainable',
  },
  efficientnetb0: {
    name: 'EfficientNetB0',
    desc: 'Compound scaling balances depth, width, and resolution systematically.',
    params: '5.3M total / ~0.3M trainable',
  },
}

function MetricCard({ label, value, color }) {
  if (value == null) return null
  const pct = (value * 100).toFixed(1)
  return (
    <div className="card text-center">
      <div className={`text-2xl font-bold ${color}`}>{pct}%</div>
      <div className="text-slate-500 text-xs mt-1">{label}</div>
      <div className="mt-2 h-1.5 bg-slate-800 rounded-full overflow-hidden">
        <div
          className="h-full rounded-full bg-gradient-to-r from-blue-600 to-teal-500"
          style={{ width: `${pct}%` }}
        />
      </div>
    </div>
  )
}

export default function ModelDashboard({ modelInfo }) {
  return (
    <section className="py-16 px-4 bg-slate-900/50 border-y border-slate-800">
      <div className="max-w-5xl mx-auto">
        <h2 className="text-3xl font-bold text-white mb-2">Model Performance</h2>
        <p className="text-slate-400 mb-10">
          Metrics measured on the held-out test set after training on 15,153 chest X-ray images.
        </p>

        {modelInfo ? (
          <>
            {/* Active model */}
            <div className="card mb-8">
              <div className="flex flex-wrap items-start justify-between gap-4">
                <div>
                  <span className="text-slate-500 text-sm">Active model</span>
                  <h3 className="text-xl font-bold text-white mt-1">
                    {ARCHITECTURE_INFO[modelInfo.model_architecture]?.name ?? modelInfo.model_architecture}
                  </h3>
                  <p className="text-slate-400 text-sm mt-1 max-w-md">
                    {ARCHITECTURE_INFO[modelInfo.model_architecture]?.desc}
                  </p>
                </div>
                <div className="text-right">
                  <div className="text-xs text-slate-500">Classes</div>
                  <div className="flex flex-wrap gap-1 mt-1 justify-end">
                    {modelInfo.classes?.map(cls => (
                      <span key={cls}
                            className="text-xs bg-slate-800 text-slate-300 rounded px-2 py-0.5">
                        {cls.replace('_', ' ')}
                      </span>
                    ))}
                  </div>
                  <div className="text-xs text-slate-500 mt-2">
                    Input: {modelInfo.input_size?.join('×')} px
                  </div>
                </div>
              </div>
            </div>

            {/* Metrics grid */}
            {modelInfo.test_metrics && Object.keys(modelInfo.test_metrics).length > 0 && (
              <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-5 gap-4 mb-8">
                {Object.entries(METRIC_DESCS).map(([key, { label, color }]) => (
                  modelInfo.test_metrics[key] != null && (
                    <MetricCard
                      key={key}
                      label={label}
                      value={modelInfo.test_metrics[key]}
                      color={color}
                    />
                  )
                ))}
              </div>
            )}
          </>
        ) : (
          <div className="card mb-8 text-center text-slate-500 py-10">
            <div className="text-3xl mb-2">📊</div>
            <p>Model performance metrics will appear here once the backend is connected.</p>
          </div>
        )}

        {/* Architecture comparison table */}
        <h3 className="text-xl font-semibold text-white mb-4">Model Architectures</h3>
        <div className="overflow-x-auto rounded-xl border border-slate-800">
          <table className="w-full text-sm">
            <thead>
              <tr className="bg-slate-800/60 text-left">
                <th className="px-4 py-3 text-slate-300">Architecture</th>
                <th className="px-4 py-3 text-slate-300">Description</th>
                <th className="px-4 py-3 text-slate-300">Parameters</th>
                <th className="px-4 py-3 text-slate-300">Role</th>
              </tr>
            </thead>
            <tbody>
              {Object.entries(ARCHITECTURE_INFO).map(([key, info], i) => (
                <tr key={key}
                    className={`border-t border-slate-800 ${
                      modelInfo?.model_architecture === key ? 'bg-blue-900/20' : ''
                    }`}>
                  <td className="px-4 py-3 font-mono text-blue-300">
                    {info.name}
                    {modelInfo?.model_architecture === key && (
                      <span className="ml-2 text-xs bg-blue-800 text-blue-200 rounded px-1">active</span>
                    )}
                  </td>
                  <td className="px-4 py-3 text-slate-400 max-w-xs">{info.desc}</td>
                  <td className="px-4 py-3 text-slate-400 font-mono text-xs">{info.params}</td>
                  <td className="px-4 py-3 text-slate-400">
                    {key === 'vgg16' ? 'Baseline' : 'Experiment'}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </section>
  )
}
