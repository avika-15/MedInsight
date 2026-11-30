import React, { useState, useCallback, useEffect } from 'react'
import { useDropzone } from 'react-dropzone'
import { predictImage } from '../api.js'

export default function UploadSection({ onPrediction, onFileSelected }) {
  const [file, setFile]       = useState(null)
  const [preview, setPreview] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError]     = useState(null)

  const onDrop = useCallback((accepted) => {
    if (!accepted.length) return
    const f = accepted[0]
    setFile(f)
    setPreview(URL.createObjectURL(f))
    setError(null)
    onFileSelected(f)
  }, [onFileSelected])

  const { getRootProps, getInputProps, isDragActive } = useDropzone({
    onDrop,
    accept: { 'image/png': ['.png'], 'image/jpeg': ['.jpg', '.jpeg'] },
    maxFiles: 1,
    maxSize: 10 * 1024 * 1024, // 10 MB
  })

  const handlePredict = async () => {
    if (!file) return
    setLoading(true)
    setError(null)
    try {
      const result = await predictImage(file)
      onPrediction(result)
      // Scroll to result
      setTimeout(() => {
        document.getElementById('result')?.scrollIntoView({ behavior: 'smooth' })
      }, 100)
    } catch (err) {
      const status = err.response?.status
      const msg =
        status === 503
          ? 'The model is still warming up. Please wait a few seconds and try again.'
          : err.response?.data?.detail || err.message || 'Prediction failed.'
      setError(msg)
    } finally {
      setLoading(false)
    }
  }

  const handleClear = () => {
    setFile(null)
    setPreview(null)
    setError(null)
    onPrediction(null)
    onFileSelected(null)
  }

  return (
    <div className="mb-10">
      <h2 className="text-3xl font-bold text-white mb-2">Analyze X-Ray</h2>
      <p className="text-slate-400 mb-8">Upload a chest X-ray image (PNG or JPEG, max 10 MB)</p>

      <div className="grid md:grid-cols-2 gap-6">
        {/* Upload zone */}
        <div
          {...getRootProps()}
          className={`card border-2 border-dashed cursor-pointer transition-all duration-200
            min-h-[220px] flex flex-col items-center justify-center gap-3
            ${isDragActive
              ? 'border-blue-500 bg-blue-900/20'
              : 'border-slate-700 hover:border-slate-500 hover:bg-slate-800/50'
            }`}
        >
          <input {...getInputProps()} />
          <div className="w-16 h-16 rounded-full bg-slate-800 flex items-center justify-center">
            {isDragActive ? (
              <svg className="w-8 h-8 text-blue-400" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2}
                  d="M7 16a4 4 0 01-.88-7.903A5 5 0 1115.9 6L16 6a5 5 0 011 9.9M9 19l3 3m0 0l3-3m-3 3V10" />
              </svg>
            ) : (
              <svg className="w-8 h-8 text-slate-500" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2}
                  d="M4 16l4.586-4.586a2 2 0 012.828 0L16 16m-2-2l1.586-1.586a2 2 0 012.828 0L20 14m-6-6h.01M6 20h12a2 2 0 002-2V6a2 2 0 00-2-2H6a2 2 0 00-2 2v12a2 2 0 002 2z" />
              </svg>
            )}
          </div>
          {isDragActive ? (
            <p className="text-blue-400 font-medium">Drop the image here</p>
          ) : (
            <>
              <p className="text-slate-300 font-medium">Drag & drop or click to upload</p>
              <p className="text-slate-500 text-sm">PNG, JPG — max 10 MB</p>
            </>
          )}
        </div>

        {/* Preview */}
        <div className="card flex flex-col items-center justify-center min-h-[220px]">
          {preview ? (
            <>
              <img
                src={preview}
                alt="X-ray preview"
                className="max-h-48 max-w-full rounded-lg object-contain border border-slate-700"
              />
              <p className="text-slate-500 text-xs mt-2 truncate max-w-full px-2">
                {file.name} ({(file.size / 1024).toFixed(1)} KB)
              </p>
            </>
          ) : (
            <div className="text-center text-slate-600">
              <svg className="w-14 h-14 mx-auto mb-2 opacity-30" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={1}
                  d="M9 12h6m-6 4h6m2 5H7a2 2 0 01-2-2V5a2 2 0 012-2h5.586a1 1 0 01.707.293l5.414 5.414a1 1 0 01.293.707V19a2 2 0 01-2 2z" />
              </svg>
              <p className="text-sm">Image preview will appear here</p>
            </div>
          )}
        </div>
      </div>

      {/* Error */}
      {error && (
        <div className="mt-4 p-4 bg-red-900/30 border border-red-700/50 rounded-xl text-red-300 text-sm">
          <strong>Error:</strong> {error}
        </div>
      )}

      {/* Actions */}
      <div className="flex gap-3 mt-6">
        <button
          onClick={handlePredict}
          disabled={!file || loading}
          className="btn-primary flex items-center gap-2"
        >
          {loading ? (
            <>
              <svg className="w-5 h-5 animate-spin" fill="none" viewBox="0 0 24 24">
                <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" />
                <path className="opacity-75" fill="currentColor"
                  d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4z" />
              </svg>
              Analyzing...
            </>
          ) : (
            <>
              <svg className="w-5 h-5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2}
                  d="M9 5H7a2 2 0 00-2 2v12a2 2 0 002 2h10a2 2 0 002-2V7a2 2 0 00-2-2h-2M9 5a2 2 0 002 2h2a2 2 0 002-2M9 5a2 2 0 012-2h2a2 2 0 012 2" />
              </svg>
              Analyze X-Ray
            </>
          )}
        </button>
        {file && (
          <button onClick={handleClear} className="btn-secondary">
            Clear
          </button>
        )}
      </div>
    </div>
  )
}
