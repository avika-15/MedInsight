/**
 * API client for the MedInsight FastAPI backend.
 *
 * During local development, Vite proxies /api/* → http://localhost:8000
 * In production, VITE_API_URL is set to the Render backend URL.
 */

import axios from 'axios'

const BASE_URL = import.meta.env.VITE_API_URL ?? ''

const client = axios.create({
  baseURL: BASE_URL,
  timeout: 60000, // 60s — model inference can be slow on cold start
})

/** GET /health */
export async function fetchHealth() {
  const res = await client.get('/health')
  return res.data
}

/** GET /model-info */
export async function fetchModelInfo() {
  const res = await client.get('/model-info')
  return res.data
}

/**
 * POST /predict
 * @param {File} imageFile
 * @returns {Promise<PredictionResponse>}
 */
export async function predictImage(imageFile) {
  const formData = new FormData()
  formData.append('file', imageFile)
  const res = await client.post('/predict', formData, {
    headers: { 'Content-Type': 'multipart/form-data' },
  })
  return res.data
}
