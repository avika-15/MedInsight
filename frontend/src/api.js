/**
 * API client for the MedInsight FastAPI backend.
 *
 * Base URL strategy:
 *   - Local dev:   VITE_API_URL is empty → requests go to same origin → Vite proxy
 *                  forwards /health, /predict, /model-info to localhost:8000
 *   - Production:  VITE_API_URL = https://medinsight-backend.onrender.com
 *                  → requests go directly to Render backend
 */

import axios from 'axios'

const BASE_URL = import.meta.env.VITE_API_URL ?? ''

const client = axios.create({
  baseURL: BASE_URL,
  // 90s timeout — accounts for Render free-tier cold start (up to 60s)
  // plus model inference time (~2-5s)
  timeout: 90000,
})

// ── Retry interceptor for 503 (model still loading on cold start) ──────────
client.interceptors.response.use(
  (response) => response,
  async (error) => {
    const config = error.config
    if (
      error.response?.status === 503 &&
      !config._retried503 &&
      config._retry503Count == null
    ) {
      config._retry503Count = 0
    }
    if (
      error.response?.status === 503 &&
      config._retry503Count != null &&
      config._retry503Count < 2
    ) {
      config._retry503Count += 1
      // Wait 5s before retrying — model may still be loading
      await new Promise((r) => setTimeout(r, 5000))
      return client(config)
    }
    return Promise.reject(error)
  }
)

// ── API functions ──────────────────────────────────────────────────────────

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
 * @param {File} imageFile  PNG or JPEG file object
 * @returns {Promise<{predicted_class: string, confidence: number, probabilities: Array, model_architecture: string, disclaimer: string}>}
 */
export async function predictImage(imageFile) {
  const formData = new FormData()
  formData.append('file', imageFile)
  // Do NOT set Content-Type manually — axios sets the correct multipart boundary automatically
  const res = await client.post('/predict', formData)
  return res.data
}
