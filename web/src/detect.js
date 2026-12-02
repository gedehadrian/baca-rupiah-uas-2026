import * as ort from 'onnxruntime-web/wasm'
import wasmUrl from 'onnxruntime-web/ort-wasm-simd-threaded.wasm?url'

ort.env.wasm.numThreads = 1
ort.env.wasm.wasmPaths = { wasm: wasmUrl }

const sessions = new Map()
const iouThreshold = 0.45

function sessionFor(model) {
  const previous = sessions.get(model.url)
  if (previous) return previous
  const pending = ort.InferenceSession.create(model.url, { executionProviders: ['wasm'] })
    .catch(error => { sessions.delete(model.url); throw error })
  sessions.set(model.url, pending)
  return pending
}

function letterbox(image, size) {
  const canvas = document.createElement('canvas')
  canvas.width = canvas.height = size
  const context = canvas.getContext('2d', { willReadFrequently: true })
  const scale = Math.min(size / image.width, size / image.height)
  const width = Math.round(image.width * scale)
  const height = Math.round(image.height * scale)
  const left = Math.floor((size - width) / 2)
  const top = Math.floor((size - height) / 2)
  context.fillStyle = 'rgb(114,114,114)'
  context.fillRect(0, 0, size, size)
  context.drawImage(image, left, top, width, height)
  const rgba = context.getImageData(0, 0, size, size).data
  const pixels = size * size
  const values = new Float32Array(3 * pixels)
  for (let pixel = 0; pixel < pixels; pixel += 1) {
    values[pixel] = rgba[pixel * 4] / 255
    values[pixel + pixels] = rgba[pixel * 4 + 1] / 255
    values[pixel + 2 * pixels] = rgba[pixel * 4 + 2] / 255
  }
  return { tensor: new ort.Tensor('float32', values, [1, 3, size, size]), scale, left, top }
}

function overlap(a, b) {
  const intersection = Math.max(0, Math.min(a.right, b.right) - Math.max(a.left, b.left))
    * Math.max(0, Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top))
  const area = box => (box.right - box.left) * (box.bottom - box.top)
  return intersection / (area(a) + area(b) - intersection)
}

function decode(raw, names, minConfidence, transform, image) {
  const [, rows, columns] = raw.dims
  if (raw.dims.length !== 3) throw new Error('Bentuk output model tidak didukung.')
  const channelsFirst = rows === names.length + 4
  const channelsLast = columns === names.length + 4
  const finalBoxes = !channelsFirst && !channelsLast && columns === 6
  if (!channelsFirst && !channelsLast && !finalBoxes) throw new Error('Format output model tidak didukung.')
  const count = channelsFirst ? columns : rows
  const value = (i, c) => raw.data[channelsFirst ? c * count + i : i * columns + c]
  const candidates = []
  const clamp = (n, max) => Math.max(0, Math.min(n, max))
  for (let i = 0; i < count; i += 1) {
    let cls = 0
    let score = 0
    if (finalBoxes) {
      score = value(i, 4)
      cls = Math.round(value(i, 5))
    } else {
      for (let c = 0; c < names.length; c += 1) {
        const confidence = value(i, 4 + c)
        if (confidence > score) { cls = c; score = confidence }
      }
    }
    if (score < minConfidence || !names[cls]) continue
    const [x, y, w, h] = [0, 1, 2, 3].map(c => value(i, c))
    const [x1, y1, x2, y2] = finalBoxes ? [x, y, w, h] : [x - w / 2, y - h / 2, x + w / 2, y + h / 2]
    const left = clamp((x1 - transform.left) / transform.scale, image.width)
    const right = clamp((x2 - transform.left) / transform.scale, image.width)
    const top = clamp((y1 - transform.top) / transform.scale, image.height)
    const bottom = clamp((y2 - transform.top) / transform.scale, image.height)
    if (right > left && bottom > top) candidates.push({ cls, label: names[cls], score, left, top, right, bottom })
  }
  candidates.sort((a, b) => b.score - a.score)
  const retained = []
  for (const candidate of candidates.slice(0, 300)) {
    if (!finalBoxes && retained.some(box => candidate.cls === box.cls && overlap(candidate, box) > iouThreshold)) continue
    retained.push(candidate)
    if (retained.length >= 12) break
  }
  return retained
}

export async function detect(image, model, threshold = 0.25) {
  const session = await sessionFor(model)
  const input = letterbox(image, model.size)
  const start = performance.now()
  const results = await session.run({ [session.inputNames[0]]: input.tensor })
  const duration = performance.now() - start
  return { boxes: decode(results[session.outputNames[0]], model.names, threshold, input, image), duration }
}
