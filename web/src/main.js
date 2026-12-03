import './style.css'
import { detect } from './detect.js'

const get = id => document.getElementById(id)
const file = get('file')
const camera = get('camera')
const live = get('live')
const run = get('run')
const repeat = get('repeat')
const audio = get('voice')
const status = get('status')
const amount = get('amount')
const formatter = new Intl.NumberFormat('id-ID')
const phrases = {
  1000: 'Seribu rupiah.',
  2000: 'Dua ribu rupiah.',
  5000: 'Lima ribu rupiah.',
  10000: 'Sepuluh ribu rupiah.',
  20000: 'Dua puluh ribu rupiah.',
  50000: 'Lima puluh ribu rupiah.',
  75000: 'Tujuh puluh lima ribu rupiah.',
  100000: 'Seratus ribu rupiah.',
}
const unclear = 'Uang belum terbaca. Arahkan ulang dan coba lagi.'
let stream
let input
let lastPhrase
let lastClip
let voiceRequest = 0
let busy = false

const useUasModel = new URLSearchParams(window.location.search).get('model') === 'uas'
const modelConfig = useUasModel ? '/models/uas.json' : '/models/models.json'
const models = fetch(modelConfig, { cache: 'no-cache' }).then(response => {
  if (!response.ok) throw new Error('File konfigurasi model belum tersedia.')
  return response.json()
}).catch(error => ({ error }))

models.then(config => {
  if (!config.m2) return
  const supported = get('supported')
  const labels = config.m2.names.map(displayLabel)
  supported.textContent = 'Pecahan didukung ' + new Intl.ListFormat('id-ID').format(labels)
  supported.hidden = false
})

function nominal(label) {
  const matched = /^(?:idr[_-])?(\d+)$/.exec(label)
  return matched ? Number(matched[1]) : null
}

function displayLabel(label) {
  const value = nominal(label)
  return value ? 'Rp' + formatter.format(value) : label
}

function synthesize(phrase) {
  const synthesis = window.speechSynthesis
  if (!synthesis || !('SpeechSynthesisUtterance' in window)) {
    status.textContent = 'Suara tidak tersedia di browser ini. Hasil tetap ditampilkan.'
    return
  }
  synthesis.cancel()
  const utterance = new SpeechSynthesisUtterance(phrase)
  utterance.lang = 'id-ID'
  const voice = synthesis.getVoices().find(v => /^id(?:[-_]|$)/i.test(v.lang))
  if (voice) utterance.voice = voice
  utterance.rate = 0.9
  utterance.onerror = event => {
    if (!['interrupted', 'canceled'].includes(event.error)) {
      status.textContent = 'Suara tidak dapat diputar. Hasil nominal tetap tampil.'
    }
  }
  synthesis.speak(utterance)
}

function playVoice(phrase, clip) {
  const request = ++voiceRequest
  audio.pause()
  window.speechSynthesis?.cancel()
  if (!clip) { synthesize(phrase); return }
  audio.src = '/audio/' + clip + '.mp3'
  audio.play().catch(() => { if (request === voiceRequest) synthesize(phrase) })
}

function stopCamera() {
  stream?.getTracks().forEach(track => track.stop())
  stream = null
  live.srcObject = null
  live.hidden = true
  camera.textContent = 'Buka kamera'
  run.disabled = busy || !input
}

function snapshot(source, width, height) {
  const bitmap = document.createElement('canvas')
  const factor = Math.min(1, 1440 / Math.max(width, height))
  bitmap.width = Math.max(1, Math.round(width * factor))
  bitmap.height = Math.max(1, Math.round(height * factor))
  bitmap.getContext('2d').drawImage(source, 0, 0, bitmap.width, bitmap.height)
  return bitmap
}

function paint(modelId, image, result, message) {
  const canvas = get(modelId + '-canvas')
  const list = get(modelId + '-list')
  const timing = get(modelId + '-time')
  get(modelId + '-empty').hidden = true
  canvas.hidden = false
  canvas.width = image.width
  canvas.height = image.height
  list.replaceChildren()
  timing.textContent = result ? Math.round(result.duration) + ' ms' : ''
  const context = canvas.getContext('2d')
  context.drawImage(image, 0, 0)
  const fontSize = Math.max(16, Math.round(image.width / 32))
  const border = Math.max(3, Math.round(image.width / 220))
  const tint = modelId === 'm2' ? '#70f1c1' : '#ffe28d'
  if (!(result?.boxes.length)) {
    const li = document.createElement('li')
    li.textContent = message || 'Tidak ada deteksi yang ditampilkan.'
    list.append(li)
    return
  }
  for (const box of result.boxes) {
    const name = displayLabel(box.label)
    const label = name + ' · ' + Math.round(box.score * 100) + '%'
    context.strokeStyle = tint
    context.lineWidth = border
    context.strokeRect(box.left, box.top, box.right - box.left, box.bottom - box.top)
    context.font = 'bold ' + fontSize + 'px system-ui'
    const width = context.measureText(label).width + 14
    const left = Math.min(box.left, Math.max(0, image.width - width))
    const top = Math.max(0, box.top - fontSize - 10)
    context.fillStyle = tint
    context.fillRect(left, top, width, fontSize + 10)
    context.fillStyle = '#082e28'
    context.fillText(label, left + 7, top + fontSize + 1)
    const li = document.createElement('li')
    li.textContent = label
    list.append(li)
  }
}

function reset(image) {
  voiceRequest += 1
  audio.pause()
  window.speechSynthesis?.cancel()
  lastPhrase = null
  lastClip = null
  repeat.disabled = true
  amount.textContent = 'Siap dianalisis'
  for (const id of ['m0', 'm2']) paint(id, image, null, 'Menunggu analisis.')
}

file.addEventListener('change', async () => {
  const photo = file.files[0]
  if (!photo) return
  try {
    const image = await createImageBitmap(photo)
    stopCamera()
    input = snapshot(image, image.width, image.height)
    image.close()
    reset(input)
    status.textContent = 'Foto siap. Tekan Analisis & bacakan.'
    run.disabled = busy
  } catch {
    status.textContent = 'Foto gagal dibuka. Gunakan JPG, PNG, atau WebP.'
  } finally {
    file.value = ''
  }
})

camera.addEventListener('click', async () => {
  if (stream) { stopCamera(); return }
  if (!navigator.mediaDevices?.getUserMedia) {
    status.textContent = 'Kamera membutuhkan halaman HTTPS atau localhost. Kamu bisa mengunggah foto.'
    return
  }
  camera.disabled = true
  try {
    stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: { ideal: 'environment' } }, audio: false })
    live.srcObject = stream
    live.hidden = false
    await live.play()
    camera.textContent = 'Tutup kamera'
    run.disabled = busy
    status.textContent = 'Kamera aktif. Arahkan ke satu lembar uang.'
  } catch {
    stopCamera()
    status.textContent = 'Kamera gagal dibuka. Periksa izin atau unggah foto.'
  } finally {
    camera.disabled = false
  }
})

run.addEventListener('click', async () => {
  if (busy) return
  const image = live.videoWidth && stream ? snapshot(live, live.videoWidth, live.videoHeight) : input
  if (!image) return
  busy = true
  run.disabled = camera.disabled = file.disabled = true
  reset(image)
  status.textContent = 'Memproses foto pada perangkat…'
  try {
    const config = await models
    if (config.error || !config.m0) throw config.error || new Error('Bobot M0 belum tersedia.')
    const m0 = await detect(image, config.m0)
    paint('m0', image, m0)
    if (!config.m2) {
      paint('m2', image, null, 'Bobot M2 sedang disiapkan.')
      amount.textContent = 'M2 belum tersedia'
      status.textContent = 'M0 selesai. M2 belum tersedia untuk dibacakan.'
      return
    }
    const m2 = await detect(image, config.m2)
    paint('m2', image, m2)
    const strong = m2.boxes.filter(box =>
      box.score >= (config.m2.speechThresholds?.[box.label] ?? config.m2.speechThreshold ?? 0.60))
    const value = strong.length === 1 ? nominal(strong[0].label) : null
    lastPhrase = phrases[value] || (strong.length > 1 ? 'Arahkan kamera ke satu lembar uang saja.' : unclear)
    lastClip = phrases[value] ? String(value) : strong.length > 1 ? 'multiple' : 'unclear'
    amount.textContent = phrases[value] ? displayLabel(strong[0].label) : lastPhrase
    repeat.disabled = false
    status.textContent = 'Analisis M0 dan M2 selesai.'
    playVoice(lastPhrase, lastClip)
  } catch (error) {
    status.textContent = 'Analisis gagal. ' + error.message
    amount.textContent = 'Hasil belum tersedia'
  } finally {
    busy = false
    run.disabled = false
    camera.disabled = file.disabled = false
  }
})

repeat.addEventListener('click', () => { if (lastPhrase) playVoice(lastPhrase, lastClip) })
window.addEventListener('pagehide', stopCamera)
