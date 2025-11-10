// === VARIABLES ===
let lastEmotions = [];
const SMOOTHING_FRAMES = 10; // número de frames para suavizar
let lastSpokenEmotion = null;
let lastSpeakTime = 0;
const SPEECH_DELAY = 3000; // milisegundos entre frases

let video = document.getElementById('video');
let canvas = document.getElementById('canvas');
let ctx = canvas.getContext('2d');
let labelEl = document.getElementById('label');
let statusEl = document.getElementById('status');

let model; // modelo de emociones
let faceModel; // modelo de detección facial

// === CARGAR MODELOS ===
async function loadModels() {
  statusEl.innerText = "Cargando modelos...";
  
  // Cargar modelo de emociones (convertido desde tu .h5)
  model = await tf.loadLayersModel('modelo_js/model.json');
  
  // Cargar modelo de rostros BlazeFace
  faceModel = await blazeface.load();
  
  statusEl.innerText = "Modelos cargados ✅ Activando cámara...";
  await startCamera();
}

// === ACTIVAR CÁMARA ===
async function startCamera() {
  const stream = await navigator.mediaDevices.getUserMedia({ video: true });
  video.srcObject = stream;
  await new Promise(res => video.onloadedmetadata = res);
  video.play();
  
  statusEl.innerText = "Cámara lista. Detectando...";
  detect();
}

// === DETECCIÓN EN TIEMPO REAL ===
async function detect() {
  const predictions = await faceModel.estimateFaces(video, false);

  // Dibujar el frame del video
  ctx.drawImage(video, 0, 0, canvas.width, canvas.height);

  // Calcular escalas entre video y canvas
  const scaleX = canvas.width / video.videoWidth;
  const scaleY = canvas.height / video.videoHeight;

  if (predictions.length > 0) {
    const start = predictions[0].topLeft;
    const end = predictions[0].bottomRight;

    // Ajustar coordenadas
    const x = start[0] * scaleX;
    const y = start[1] * scaleY;
    const w = (end[0] - start[0]) * scaleX;
    const h = (end[1] - start[1]) * scaleY;

    // Dibujar recuadro
    ctx.strokeStyle = "lime";
    ctx.lineWidth = 2;
    ctx.strokeRect(x, y, w, h);

    // === Recorte del rostro para el modelo de emociones ===
    const inputTensor = tf.browser.fromPixels(video)
      .slice(
        [Math.floor(y / scaleY), Math.floor(x / scaleX), 0],
        [Math.floor(h / scaleY), Math.floor(w / scaleX), 3]
      )
      .resizeNearestNeighbor([48, 48])
      .mean(2) // convertir a escala de grises
      .expandDims(-1)
      .expandDims(0)
      .div(255.0);

    // === Predicción de emoción ===
    const predictionsEmotion = model.predict(inputTensor);
    const emotionIndex = predictionsEmotion.argMax(1).dataSync()[0];

    const emotionLabels = ['Enojo', 'Disgustado', 'Asustado', 'Feliz', 'Triste', 'Sorpresa', 'Neutral'];
    const emotion = emotionLabels[emotionIndex];

    // Suavizado
    lastEmotions.push(emotion);
    if (lastEmotions.length > SMOOTHING_FRAMES) lastEmotions.shift();

    const counts = {};
    for (const e of lastEmotions) counts[e] = (counts[e] || 0) + 1;
    const dominantEmotion = Object.keys(counts).reduce((a, b) => counts[a] > counts[b] ? a : b);

    labelEl.innerText = `Emoción detectada: ${dominantEmotion}`;

    // Mostrar emoción sobre el rostro
    ctx.font = "18px Arial";
    ctx.fillStyle = "yellow";
    ctx.fillText(dominantEmotion, x, y > 20 ? y - 5 : y + 15);

    // Hablar solo si cambió y pasó el tiempo mínimo
    const now = Date.now();
    if ('speechSynthesis' in window && dominantEmotion !== lastSpokenEmotion && (now - lastSpeakTime > SPEECH_DELAY)) {
      const utter = new SpeechSynthesisUtterance(`Emoción detectada: ${dominantEmotion}`);
      utter.lang = 'es-ES';
      window.speechSynthesis.speak(utter);
      lastSpokenEmotion = dominantEmotion;
      lastSpeakTime = now;
    }

    inputTensor.dispose();
    predictionsEmotion.dispose();

  } else {
    labelEl.innerText = "Sin rostro ❌";
  }

  requestAnimationFrame(detect);
}

// === INICIO ===
loadModels();