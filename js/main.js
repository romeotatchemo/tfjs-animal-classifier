

const MODEL_PATH = './model/model-animaux-v2.json';
const MODEL_IDB_PATH = 'indexeddb://model-animaux-v2';
const BACKENDS_TO_TEST = ['webgl', 'wasm'];

const CLASSES = ['Chat', 'Chien', 'Oiseau', 'Lapin', 'Cheval'];

const fileInput = document.getElementById('image-upload');
const browseBtn = document.getElementById('browse-btn');
const dropZone = document.getElementById('drop-zone');
const dropText = document.getElementById('drop-text');
const previewImg = document.getElementById('image-preview');
const previewCaption = document.getElementById('preview-caption');
const predictBtn = document.getElementById('predict-btn');
const resetBtn = document.getElementById('reset-btn');
const loader = document.getElementById('loader');
const loaderText = document.getElementById('loader-text');
const resultContainer = document.getElementById('result-container');
const modelLabel = document.getElementById('model-label');

let model = null;
let activeImage = null;

// --- Utility helpers ---
function showLoader(text = 'Analyse en cours…') {
  loaderText.textContent = text;
  loader.classList.remove('hidden');
  loader.setAttribute('aria-hidden', 'false');
}
function hideLoader() {
  loader.classList.add('hidden');
  loader.setAttribute('aria-hidden', 'true');
}
function setModelStatus(text) {
  modelLabel.textContent = text;
}
function setPreview(src, fileName = '') {
  previewImg.src = src;
  previewImg.style.display = 'block';
  previewCaption.textContent = fileName || 'Image prête à être analysée';
}
function clearPreview() {
  previewImg.src = '';
  previewImg.style.display = 'none';
  previewCaption.textContent = 'Aucune image sélectionnée';
  resultContainer.innerHTML = '<p class="muted">Aucune prédiction pour le moment.</p>';
}
function enableControls(enabled = true) {
  predictBtn.disabled = !enabled;
  resetBtn.disabled = !enabled;
}

async function loadModelOnce() {
  if (model) return 0;

  try {
    setModelStatus('chargement...');
    showLoader('Vérification du cache...');

    const t0 = performance.now();

    try {
      model = await tf.loadLayersModel(MODEL_IDB_PATH);
      console.log('Modèle chargé depuis IndexedDB (offline ready)');
    } catch (e) {
      console.log('Modèle non trouvé en cache, chargement réseau…');
      showLoader('Téléchargement du modèle...');
      model = await tf.loadLayersModel(MODEL_PATH);

      await model.save(MODEL_IDB_PATH);
      console.log('Modèle sauvegardé dans IndexedDB');
    }
    
    const t1 = performance.now();

    const currentBackend = tf.getBackend();
    setModelStatus('prêt ✅');

    const loadTime = (t1 - t0).toFixed(2);

    console.log('Temps de chargement total du modèle (ms):', loadTime);
    
    console.log('Model loaded', model);
    console.log(`Backend par défaut actif : ${currentBackend}`);

    return loadTime;

  } catch (err) {
    console.error('Erreur chargement modèle', err);
    setModelStatus('erreur (vérifier la console)');
    alert('Impossible de charger le modèle. Vérifie le chemin et la console.');

    return -1;
  }
}



browseBtn.addEventListener('click', (e) => {
  e.preventDefault();
  fileInput.click();
});

fileInput.addEventListener('change', (evt) => {
  const f = evt.target.files && evt.target.files[0];
  handleFile(f);
});

function handleFile(file) {
  if (!file) return;

  if (!file.type.startsWith('image/')) {
    alert('Veuillez sélectionner un fichier image (JPG, PNG, ...).');
    return;
  }

  const reader = new FileReader();
  reader.onload = (e) => {
    setPreview(e.target.result, file.name);
    activeImage = new Image();
    activeImage.src = e.target.result;
    activeImage.onload = () => {
      enableControls(true);
    };
  };
  reader.readAsDataURL(file);
}

['dragenter', 'dragover'].forEach(ev => {
  dropZone.addEventListener(ev, (e) => {
    e.preventDefault();
    e.stopPropagation();
    dropZone.classList.add('dragover');
    dropText.textContent = 'Relâchez pour importer l’image';
  });
});
['dragleave', 'drop', 'dragend'].forEach(ev => {
  dropZone.addEventListener(ev, (e) => {
    e.preventDefault();
    e.stopPropagation();
    dropZone.classList.remove('dragover');
    dropText.textContent = 'Glisser-déposer une image ici ou choisir un fichier';
  });
});

dropZone.addEventListener('drop', (e) => {
  const dt = e.dataTransfer;
  const file = dt.files && dt.files[0];
  handleFile(file);
});

dropZone.addEventListener('keypress', (e) => {
  if (e.key === 'Enter' || e.key === ' ') {
    fileInput.click();
  }
});

function preprocessImage(imageElement) {
  return tf.tidy(() => {
    let tensor = tf.browser.fromPixels(imageElement).toFloat();
    if (tensor.shape[2] === 4) {
      tensor = tensor.slice([0, 0, 0], [-1, -1, 3]);
    }
    const resized = tf.image.resizeBilinear(tensor, [224, 224]);
    const normalized = resized.div(255.0);
    const batched = normalized.expandDims(0);
    return batched;
  });
}

async function measurePrediction(model, inputTensor) {
  let predTensor;

  const timedResult = await tf.time(() => {
    predTensor = model.predict(inputTensor);
    return predTensor.data();
  });

  const data = await predTensor.data();

  return {
    data,
    tensor: predTensor,
    kernelMs: timedResult.kernelMs,
    wallMs: timedResult.wallMs
  };
}

async function predictFromImage() {
  if (!model) {
    
    const loadTime = await loadModelOnce();
    if (loadTime === -1) return;
    console.log(`Le modèle (Lazy) a été chargé en ${loadTime} ms.`);
  }
  if (!activeImage) {
    alert('Aucune image chargée.');
    return;
  }

  try {
    showLoader('Prétraitement de l\'image…');

    await new Promise(r => setTimeout(r, 80));
    const inputTensor = preprocessImage(activeImage);

    // let results = {};

    // for (const backend of BACKENDS_TO_TEST) {
    //   results[backend] = await runBenchmark(backend, inputTensor, model);
    // }

    showLoader('Exécution du modèle…');

    const preds = model.predict(inputTensor);

    const data = await preds.data();    
    
    inputTensor.dispose();
    preds.dispose();

    // const memory = tf.memory();
    // console.log(`Tenseurs restants : ${memory.numTensors}`);

    // console.log('--- RÉSULTATS COMPARATIFS ---');

    // console.log('WebGL :', results.webgl, 'ms');

    // console.log('WASM  :', results.wasm, 'ms');

    // console.log('WASM  :', results.wasm, 'ms');

    // const speedup = (results.wasm / results.webgl).toFixed(2);

    // console.log(`WebGL est ${speedup}x plus rapide que WASM sur cette machine`);

    hideLoader();
    renderResults(Array.from(data));
  } catch (err) {
    console.error('Erreur prédiction:', err);
    hideLoader();
    alert('Erreur pendant la prédiction. Vérifie la console pour détails.');
  }
}

// --- Resultats UI ---
function renderResults(probabilities) {
  const pairs = probabilities.map((p, i) => ({ label: CLASSES[i] || `Classe ${i}`, prob: p * 100 }));
  pairs.sort((a, b) => b.prob - a.prob);

  resultContainer.innerHTML = ''; // clear

  pairs.forEach((r, idx) => {
    const row = document.createElement('div');
    row.className = 'result-row';

    const label = document.createElement('div');
    label.className = 'result-label';
    label.textContent = r.label + (idx === 0 ? ' ⭐' : '');

    const progWrap = document.createElement('div');
    progWrap.className = 'prog';

    const bar = document.createElement('div');
    bar.className = 'bar';

    setTimeout(() => {
      bar.style.width = `${Math.min(100, Math.round(r.prob))}%`;
    }, 60);

    progWrap.appendChild(bar);

    const percent = document.createElement('div');
    percent.className = 'result-percent';
    percent.textContent = `${r.prob.toFixed(1)}%`;

    row.appendChild(label);
    row.appendChild(progWrap);
    row.appendChild(percent);

    resultContainer.appendChild(row);
  });
}

// --- Buttons ---
predictBtn.addEventListener('click', async () => {
  predictBtn.disabled = true;
  enableControls(false);
  await predictFromImage();
  enableControls(true);
});

resetBtn.addEventListener('click', () => {
  activeImage = null;
  fileInput.value = '';
  clearPreview();
  enableControls(false);
});

// Init state
clearPreview();
enableControls(false);

async function warmUpModel() {
  if (!model) return;
  try {
    const fake = tf.zeros([1, 224, 224, 3]);
    model.predict(fake).dispose();
    fake.dispose();
    console.log('Model warmed up');
  } catch (e) {
    console.warn('Warmup failed', e);
  }
}

(async function waitModelAndWarm() {
  while (model === null) {
    await new Promise(r => setTimeout(r, 200));
  }
  warmUpModel();
})();


async function runBenchmark(backendName, inputTensor, model) {
  tf.setBackend(backendName);
  await tf.ready();

  const warmUpTensor = model.predict(inputTensor);
  await warmUpTensor.data();

  warmUpTensor.dispose();

  let outputTensor;

  const timing = await tf.time(() => {
    outputTensor = model.predict(inputTensor);

    return outputTensor.data();
  });

  await outputTensor.data();

  const memory = tf.memory();

   console.log(`--- [${backendName.toUpperCase()}] ---`);

   console.log(`Kernel time : ${timing.kernelMs.toFixed(2)} ms`);

   console.log(`Wall time   : ${timing.wallMs.toFixed(2)} ms`);

   console.log(`Tensors     : ${memory.numTensors}`);

   return timing.wallMs;
}

if ('serviceWorker' in navigator) {
  window.addEventListener('load', () => {
    navigator.serviceWorker
      .register('./sw.js')
      .then(() => console.log('Service Worker enregistré'))
      .catch(err => console.error('SW error:', err));
  });
}