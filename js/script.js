const IMAGE_WIDTH = 224;
const IMAGE_HEIGHT = 224;

const CLASSES = ['Chat', 'Chien', 'Oiseau', 'Lapin', 'Cheval'];

const NUM_CLASSES = CLASSES.length;

const BATCH_SIZE = 25;
const EPOCHS = 1;

const MOBILENET_URL = "https://storage.googleapis.com/tfjs-models/tfjs/mobilenet_v1_0.25_224/model.json";

const localSavePath = 'indexeddb://model-animaux-v1';

let model;


function preprocessImage(tensor) {
    return tf.tidy(() => {
        const resized = tf.image.resizeBilinear(tensor, [IMAGE_WIDTH, IMAGE_HEIGHT]);
        const normalized = resized.div(255.0);

        return normalized;
    });
}

async function loadImageAsTensor(path) {
    const image = new Image();
    image.src = path;
    await image.decode();
    return tf.browser.fromPixels(image);
}

async function loadEntireDataset() {
    console.log("Chargement du fichier dataset.json...");

    const response = await fetch("../dataset-v3/dataset.json");
    const dataList = await response.json();

    const allLabelsArray = [];

    const xsList = [];
    const ysList = [];

    for (let item of dataList) {
        const fullPath = "../dataset-v3/" + item.path;

        const imgTensor = await loadImageAsTensor(fullPath);
        const processed = preprocessImage(imgTensor);
        imgTensor.dispose();

        xsList.push(processed);
        ysList.push(tf.oneHot(item.label, NUM_CLASSES));

        allLabelsArray.push(item.label);
    }
    const xs = tf.stack(xsList);
    const ys = tf.stack(ysList);

    xsList.forEach(t => t.dispose());
    ysList.forEach(t => t.dispose());

    return { xs, ys, allLabelsArray };
}

function createDataPipeline(xs, ys, batchSize = 32, isTraining = false) {
    const size = xs.shape[0];

    const dataset = tf.data.array([...Array(size).keys()]);

    const mapped = dataset.map(idx => {
        const x = xs.gather(idx);
        const y = ys.gather(idx);

        let finalX = x;

        if (isTraining) {
            finalX = augmentImage(finalX);
        }

        return { xs: finalX, ys: y };
    });

    let finalDataset = mapped;

    if (isTraining) {
        finalDataset = finalDataset.shuffle(size);
    }

    return finalDataset.batch(batchSize).prefetch(1);
}

async function visualizeData(dataset, classnames) {
    tfvis.visor().open();

    const histogramSurface = tfvis.visor().surface({
        name: "Distribution des Classes (Histogramme)",
        tab: "Données"
    });

    const imageSurface = tfvis.visor().surface({
        name: "Échantillon (Images + Labels)",
        tab: "Données"
    });

    const dataIterator = await dataset.iterator();
    const batch = await dataIterator.next();

    const { xs, ys } = batch.value;

    const labelsIndexes = ys.argMax(-1).arraySync();

    const histogramData = labelsIndexes.map(i => ({ value: i }));
    const labelNames = labelsIndexes.map(i => classnames[i]);

    tfvis.render.histogram(histogramSurface, histogramData);

    const imageTensors = tf.unstack(xs);

    for (let i = 0; i < imageTensors.length; i++) {
        const container = document.createElement('div');
        container.style = 'display: inline-block; margin: 5px; text-align: center;';

        const canvas = document.createElement('canvas');
        canvas.width = 224;
        canvas.height = 224;

        let imgT = augmentImage(imageTensors[i]);
        if (imgT.shape.length > 3) {
            imgT = imgT.slice([0, 0, 0, 0], [1, IMAGE_WIDTH, IMAGE_HEIGHT, 3]).squeeze();
        }

        await tf.browser.toPixels(imgT, canvas);
        container.appendChild(canvas);

        const labelElement = document.createElement('p');
        labelElement.innerText = labelNames[i];
        container.appendChild(labelElement);

        imageSurface.drawArea.appendChild(container);
    }

    tf.dispose(imageTensors);
    tf.dispose(batch.value);
}

function checkGlobalDatasetBalance(allLabels, classNames) {
    console.log("Lancement de l'analyse globale ...");
    tfvis.visor().open();

    const balanceSurface = tfvis.visor().surface({
        name: `Équilibre Global (sur ${allLabels.length} images)`,
        tab: 'Analyse Globale'
    });

    const counts = {};

    allLabels.forEach(i => {
        const name = classNames[i];
        counts[name] = (counts[name] || 0) + 1;
    });

    console.log("Comptage des classes :", counts);

    const data = Object.entries(counts).map(([label, count]) => ({
        index: label,
        value: count
    }));
    console.log("Données formatées pour le barchart :", data);

    tfvis.render.barchart(balanceSurface, data, {
        xLabel: 'Classe',
        yLabel: "Nombre d'images",
    })

}

function createModel() {
    const model = tf.sequential();

    console.log("Construction de l'architecture CNN ...");

    model.add(tf.layers.conv2d({
        inputShape: [IMAGE_WIDTH, IMAGE_HEIGHT, 3],
        filters: 16,
        kernelSize: 3,
        activation: 'relu',
        padding: 'same'
    }));

    model.add(tf.layers.maxPooling2d({ poolSize: 2, strides: 2 }));

    model.add(tf.layers.conv2d({
        filters: 32,
        kernelSize: 3,
        activation: 'relu',
        padding: 'same'
    }));

    model.add(tf.layers.maxPooling2d({ poolSize: 2, strides: 2 }));

    model.add(tf.layers.conv2d({
        filters: 64,
        kernelSize: 3,
        activation: 'relu',
        padding: 'same'
    }));

    model.add(tf.layers.maxPooling2d({ poolSize: 2, strides: 2 }));

    model.add(tf.layers.flatten());

    model.add(tf.layers.dense({
        units: 128,
        activation: 'relu'
    }));

    model.add(tf.layers.dense({
        units: NUM_CLASSES,
        activation: 'softmax'
    }));

    return model;
}

async function buildTransferModel() {
    console.log("--- 1. Chargement et Extraction ---");

    const mobilnet = await tf.loadLayersModel(MOBILENET_URL);

    const layer = mobilnet.getLayer('conv_pw_13_relu');

    const backbone = tf.model({
        inputs: mobilnet.inputs,
        outputs: layer.output
    });

    console.log("--- 2. Gel des poids (Freezing) ---");

    for (const layer of backbone.layers) {
        layer.trainable = false;
    }

    console.log("--- 3. Reconstruction ---");

    const newModel = tf.sequential();

    newModel.add(backbone);

    newModel.add(tf.layers.flatten());

    newModel.add(tf.layers.dense({
        units: 100,
        activation: 'relu'
    }));

    newModel.add(tf.layers.dropout({
        rate: 0.4
    }));

    newModel.add(tf.layers.dense({
        units: NUM_CLASSES,
        activation: 'softmax'
    }));

    return newModel;
}

function augmentImage(imageTensor) {
    return tf.tidy(() => {
        let img = imageTensor;

        if (Math.random() > 0.4) {
            img = img.transpose([1, 0, 2]).reverse(1);
        }

        if (Math.random() > 0.5) {
            img = tf.image.flipLeftRight(tf.expandDims(img));
            img = img.slice([0, 0, 0, 0], [1, IMAGE_WIDTH, IMAGE_HEIGHT, 3]).squeeze();
        }

        return img;
    });
}

async function showFeatureMaps(model, inputInputImage) {
    console.log("%c--- Visualisation des Feature Maps ---", "font-weight:bold; color:blue;");

    tfvis.visor().open();

    const layer = model.layers[0];

    console.log(`Inspection de la couche : ${layer.name}`);

    const activationModel = tf.model({
        inputs: model.inputs,
        outputs: layer.output
    });

    const inputBatch = inputInputImage.expandDims(0);

    console.log("Input Batch Shape:", inputBatch.shape);

    const activations = activationModel.predict(inputBatch);

    console.log("Activations Output Shape:", activations.shape);

    const surface = tfvis.visor().surface({
        name: "Activation couche 1 (16 filtres)",
        tab: "Feature Maps"
    });

    tf.tidy(() => {

        const filters = activations.squeeze().unstack(2);

        console.log(`Extraction et traitement de ${filters.length} filtres ...`);

        for (let i = 0; i < filters.length; i++) {
            const filterTensor = filters[i];

            const min = filterTensor.min();
            const max = filterTensor.max();

            if (i === 0) {
                console.log(`[Info Filtre 0] Valeurs brutes -> Min: ${min.dataSync()[0].toFixed(3)}, Max: ${max.dataSync()[0].toFixed(3)}`);
                console.log("Application de la normalisation (0-1)...");
            }

            const normalized = filterTensor.sub(min).div(max.sub(min));

            const canvas = document.createElement('canvas');

            canvas.width = filterTensor.shape[1];
            canvas.height = filterTensor.shape[0];

            canvas.style = 'width: 100px; height: 100px; margin: 2px; border: 1px solid #ddd;';

            tf.browser.toPixels(normalized, canvas);

            surface.drawArea.appendChild(canvas);
        }

    });
    inputBatch.dispose();
    activations.dispose();

    console.log("%cVisualisation terminée avec succès.", "color:green;");

}

async function adaptModel(oldModel) {
    console.log(`--- Adaptation du modèle : vers ${NUM_CLASSES} classes ---`);

    const newModel = tf.sequential();

    for (let i = 0; i < oldModel.layers.length - 1; i++) {
        const layer = oldModel.layers[i];

        layer.trainable = false;

        newModel.add(layer);
    }


    newModel.add(tf.layers.dense({
        units: NUM_CLASSES,
        actication: "softmax",
        name: "dense_2"
    }));

    return newModel;
}

function compileModel(model) {
    console.log("--- Compilation du modèle ---");

    model.compile({
        optimizer: tf.train.adam(0.0001),
        loss: 'categoricalCrossentropy',
        metrics: ['accuracy']
    });
    console.log("Modèle compilé : Stratégie Adam + Crossentropy définie.");
}

async function trainModel(model, inputs, labels, valInputs, valLabels) {
    console.log("--- Démarrage de l'entraînement avec .fit() ---");

    const metrics = ['loss', 'val_loss', 'acc', 'val_acc'];

    const container = {
        name: "Suivi de l'entrainement",
        tab: "Performance"
    };

    const fitCallbacks = tfvis.show.fitCallbacks(container, metrics, {
        hieght: 200,
        callbakcs: ['onEpochEnd']
    });

    return await model.fit(inputs, labels, {
        batchSize: BATCH_SIZE,
        epochs: EPOCHS,
        shuffle: true,
        validationData: [valInputs, valLabels],

        callbacks: fitCallbacks
    });
}

async function runTrain() {
    console.log("%c=== Lancement du Pipeline d'Entraînement ===", "color: green; font-weight: bold;");

    console.log("1. Chargement du dataset en mémoire...");
    const { xs, ys, allLabelsArray } = await loadEntireDataset();

    console.log(`Données chargées : ${xs.shape[0]} images trouvées.`);

    console.log("2. Découpage Train / Validation (80/20)...");

    const numTrain = Math.floor(xs.shape[0] * 0.8);

    const [trainXs, valXs] = tf.split(xs, [numTrain, xs.shape[0] - numTrain]);
    const [trainYs, valYs] = tf.split(ys, [numTrain, ys.shape[0] - numTrain]);
    xs.dispose();
    ys.dispose();
    console.log(`    - Entraînement : ${trainXs.shape[0]} images`);
    console.log(`    - Validation   : ${valXs.shape[0]} images`);

    console.log("3. Verification des sauvegardes...");

    let model;

    try {
        model = await tf.loadLayersModel(localSavePath);

        console.log("%c Sauvegarde trouvée ! Reprise de l'entraînement...", "color: green; font-weight: bold;");

        compileModel(model);
    } catch (e) {
        console.log("Pas de sauvegarde. Création d'un nouveau modèle (Départ à 0).");
        model = createModel();
        compileModel(model);
    }

    model.summary();

    console.log("4. Lancement de l'entraînement...");

    await trainModel(model, trainXs, trainYs, valXs, valYs);


    console.log("%c=== Entraînement Terminé ! ===", "color: green; font-weight: bold;");

    console.log("4. Sauvegarde de la progression...");

    await model.save(localSavePath);

    console.log("-> Modèle sauvegardé dans le LocalStorage.");

    tf.dispose([trainXs, trainYs, valXs, valYs]);
}

async function run() {
    const { xs, ys } = await loadEntireDataset();
    console.log("Chargement de l'ancien modèle...");
    let currentModel = await buildTransferModel();

    console.log("Sortie actuelle :", currentModel.layers[currentModel.layers.length - 1].units);

    if (currentModel.layers[currentModel.layers.length - 1].units !== NUM_CLASSES) {
        currentModel = await adaptModel(currentModel);
    }

    compileModel(currentModel);

    console.log("Nouvelle architecture :");
    currentModel.summary();
}

async function saveModel() {
    console.log("Sauvegarde du model de production...");

    let model;
    model = await tf.loadLayersModel("indexeddb://model-animaux-v2");

    if (model) {
        model.compile({ optimizer: 'adam', loss: 'categoricalCrossentropy', metrics: ['accuracy'] });
        model.save("downloads://model-animaux-v2");

        console.log("Model sauvegardé.");
    } else {
        console.error("Erreur de chargement du model.");
    }
}

document.getElementById('saveBtn').addEventListener('click', saveModel);

