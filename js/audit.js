async function evaluateModel(model, testXs, testYs) {
    console.log("--- Lancement de l'Audit ---");

    const predictionData = tf.tidy(() => {
        const preds = model.predict(testXs);

        return {
            preds: preds.argMax(-1),
            labels: testYs.argMax(-1)
        }
    });

    const preds = await predictionData.preds.array();
    const labels = await predictionData.labels.array();

    predictionData.preds.dispose();
    predictionData.labels.dispose();

    return {preds, labels};
}

async function showConfusionMatrix(preds, labels) {
    const container = { name: 'Matrice de Confusion', tab: 'Audit Final' };

    const confusion = await tfvis.metrics.confusionMatrix(tf.tensor1d(labels), tf.tensor1d(preds));
    tfvis.render.confusionMatrix(container, {values: confusion, tickLabels: CLASSES});
}

async function runFinalAudit() {
    const { xs, ys } = await loadEntireDataset();

    const numTrain = Math.floor(xs.shape[0] * 0.8);
    const trainXs = xs.slice([0], [numTrain]);
    const trainYs = ys.slice([0], [numTrain]);
    const valXs = xs.slice([numTrain], [xs.shape[0] - numTrain]);
    const valYs = ys.slice([numTrain], [ys.shape[0] - numTrain]);

    const trainDataset = createDataPipeline(trainXs, trainYs, 16, true);
    const valDataset = createDataPipeline(valXs, valYs, 16, false);

    console.log("Préparation du modèle...");
    let model = await buildTransferModel();

    if (model.layers[model.layers.length-1].units !== NUM_CLASSES) { model = await adaptModel(model); } 

    compileModel(model);

    console.log("Entraînement...");
    await model.fitDataset(trainDataset, {
        epochs: 20,
        validationData: valDataset,
        callbacks: {onEpochEnd: (epoch, logs) => console.log(`==> Epoch[${epoch}] --> Acc: ${logs.acc} - Loss: ${logs.loss} ## Val Acc: ${logs.val_acc} - Val Loss: ${logs.val_loss}`)
        }
    });

    const {preds, labels} = await evaluateModel(model, valXs, valYs);

    await showConfusionMatrix(preds, labels);

    model.save("indexeddb://model-animaux-v2");

    console.log("Terminé.");
}

document.getElementById('trainBtn').addEventListener('click', runFinalAudit);