function trainHistoryToDataSeries(modelHistory) {
    const series = { train_acc: [], train_loss: [], val_acc: [], val_loss: [], epoch_time: [] };

    modelHistory.epoch.forEach(ep => {
        series.train_acc.push({ x: ep, y: modelHistory.history.acc[ep] });
        series.train_loss.push({ x: ep, y: modelHistory.history.loss[ep] });
        series.val_acc.push({ x: ep, y: modelHistory.history.val_acc[ep] });
        series.val_loss.push({ x: ep, y: modelHistory.history.val_loss[ep] });
        series.epoch_time.push({ x: ep, y: modelHistory.history.epoch_time[ep] });
    });

    return series;
}

function displayComparisionChart(series, scratchData, transfertData, type) {
    if (["train_acc", "train_loss", "val_acc", "val_loss", "epoch_time"].includes(type)) {
        const data = { values: [scratchData[type], transfertData[type]], series }
        const surface = { name: type.replace('_', ' '), tab: 'Comparison' };
        tfvis.render.linechart(surface, data);
    }
}

const localSavePathV1 = 'indexeddb://model-animaux-v1';

const scratchcontainer = { name: 'Entrainement : From Scratch', tab: 'Duel' };
const transfertcontainer = { name: 'Entrainement : From Transfered', tab: 'Duel' };

function customHistoryCallback(history, surface) {
    let start;

    return {
        onEpochBegin: () => {
            start = performance.now();
        },

        onEpochEnd: (epoch, logs) => {
            history.epoch.push(epoch);
            history.history.acc.push(logs.acc);
            history.history.loss.push(logs.loss);
            history.history.val_acc.push(logs.val_acc);
            history.history.val_loss.push(logs.val_loss);

            history.history.epoch_time.push(performance.now() - start);

            tfvis.show.history(surface, history, ['loss', 'val_loss', 'acc', 'val_acc'])
        }
    }
}

async function runDuel() {
    console.log("Préparation des données...");

    const { xs, ys } = await loadEntireDataset();
    const numTrain = Math.floor(xs.shape[0] * 0.8);

    const trainXs = xs.slice([0], [numTrain]);
    const trainYs = ys.slice([0], [numTrain]);
    const valXs = xs.slice([numTrain], [xs.shape[0] - numTrain]);
    const valYs = ys.slice([numTrain], [ys.shape[0] - numTrain]);

    tf.dispose([xs, ys]);

    const trainDataset = createDataPipeline(trainXs, trainYs, 16, true);
    const valDataset = createDataPipeline(valXs, valYs, 16, false);

    // console.log("## ROUND 1 : From Scratch");

    // const modelScratch = createModel();
    // modelScratch.compile({ optimizer: 'adam', loss: 'categoricalCrossentropy', metrics: ['accuracy'] });

    // const scratchHistory = { epoch: [], history: { loss: [], val_loss: [], acc: [], val_acc: [], epoch_time: [] } };

    // await modelScratch.fitDataset(trainDataset, {
    //     epochs: 20,
    //     validationData: valDataset,
    //     callbacks: [customHistoryCallback(scratchHistory, scratchcontainer)]
    // });

    // console.log("Fin Round 1", scratchHistory);


    console.log("## ROUND 2 : Transfer Learning");

    const modelTransfer = await buildTransferModel();
    modelTransfer.compile({ optimizer: tf.train.adam(0.0001), loss: 'categoricalCrossentropy', metrics: ['accuracy'] });

    const transferedHistory = { epoch: [], history: { loss: [], val_loss: [], acc: [], val_acc: [], epoch_time: [] } };

    await modelTransfer.fitDataset(trainDataset, {
        epochs: 20,
        validationData: valDataset,
        callbacks: [customHistoryCallback(transferedHistory, transfertcontainer)]
    });

    await modelTransfer.save(localSavePathV1);

    const fromScratchSeries = trainHistoryToDataSeries(scratchHistory);
    const transferedHistorySeries = trainHistoryToDataSeries(transferedHistory);
    const series = ["Scratch", "Transfert"];

    displayComparisionChart(series, fromScratchSeries, transferedHistorySeries, "train_acc");
    displayComparisionChart(series, fromScratchSeries, transferedHistorySeries, "train_loss");
    displayComparisionChart(series, fromScratchSeries, transferedHistorySeries, "val_acc");
    displayComparisionChart(series, fromScratchSeries, transferedHistorySeries, "val_loss");
    displayComparisionChart(series, fromScratchSeries, transferedHistorySeries, "epoch_time");

    console.log("Duel terminé.");

}

document.getElementById('trainBtn').addEventListener('click', runDuel);