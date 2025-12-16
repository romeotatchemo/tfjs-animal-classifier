function createBinaryModel() {
    console.log("--- Création du Modèle Binaire ---");
    const model = tf.sequential();

    model.add(tf.layers.dense({
        units: 32,
        activation: 'relu',
        inputShape: [10]
    }));

    model.add(tf.layers.dense({
        units: 1,
        activation: 'sigmoid'
    }));

    model.compile({
        optimizer: 'adam',
        loss: 'binaryCrossentropy',
        metrics: ['accuracy']
    });

    return model;
}

async function runBinaryDemo() {
    console.log("%c=== DÉMO 1 : CLASSIFICATION BINAIRE ===", "color: orange; font-weight: bold;");

    const model = createBinaryModel();

    const xs = tf.randomNormal([10, 10]);

    const ys = tf.tensor2d([0, 1, 0, 1, 0, 0, 1, 1, 0, 1], [10, 1]);

    console.log("Lancement de l'entraînement...");

    await model.fit(xs, ys, {
        epochs: 5,
        callbacks: {
            onEpochEnd: (epoch, logs) => console.log(`Epoque ${epoch}: Loss = ${logs.loss.toFixed(4)}`)            
        }
    });

    const prediction = model.predict(tf.randomNormal([1, 10]));

    console.log("Probabilité d'anomalie :");
    prediction.print();
}

// runBinaryDemo()

function createRegressionModel() {
    console.log("--- Création du Modèle de Régression ---");

    const model = tf.sequential();

    model.add(tf.layers.dense({
        units: 32,
        activation: 'relu',
        inputShape: [1]
    }));

    model.add(tf.layers.dense({
        units: 1,
        activation: 'linear'
    }));

    model.compile({
        optimizer: tf.train.adam(0.1),
        loss: 'meanSquaredError',
        metrics: ['mae']
    });

    return model;
}

async function runRegressionDemo() {
    console.log("%c=== DÉMO 2 : RÉGRESSION ===", "color: cyan; font-weight: bold;");

    const model = createRegressionModel();

    const xs = tf.tensor2d([20, 30, 40, 50, 60, 100], [6, 1]);
    const ys = tf.tensor2d([100, 150, 200, 250, 300, 500], [6, 1]);

    console.log("Entraînement Régression (Prix en k€)...");

    await model.fit(xs, ys, {
        epochs: 250,
        verbose: 0,
        callbacks: {
            onEpochEnd: (epoch, logs) => {
                if (epoch % 20 === 0) console.log(`Epoque ${epoch}: Erreur Moyenne = ${logs.mae.toFixed(2)} k€`);
            }
        }
    });

    const surface = tf.tensor2d([80], [1, 1]);
    const prediction = model.predict(surface);

    const prixK = prediction.dataSync()[0];
    console.log(`Estimation pour 80m2 : ${prixK.toFixed(2)} k€ (soit ${Math.round(prixK * 1000)} €)`);

}

runRegressionDemo();