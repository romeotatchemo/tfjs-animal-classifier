const TEST_IMAGES = [
    '../assets/test/2_cheval.jpg',
    '../assets/test/cheval_3_mange.jpg',
    '../assets/test/cheval_run.jpg',
    '../assets/test/images (1).jpg',
    '../assets/test/images (4).jpg',
    '../assets/test/images (5).jpg',
    '../assets/test/images (6).jpg',
    '../assets/test/images (7).jpg',
    '../assets/test/images (8).jpg',
    '../assets/test/images (9).jpg',
    '../assets/test/images (10).jpg',
    '../assets/test/images.jpg',
    '../assets/test/lapin-nain-belier.jpg',
    '../assets/test/lapins.jpg',
    '../assets/test/trois_cheval_1.jpg',
];

async function predictSingleImage(model, path) {
    const imgElement = new Image();
    imgElement.src = path;
    await imgElement.decode();

    const tensor = tf.tidy(() => {
        let t = tf.browser.fromPixels(imgElement);
        t = tf.image.resizeBilinear(t, [IMAGE_WIDTH, IMAGE_HEIGHT]);
        t = t.div(255.0);
        return t.expandDims(0);
    });

    const prediction = model.predict(tensor);

    const probabilities = await prediction.data();

    tensor.dispose();
    prediction.dispose();

    return { imgElement, probabilities };
}

async function runTest() {
    console.log("Chargement du modèle...");
    let model = await tf.loadLayersModel("indexeddb://model-animaux-v2");
    if (model) {
        model.compile({ optimizer: 'adam', loss: 'categoricalCrossentropy', metrics: ['accuracy'] });

        const surface = tfvis.visor().surface({ name: 'Crash Test', tab: 'Généralisation' });

        for (const path of TEST_IMAGES) {
            const { imgElement, probabilities } = await predictSingleImage(model, path);

            const container = document.createElement('div');
            container.style = 'display: flex; margin-bottom: 20px; border-bottom: 1px solid #ccc; padding: 10px;';

            imgElement.width = 150;
            container.appendChild(imgElement);

            const graphDiv = document.createElement('div');

            const data = Array.from(probabilities).map((prob, i) => ({
                index: CLASSES[i],
                value: prob
            }));

            await tfvis.render.barchart(graphDiv, data, {
                width: 400,
                height: 150,
                xLabel: 'Confiance',
                yLabel: 'Classe',
                color: 'orange'
            });

            container.appendChild(graphDiv);
            surface.drawArea.appendChild(container);
        }
        console.log("Test terminé.");
    }
}

document.getElementById('testBtn').addEventListener('click', runTest);