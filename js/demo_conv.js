const model = tf.sequential();

model.add(tf.layers.conv2d({
    inputShape: [224, 224, 3],
    filters: 16,
    kernelSize: 3,
    strides: 1,
    padding: 'same',
    activation: 'relu'
}));

model.summary();

const fakeImage = tf.randomNormal([1, 224, 224, 3]);

const output = model.predict(fakeImage);

console.log("Forme de l'entrée :", fakeImage.shape);
console.log("Forme de la sortie :", output.shape);

const weights = model.getWeights();

console.log("Taille des filtres (Kernel) :", weights[0].shape);


