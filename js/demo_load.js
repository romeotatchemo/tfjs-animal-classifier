const MOBILENET_URL = "https://storage.googleapis.com/tfjs-models/tfjs/mobilenet_v1_1.0_224/model.json";

async function loadAndInspect() {
    console.log("%c--- 1. TÉLÉCHARGEMENT DU MODÈLE ---", "color: blue; font-weight: bold;");

    try {
        const model = await tf.loadLayersModel(MOBILENET_URL);

        console.log("✅ MobileNet chargé avec succès !");

         console.log("%c--- 2. INSPECTION DE L'ARCHITECTURE ---", "color: blue; font-weight: bold;");

         model.summary();
    } catch (e) {
        console.error("Erreur lors du chargement :", error);
        
    }
}

loadAndInspect();