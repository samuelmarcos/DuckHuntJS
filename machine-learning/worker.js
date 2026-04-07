importScripts('https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@latest');

const MODEL_PATH = `yolov5n_web_model/model.json`;
const LABELS_PATH = `yolov5n_web_model/labels.json`;
const INPUT_MODEL_DIMENSION = 640
const CLASS_THRESHOLD = 0.4

let _labels = []
let _model = {}

// Inicializa o TensorFlow.js, carrega os rótulos das classes e o modelo YOLOv5n.
// Executa uma inferência com entrada fictícia (warm-up) para que o modelo
// compile os shaders WebGL antes do uso real, evitando lentidão na primeira predição.
async function loadModelAndLabels() {
    await tf.ready()

    _labels = await (await fetch(LABELS_PATH)).json()
    _model = await tf.loadGraphModel(MODEL_PATH)

    // Warm-up: roda o modelo uma vez com tensor de zeros para inicializar a GPU
    const dummyImput = tf.ones(_model.inputs[0].shape)

    await _model.executeAsync(dummyImput)

    tf.dispose(dummyImput)
}
// Redimensiona a imagem para INPUT_MODEL_DIMENSION x INPUT_MODEL_DIMENSION,
// normaliza os pixels para [0, 1] e adiciona a dimensão de batch (shape: [1, 640, 640, 3]).
// Usa tf.tidy para liberar automaticamente os tensores intermediários da memória.
function preprocessImage(input) {
    return tf.tidy(() => {
        const image = tf.browser.fromPixels(input)

        return tf.image
        .resizeBilinear(image, [INPUT_MODEL_DIMENSION, INPUT_MODEL_DIMENSION])
        .div(255)
        .expandDims(0)
    })
}

// Executa a inferência do modelo sobre o tensor pré-processado e retorna os
// dados brutos das detecções: bounding boxes, scores de confiança e índices de classe.
// Libera os tensores de saída da GPU após extrair os dados para a CPU via .data().
async function runInference(tensor) {
    const output = await _model.executeAsync(tensor)
    tf.dispose(tensor)

    // O modelo YOLOv5 retorna [boxes, scores, classes, ...] como lista de tensores
    const [boxes, scores, classes] = output.slice(0, 3)

    // Transfere os dados dos tensores para arrays JavaScript (CPU)
    const[boxesData, scoresData, classesData] = await Promise.all(
        [boxes.data(), scores.data(), classes.data()]
    )

    // Libera todos os tensores de saída da memória da GPU
    output.forEach(t => {
        t.dispose()
    })

    return {
        boxes: boxesData,
        scores: scoresData,
        classes: classesData
    }
}

// Generator que filtra e transforma as detecções brutas em coordenadas de centro
// do objeto detectado, descartando detecções abaixo do CLASS_THRESHOLD e
// retendo apenas objetos da classe 'kite' (pipa/papagaio de papel).
// As coordenadas normalizadas [0,1] são convertidas para pixels usando width/height.
function * processPrediction({boxes, scores, classes}, width, height) {
    for (let index = 0; index < scores.length; index++) {
        // Ignora detecções com confiança abaixo do limiar definido
        if(scores[index] < CLASS_THRESHOLD) continue

        const label = _labels[classes[index]]

        // Filtra apenas a classe alvo do jogo (pipa)
        if (label !== 'kite') continue

        // Extrai as coordenadas normalizadas e converte para pixels
        let [x1, y1, x2, y2] = boxes.slice(index * 4, (index + 1) * 4)
        x1 *=  width
        x2 *=  width
        y1 *=  height
        y2 *=  height

        const boxWidth = x2 - x1
        const boxHeight = y2 - y1
        const centerX = x1 + boxWidth / 2
        const centerY = y1 + boxHeight / 2

        yield {
            x: centerX,
            y: centerY,
            score: (scores[index] * 100).toFixed(2)
        }
    }
}

loadModelAndLabels()


// Listener principal do Web Worker: recebe frames do thread principal,
// executa o pipeline completo (pré-processamento → inferência → filtragem)
// e envia de volta cada detecção válida via postMessage.
self.onmessage = async ({ data }) => {
    if (data.type !== 'predict') return
    if (!_model) return

    const input = preprocessImage(data.image)
    const { width, height } = data.image

    const inferenceResults = await runInference(input)

    for (const prediction of processPrediction(inferenceResults, width, height)) {
        postMessage({
            type: 'prediction',
            ...prediction
        });
    }
};

console.log('🧠 YOLOv5n Web Worker initialized');
