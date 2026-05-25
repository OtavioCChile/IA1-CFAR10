import os
import numpy as np
import tensorflow as tf
from fastapi import FastAPI, HTTPException
from keras.preprocessing import image

# Inicializa o app FastAPI
app = FastAPI(title="API de Reconhecimento CIFAR-10")

# Classes do CIFAR-10 mapeadas em português
CLASS_NAMES = ['avião', 'automóvel', 'pássaro', 'gato', 'cervo', 
               'cachorro', 'sapo', 'cavalo', 'navio', 'caminhão']

# Carrega o modelo globalmente para não precisar recarregar a cada requisição
MODEL_PATH = 'modelo_cifar10.h5'
if os.path.exists(MODEL_PATH):
    model = tf.keras.models.load_model(MODEL_PATH)
    print("Modelo carregado com sucesso!")
else:
    model = None
    print(f"Aviso: Modelo não encontrado em {MODEL_PATH}")

def preprocess_and_predict(img_path: str) -> str:

    #Função auxiliar para processar a imagem e fazer a predição.
    if not os.path.exists(img_path):
        raise FileNotFoundError(f"Arquivo não encontrado: {img_path}")
        
    # Carrega e redimensiona a imagem
    img = image.load_img(img_path, target_size=(32, 32))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array /= 255.0  # Normalização igual ao treinamento
    
    # Faz a predição
    prediction = model.predict(img_array)
    predicted_class_index = np.argmax(prediction)
    
    return CLASS_NAMES[predicted_class_index]

@app.get("/")
def root():
    return {"mensagem": "API CIFAR-10 online. Acesse /docs para ver os endpoints."}

@app.get("/predict/{image_id}")
def predict_single_image(image_id: int):
    # Prediz a classe de uma única imagem pelo seu número.
    if model is None:
        raise HTTPException(status_code=500, detail="Modelo não foi carregado corretamente.")
        
    img_path = f"fotos/{image_id}.jpg"
    try:
        resultado = preprocess_and_predict(img_path)
        return {"imagem": f"{image_id}.jpg", "predicao": resultado}
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail=f"Imagem {image_id}.jpg não encontrada na pasta 'fotos'.")

@app.get("/predict_all")
def predict_all_images():
    # Varre as imagens de 0.jpg a 19.jpg na pasta 'fotos' e retorna as predições.
    if model is None:
        raise HTTPException(status_code=500, detail="Modelo não foi carregado corretamente.")
        
    resultados = {}
    for i in range(20):
        img_path = f"fotos/{i}.jpg"
        try:
            predicao = preprocess_and_predict(img_path)
            resultados[f"{i}.jpg"] = predicao
        except FileNotFoundError:
            resultados[f"{i}.jpg"] = "Erro: Imagem ausente"
            
    return {"total_analisado": len(resultados), "resultados": resultados}


# RODAR:
# uvicorn main:app --reload
