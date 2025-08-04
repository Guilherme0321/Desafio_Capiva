# 🚀 Guia de Execução Rápida - YOLOv8

## ⚡ Início Rápido (5 minutos)

### 1. Abrir o Projeto
1. Abra o VS Code
2. Abra a pasta `projeto_da_capivara`
3. Abra o arquivo `projeto.ipynb`

### 2. Executar Células na Ordem

#### ✅ **Células 1-4: Instalação**
```python
# Célula 2: Instalar PyTorch
!pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# Célula 3: Instalar Ultralytics  
!pip install ultralytics

# Célula 4: Importar bibliotecas
from ultralytics import YOLO
import torch
import os
```

#### ✅ **Células 6-10: Dataset (Escolha uma opção)**

**Opção A - Download Automático (Recomendado):**
```python
# Célula 6: Instalar kagglehub
!pip install kagglehub

# Célula 7: Baixar dataset do Kaggle
import kagglehub
path = kagglehub.dataset_download("shlokraval/ppe-dataset-yolov8")
print("Path to dataset files:", path)

# Célula 9: Configurar caminho
data_path = os.path.join(path, 'data.yaml')

# Célula 10: Verificar configuração
with open(data_path, 'r') as f:
    print(f.read())
```

**Opção B - Dataset Local:**
```python
# Célula 10: Usar dataset local (descomente a linha)
data_path = "archive/data.yaml"  # Descomente esta linha
with open(data_path, 'r') as f:
    print(f.read())
```

#### ✅ **Células 12-13: Testar GPU/CPU**
```python
# Verificar compatibilidade CUDA
def check_cuda_compatibility():
    # ... código da função ...

cuda_works = check_cuda_compatibility()
device = 'cuda' if cuda_works else 'cpu'
print(f"Usando dispositivo: {device}")
```

### 3. Opção A: Treinar Modelo (30+ minutos)

#### ✅ **Células 17-22: Treinamento**
```python
# Célula 17: Carregar modelo
model = YOLO('yolov8n.pt')

# Célula 19: Criar diretórios
checkpoint_dir = './runs/train/exp'
os.makedirs(checkpoint_dir, exist_ok=True)

# Célula 20: Configurar treinamento
training_config = {
    'data': data_path,
    'epochs': 10,  # Comece com 10 épocas
    'batch': 8,    # Reduza para 4 se tiver pouca memória
    'device': device,
    # ... resto da configuração
}

# Célula 22: EXECUTAR TREINAMENTO (demora!)
results = model.train(**training_config)

# Célula 24: Salvar modelo
model.save('./runs/train/yolo_experiment/final_model.pt')
```

### 4. Opção B: Usar Modelo Pré-treinado (2 minutos)

#### ✅ **Células 26-29: Teste Rápido**
```python
# Célula 26: Importar bibliotecas de visualização
import matplotlib.pyplot as plt
import cv2
from PIL import Image
import numpy as np

# Célula 27: Carregar modelo (usará pré-treinado se não houver treinado)
best_model_path = './runs/train/yolo_experiment/weights/best.pt'
if os.path.exists(best_model_path):
    model = YOLO(best_model_path)
else:
    model = YOLO('yolov8n.pt')  # Modelo pré-treinado

# Célula 28: Fazer predição
image_path = 'teste1.webp'
results = model.predict(source=image_path, save=True, conf=0.25, device=device)

# Célula 29: Ver resultados
# ... código para analisar detecções
```

## 🎯 Resultados Esperados

### Após Treinamento
```
✅ Modelo salvo em: ./runs/train/yolo_experiment/weights/best.pt
✅ Gráficos de métricas em: ./runs/train/yolo_experiment/results.png
```

### Após Predição
```
✅ Imagem com detecções em: ./runs/detect/test_result/teste1.webp
✅ Coordenadas em: ./runs/detect/test_result/labels/teste1.txt
```

## 🔧 Ajustes Rápidos

### Se der erro de memória:
```python
training_config['batch'] = 4  # ou 2
```

### Se não tiver GPU:
```python
training_config['device'] = 'cpu'
training_config['batch'] = 2
```

### Para testar com sua própria imagem:
```python
image_path = 'caminho/para/sua/imagem.jpg'  # Altere aqui
```

## 📊 Como Interpretar os Resultados

### Console Output
```
Fazendo predição na imagem: teste1.webp
Predição concluída!
Resultados salvos em: ./runs/detect/test_result/

=== Resultado 1 ===
Imagem: teste1.webp
Número de detecções: 3
  Detecção 1:
    Classe: person
    Confiança: 0.856
    Coordenadas: x1=245.0, y1=123.0, x2=456.0, y2=789.0
```

### Arquivos Gerados
- **Imagem com caixas**: `./runs/detect/test_result/teste1.webp`
- **Coordenadas**: `./runs/detect/test_result/labels/teste1.txt`

## ⚠️ Problemas Comuns

| Erro | Solução |
|------|---------|
| `CUDA out of memory` | Reduza `batch` para 4 ou 2 |
| `data.yaml not found` | Use Opção A (Kaggle) ou verifique se `archive/` existe |
| `No module named 'ultralytics'` | Execute a célula 3 novamente |
| `No module named 'kagglehub'` | Execute a célula 6 novamente |
| Predição muito lenta | Use GPU ou reduza tamanho da imagem |
| Download Kaggle falha | Use Opção B (dataset local) |

## 🎉 Próximos Passos

1. **Teste com suas próprias imagens**
2. **Ajuste o threshold de confiança** (`conf=0.1` para mais detecções)
3. **Treine por mais épocas** para melhor precisão
4. **Experimente diferentes tamanhos de imagem** (`imgsz=832`)

---
**Tempo total estimado**: 5-40 minutos (dependendo se treinar ou não)
