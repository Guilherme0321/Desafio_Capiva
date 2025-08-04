# ⚙️ Configurações do Projeto YOLOv8

## 🔧 Configurações por Tipo de Hardware

### 🚀 GPU Potente (RTX 3070+, 8GB+ VRAM)
```python
training_config = {
    'epochs': 50,
    'batch': 16,
    'imgsz': 640,
    'patience': 10,
    'cache': True,
    'amp': True,
    'workers': 8,
}
```

### 💻 GPU Média (GTX 1660, 4-6GB VRAM)
```python
training_config = {
    'epochs': 30,
    'batch': 8,
    'imgsz': 640,
    'patience': 5,
    'cache': False,
    'amp': True,
    'workers': 4,
}
```

### 🔋 GPU Básica (GTX 1050, 2-4GB VRAM)
```python
training_config = {
    'epochs': 20,
    'batch': 4,
    'imgsz': 416,
    'patience': 3,
    'cache': False,
    'amp': True,
    'workers': 2,
}
```

### 🖥️ Apenas CPU
```python
training_config = {
    'epochs': 10,
    'batch': 2,
    'imgsz': 416,
    'patience': 3,
    'cache': False,
    'amp': False,
    'workers': 1,
}
```

## 📊 Configurações por Objetivo

### 🎯 Máxima Precisão
```python
training_config = {
    'epochs': 100,
    'batch': 8,
    'imgsz': 832,
    'patience': 15,
    'optimizer': 'AdamW',
    'lr0': 0.001,
    'cos_lr': True,
    'augment': True,
}
```

### ⚡ Treinamento Rápido
```python
training_config = {
    'epochs': 10,
    'batch': 16,
    'imgsz': 416,
    'patience': 3,
    'cache': True,
    'augment': False,
}
```

### 🎮 Tempo Real (Inferência)
```python
model_config = {
    'imgsz': 416,
    'conf': 0.5,
    'iou': 0.45,
    'half': True,  # FP16 para GPU
}
```

## 🔍 Configurações de Detecção

### 🎯 Alta Sensibilidade (mais detecções)
```python
detection_config = {
    'conf': 0.1,    # Baixo threshold
    'iou': 0.3,     # Baixo NMS threshold
    'max_det': 1000 # Mais detecções por imagem
}
```

### 🛡️ Alta Precisão (menos falsos positivos)
```python
detection_config = {
    'conf': 0.7,    # Alto threshold
    'iou': 0.5,     # Alto NMS threshold
    'max_det': 100  # Menos detecções por imagem
}
```

### ⚖️ Balanceado (recomendado)
```python
detection_config = {
    'conf': 0.25,   # Threshold padrão
    'iou': 0.45,    # NMS padrão
    'max_det': 300  # Detecções moderadas
}
```

## 📁 Estrutura de Dataset Recomendada

### Opção A: Dataset do Kaggle (Automático)
```python
# O kagglehub baixará automaticamente com esta estrutura:
path/
├── data.yaml           # Configuração principal
├── train/             # 70-80% dos dados
│   ├── images/
│   └── labels/
├── valid/             # 10-15% dos dados  
│   ├── images/
│   └── labels/
└── test/              # 10-15% dos dados
    ├── images/
    └── labels/
```

### Opção B: Dataset Local (Manual)
```
dataset/
├── data.yaml           # Configuração principal
├── train/             # 70-80% dos dados
│   ├── images/
│   └── labels/
├── val/               # 10-15% dos dados
│   ├── images/
│   └── labels/
└── test/              # 10-15% dos dados
    ├── images/
    └── labels/
```

### Exemplo de data.yaml (PPE Dataset)
```yaml
# Dataset PPE (Personal Protective Equipment)
path: .  # caminho do dataset  
train: train/images
val: valid/images
test: test/images

# Classes do dataset PPE
nc: 5  # número de classes
names: ['Hardhat', 'Mask', 'NO-Hardhat', 'NO-Mask', 'NO-Safety Vest', 'Person', 'Safety Cone', 'Safety Vest', 'machinery', 'vehicle']
```

### Como Usar Seu Próprio Dataset
```yaml
# Seu dataset customizado
path: ./meu_dataset
train: train/images
val: val/images  
test: test/images

# Suas classes personalizadas
nc: 3  # número de classes
names: ['classe1', 'classe2', 'classe3']
```

## 🎛️ Ajustes Durante o Treinamento

### Se Loss não diminui:
```python
# Reduzir learning rate
training_config['lr0'] = 0.001

# Aumentar warmup
training_config['warmup_epochs'] = 5

# Verificar dataset
training_config['fraction'] = 0.1  # Testar com 10% dos dados
```

### Se Overfitting:
```python
# Aumentar regularização
training_config['weight_decay'] = 0.001

# Mais augmentação
training_config['degrees'] = 10.0
training_config['translate'] = 0.2
training_config['scale'] = 0.9

# Early stopping
training_config['patience'] = 5
```

### Se Underfitting:
```python
# Mais épocas
training_config['epochs'] = 100

# Learning rate maior
training_config['lr0'] = 0.01

# Modelo maior
model = YOLO('yolov8s.pt')  # ou yolov8m.pt, yolov8l.pt
```

## 📊 Métricas de Avaliação

### Principais Métricas:
- **mAP50**: Precisão média com IoU=0.5 (mais importante)
- **mAP50-95**: Precisão média para IoUs 0.5-0.95
- **Precision**: Proporção de detecções corretas
- **Recall**: Proporção de objetos encontrados

### Valores Bons:
- **mAP50 > 0.5**: Modelo aceitável
- **mAP50 > 0.7**: Modelo bom
- **mAP50 > 0.8**: Modelo excelente

## 🚨 Troubleshooting

### Erro de Memória:
1. Reduzir `batch_size`
2. Reduzir `imgsz`
3. Desabilitar `cache`
4. Usar `amp=True`

### Treinamento Lento:
1. Habilitar `cache=True`
2. Usar `amp=True`
3. Aumentar `workers`
4. Usar SSD para dataset

### Baixa Precisão:
1. Mais épocas
2. Verificar qualidade das anotações
3. Balancear dataset
4. Ajustar augmentação

### Problemas com Dataset:
1. **Download Kaggle falha**: 
   - Verificar conexão com internet
   - Usar dataset local como alternativa
   - Tentar download manual do Kaggle
2. **Dataset não encontrado**:
   - Se usando Kaggle: Verificar se variável `path` foi definida
   - Se usando local: Verificar se pasta `archive/` existe
   - Verificar se `data.yaml` está no local correto
3. **Erro de caminho**:
   - Usar `os.path.join(path, 'data.yaml')` para Kaggle
   - Usar `"archive/data.yaml"` para dataset local

## 🔄 Comandos Úteis

### Retomar Treinamento:
```python
training_config['resume'] = './runs/train/exp/weights/last.pt'
```

### Treinar Apenas Algumas Classes:
```python
# No data.yaml, mantenha apenas as classes desejadas
names: ['person', 'helmet']  # Exemplo com 2 classes
nc: 2
```

### Validação Durante Treinamento:
```python
training_config['val'] = True
training_config['plots'] = True
```

## 📈 Monitoramento

### Arquivos para Acompanhar:
- `results.png`: Gráficos de loss e métricas
- `confusion_matrix.png`: Matriz de confusão
- `F1_curve.png`: Curva F1-Score
- `PR_curve.png`: Precision-Recall

### Tensorboard (Opcional):
```bash
# Instalar tensorboard
pip install tensorboard

# Visualizar logs
tensorboard --logdir runs/train
```

---
**Use essas configurações como ponto de partida e ajuste conforme seus resultados!** 🎯
