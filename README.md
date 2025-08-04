# Projeto de Detecção de Objetos com YOLOv8

Este projeto implementa um sistema de detecção de objetos usando o YOLOv8 (You Only Look Once version 8) da Ultralytics. O projeto foi desenvolvido para treinar um modelo customizado e realizar inferências em imagens.

## 📋 Índice

- [Pré-requisitos](#pré-requisitos)
- [Estrutura do Projeto](#estrutura-do-projeto)
- [Instalação](#instalação)
- [Como Usar](#como-usar)
- [Configurações](#configurações)
- [Resultados](#resultados)
- [Solução de Problemas](#solução-de-problemas)

## 🔧 Pré-requisitos

### Hardware
- **GPU NVIDIA recomendada** (para treinamento mais rápido)
- Pelo menos 8GB de RAM
- Espaço em disco: ~5GB para dataset e modelos

### Software
- Python 3.8 ou superior
- CUDA 12.1 (se usando GPU NVIDIA)
- VS Code com extensão Jupyter

## 📁 Estrutura do Projeto

```
projeto_da_capivara/
├── projeto.ipynb           # Notebook principal
├── README.md              # Esta documentação
├── yolov8n.pt            # Modelo YOLOv8 pré-treinado
├── teste1.webp          # Imagem de teste 1
├── teste2.webp          # Imagem de teste 2
├── archive/              # Dataset
│   ├── data.yaml        # Configuração do dataset
│   ├── train/           # Imagens de treinamento
│   ├── valid/           # Imagens de validação
│   └── test/            # Imagens de teste
└── runs/                # Resultados dos treinamentos e detecções
    ├── train/           # Checkpoints e métricas do treinamento
    └── detect/          # Resultados das detecções
```

## ⚙️ Instalação

### 1. Clonagem/Download do Projeto
```bash
git clone https://github.com/Guilherme0321/Desafio_Capiva.git
cd projeto_da_capivara

# Ou simplesmente baixe e extraia os arquivos
```

### 2. Instalação das Dependências
Abra o notebook `projeto.ipynb` no VS Code e execute as células na ordem:

#### Célula 2: Instalar PyTorch com suporte CUDA
```python
!pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

#### Célula 3: Instalar Ultralytics
```python
!pip install ultralytics
```

#### Célula 6: Instalar Kagglehub (Opcional - para download automático do dataset)
```python
!pip install kagglehub
```

### 3. Verificação da Instalação
Execute a célula 4 para importar as bibliotecas:
```python
from ultralytics import YOLO
import torch
import os
```

## 🚀 Como Usar

### Passo 1: Preparação do Dataset

**Você tem duas opções para obter o dataset:**

#### Opção A: Download Automático do Kaggle (Recomendado)

1. **Instalar kagglehub**: Execute a célula 6:
```python
!pip install kagglehub
```

2. **Baixar dataset automaticamente**: Execute a célula 7:
```python
import kagglehub
path = kagglehub.dataset_download("shlokraval/ppe-dataset-yolov8")
print("Path to dataset files:", path)
```

3. **Configurar caminho do dataset**: Execute a célula 9:
```python
data_path = os.path.join(path, 'data.yaml')
```

4. **Verificar configuração**: Execute a célula 10:
```python
with open(data_path, 'r') as f:
    print(f.read())
```

#### Opção B: Dataset Local (se já baixou manualmente)

1. **Verificar o dataset local**: Execute a célula 10, mas primeiro descomente a linha:
```python
# Se baixou localmente, descomente esta linha:
data_path = "archive/data.yaml"

with open(data_path, 'r') as f:
    print(f.read())
```

2. **Estrutura esperada do dataset**:
   - `data.yaml`: Arquivo de configuração com caminhos e classes
   - Pastas `train/`, `valid/`, `test/` com subpastas `images/` e `labels/`

### Passo 2: Verificação de Compatibilidade

Execute as células 12-13 para verificar se CUDA está disponível:
```python
def check_cuda_compatibility():
    # Função que verifica compatibilidade com GPU
    ...

cuda_works = check_cuda_compatibility()
device = 'cuda' if cuda_works else 'cpu'
print(f"Usando dispositivo: {device}")
```

**Saídas esperadas**:
- ✅ Com GPU: `Usando dispositivo: cuda`
- ⚠️ Sem GPU: `Usando dispositivo: cpu`

### Passo 3: Configuração do Treinamento

#### 3.1 Carregar Modelo Base (Célula 17)
```python
model = YOLO('yolov8n.pt')
```

#### 3.2 Configurar Diretórios (Célula 19)
```python
checkpoint_dir = './runs/train/exp'
os.makedirs(checkpoint_dir, exist_ok=True)
```

#### 3.3 Configurações de Treinamento (Célula 20)
```python
training_config = {
    'data': data_path,           # Dataset
    'epochs': 10,                # Número de épocas (ajuste conforme necessário)
    'imgsz': 640,               # Tamanho da imagem
    'batch': 8,                 # Tamanho do batch (reduza se tiver pouca memória)
    'device': device,           # GPU/CPU
    'patience': 3,              # Early stopping
    # ... outras configurações
}
```

### Passo 4: Executar o Treinamento

Execute a célula 22 para iniciar o treinamento:
```python
results = model.train(**training_config)
```

**⏱️ Tempo estimado**: 
- Com GPU: 15-30 minutos (10 épocas)
- Sem GPU: 2-4 horas (10 épocas)

### Passo 5: Salvar o Modelo

Execute a célula 24 para salvar o modelo final:
```python
model.save('./runs/train/yolo_experiment/final_model.pt')
```

### Passo 6: Testar o Modelo

#### 6.1 Importar Bibliotecas de Visualização (Célula 26)
```python
import matplotlib.pyplot as plt
import cv2
from PIL import Image
import numpy as np
```

#### 6.2 Carregar Modelo Treinado (Célula 27)
```python
best_model_path = './runs/train/yolo_experiment/weights/best.pt'
if os.path.exists(best_model_path):
    model = YOLO(best_model_path)
    print(f"Modelo carregado de: {best_model_path}")
else:
    model = YOLO('yolov8n.pt')  # Fallback para modelo pré-treinado
```

#### 6.3 Fazer Predições (Célula 28)
```python
image_path = 'teste1.webp'  # Altere para sua imagem
results = model.predict(
    source=image_path, 
    save=True, 
    conf=0.25,  # Threshold de confiança
    device=device
)
```

#### 6.4 Analisar Resultados (Célula 29)
```python
# Código para analisar e exibir detalhes das detecções
```

## ⚙️ Configurações Importantes

### Ajuste de Parâmetros

| Parâmetro | Descrição | Valores Sugeridos |
|-----------|-----------|-------------------|
| `epochs` | Número de épocas | 10-100 (mais para datasets maiores) |
| `batch` | Tamanho do batch | 4-16 (reduza se tiver pouca memória) |
| `imgsz` | Tamanho da imagem | 640 (padrão), 416, 832 |
| `conf` | Threshold de confiança | 0.25 (padrão), 0.1-0.9 |
| `patience` | Early stopping | 3-10 épocas |

### Otimização para Hardware

#### GPU com pouca memória (< 6GB):
```python
training_config.update({
    'batch': 4,
    'workers': 2,
    'cache': False
})
```

#### CPU apenas:
```python
training_config.update({
    'batch': 2,
    'workers': 1,
    'amp': False
})
```

## 📊 Resultados

### Arquivos Gerados

Após o treinamento, você encontrará:

```
runs/train/yolo_experiment/
├── weights/
│   ├── best.pt          # Melhor modelo (use este para inferência)
│   └── last.pt          # Último checkpoint
├── results.png          # Gráficos de métricas
├── confusion_matrix.png # Matriz de confusão
├── F1_curve.png        # Curva F1
└── PR_curve.png        # Curva Precision-Recall
```

### Interpretação das Métricas

- **mAP50**: Mean Average Precision com IoU=0.5
- **mAP50-95**: mAP para IoUs de 0.5 a 0.95
- **Precision**: Proporção de detecções corretas
- **Recall**: Proporção de objetos detectados

### Resultados de Detecção

```
runs/detect/test_result/
├── teste1.webp         # Imagem com detecções desenhadas
└── labels/
    └── teste1.txt      # Coordenadas das detecções em formato YOLO
```

## 🔧 Solução de Problemas

### Problemas Comuns

#### 1. Erro de Memória GPU
```
RuntimeError: CUDA out of memory
```
**Solução**: Reduza o `batch_size` para 4 ou 2.

#### 2. CUDA não encontrado
```
CUDA not available
```
**Solução**: 
- Instale CUDA 12.1
- Ou continue com CPU (mais lento)

#### 3. Dataset não encontrado
```
FileNotFoundError: data.yaml not found
```
**Solução**: Verifique se o arquivo `archive/data.yaml` existe e está no formato correto.

#### 4. Modelo não converge
**Sintomas**: Loss não diminui após várias épocas
**Soluções**:
- Aumente o número de épocas
- Reduza a learning rate
- Verifique a qualidade das anotações

### Dicas de Performance

1. **Para treinamento mais rápido**:
   - Use GPU
   - Ative `cache=True`
   - Use `amp=True` (mixed precision)

2. **Para melhor precisão**:
   - Aumente `epochs`
   - Use `imgsz=832`
   - Ajuste data augmentation

3. **Para datasets pequenos**:
   - Use `pretrained=True`
   - Reduza `epochs`
   - Aumente `patience`

## 📞 Suporte

Se encontrar problemas:

1. Verifique se todas as dependências estão instaladas
2. Confirme que o dataset está no formato correto
3. Teste com um batch size menor
4. Consulte a [documentação oficial do YOLOv8](https://docs.ultralytics.com/)

## 📄 Licença

Este projeto utiliza o YOLOv8 da Ultralytics, que está sob licença GPL-3.0.

---

**Desenvolvido para detecção de objetos usando YOLOv8** 🤖
