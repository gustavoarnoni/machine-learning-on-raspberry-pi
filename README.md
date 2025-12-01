# TCC: Machine Learning em Dispositivos Embarcados

Projeto de Trabalho de Conclusão de Curso (TCC) que avalia o desempenho de 7 modelos de Machine Learning em dispositivos embarcados Raspberry Pi 5 e Raspberry Pi Zero 2W.

## 📋 Sobre o Projeto

Este projeto realiza uma análise comparativa do desempenho de diferentes algoritmos de Machine Learning em dispositivos embarcados de baixo custo, focando em métricas de:
- **Tempo de treinamento**
- **Tempo de inferência**
- **Uso de recursos** (RAM, CPU, Temperatura)
- **Acurácia/Performance dos modelos**

## 🎯 Modelos Testados

O projeto testa **7 modelos de Machine Learning** diferentes:

### 1. Linear Regression
- **Dataset**: California Housing
- **Tarefa**: Regressão (previsão de preços de casas)
- **Framework**: scikit-learn
- **Arquivo**: `models/sklearn_models/linear_regression_housing.py`

### 2. Random Forest
- **Dataset**: Wine Quality
- **Tarefa**: Classificação (3 tipos de vinho)
- **Framework**: scikit-learn
- **Arquivo**: `models/sklearn_models/random_forest_wine.py`

### 3. SVM (Support Vector Machine)
- **Dataset**: Iris
- **Tarefa**: Classificação (3 espécies de flores)
- **Framework**: scikit-learn
- **Arquivo**: `models/sklearn_models/svm_iris.py`

### 4. KNN (K-Nearest Neighbors)
- **Dataset**: Iris
- **Tarefa**: Classificação (3 espécies de flores)
- **Framework**: scikit-learn
- **Arquivo**: `models/sklearn_models/knn_iris.py`

### 5. MLP (Multi-Layer Perceptron)
- **Dataset**: Wine Quality
- **Tarefa**: Classificação (3 tipos de vinho)
- **Framework**: TensorFlow/Keras
- **Arquivo**: `models/tensorflow/mlp/mlp_wine.py`
- **TensorFlow Lite**: `models/tensorflow/mlp/mlp_wine_tflite.py`

### 6. CNN (Convolutional Neural Network)
- **Dataset**: MNIST
- **Tarefa**: Classificação de dígitos (0-9)
- **Framework**: TensorFlow/Keras
- **Arquivo**: `models/tensorflow/cnn/cnn_mnist.py`
- **TensorFlow Lite**: `models/tensorflow/cnn/cnn_mnist_tflite.py`
- **TensorFlow Lite Otimizado**: `models/tensorflow/cnn/cnn_mnist_tflite_optimized.py`

### 7. LSTM (Long Short-Term Memory)
- **Dataset**: Air Passengers
- **Tarefa**: Previsão de Séries Temporais
- **Framework**: TensorFlow/Keras
- **Arquivo**: `models/tensorflow/lstm/lstm_airline.py`

## 🖥️ Hardware Testado

- **Raspberry Pi 5**: Modelo mais potente, com melhor desempenho
- **Raspberry Pi Zero 2W**: Modelo mais limitado, testando limites de dispositivos embarcados

## 📁 Estrutura do Projeto

```
tcc_ml_embedded/
├── models/
│   ├── sklearn_models/          # Modelos scikit-learn
│   │   ├── linear_regression_housing.py
│   │   ├── linear_regression_iris.py
│   │   ├── random_forest_wine.py
│   │   ├── svm_iris.py
│   │   └── knn_iris.py
│   └── tensorflow/              # Modelos TensorFlow
│       ├── cnn/
│       │   ├── cnn_mnist.py
│       │   ├── cnn_mnist_convert.py
│       │   ├── cnn_mnist_tflite.py
│       │   ├── cnn_mnist_tflite_optimized.py
│       │   └── models/saved_models/
│       ├── mlp/
│       │   ├── mlp_wine.py
│       │   ├── mlp_wine_convert.py
│       │   ├── mlp_wine_tflite.py
│       │   └── saved_models/
│       └── lstm/
│           ├── lstm_airline.py
│           ├── lstm_airline_convert.py
│           └── datasets/
├── results/                     # Resultados dos testes
│   ├── linear_regression/
│   ├── random_forest/
│   ├── svm/
│   ├── knn/
│   ├── mlp/
│   ├── mlp_tflite/
│   ├── cnn/
│   └── lstm/
```

## 🚀 Como Usar

### Pré-requisitos

- Raspberry Pi 5 ou Raspberry Pi Zero 2W
- Python 3.11+
- Ambiente virtual Python (recomendado)

### Instalação

1. Clone o repositório:
```bash
git clone <url-do-repositorio>
cd tcc_ml_embedded
```

2. Crie e ative um ambiente virtual:
```bash
python3 -m venv venv
source venv/bin/activate
```

3. Instale as dependências:
```bash
pip install -r requirements.txt
```

### Executando os Modelos

#### Modelos scikit-learn

```bash
# Linear Regression
cd models/sklearn_models
python3 linear_regression_housing.py

# Random Forest
python3 random_forest_wine.py

# SVM
python3 svm_iris.py

# KNN
python3 knn_iris.py
```

#### Modelos TensorFlow

```bash
# MLP
cd models/tensorflow/mlp
python3 mlp_wine.py

# CNN
cd ../cnn
python3 cnn_mnist.py

# LSTM
cd ../lstm
python3 lstm_airline.py
```

#### Conversão para TensorFlow Lite

Para modelos TensorFlow, você pode converter para TensorFlow Lite (formato otimizado para dispositivos embarcados):

```bash
# Converter MLP
cd models/tensorflow/mlp
python3 mlp_wine_convert.py

# Converter CNN
cd ../cnn
python3 cnn_mnist_convert.py

# Executar inferência com TensorFlow Lite
python3 cnn_mnist_tflite.py
# ou versão otimizada (recomendado para Pi Zero 2W)
python3 cnn_mnist_tflite_optimized.py
```

## 📊 Resultados

Os resultados de cada execução são salvos automaticamente em arquivos JSON na pasta `results/`, contendo:

- Métricas de performance (acurácia, RMSE, MAE, etc.)
- Tempos de treinamento e inferência
- Uso de recursos (RAM, CPU, Temperatura)
- Métricas detalhadas por classe
- Matriz de confusão
- Informações sobre o hardware utilizado

### Exemplo de Estrutura de Resultado

```json
{
  "modelo": "CNN",
  "hardware": "Raspberry Pi 5",
  "dataset": "MNIST",
  "tarefa": "Classificação",
  "metrica_principal": "Acurácia",
  "valor_metrica": 0.973,
  "tempo_treino_s": 120.5,
  "tempo_inferencia_ms": 1.7,
  "ram_mb": 1742.16,
  "cpu_percent": 5.0,
  "temp_depois_c": 54.0,
  ...
}
```

## 🔧 Monitoramento de Recursos

Todos os scripts incluem monitoramento automático de:
- **RAM**: Uso de memória antes e depois do treinamento
- **CPU**: Percentual de uso do processador
- **Temperatura**: Temperatura da CPU (específico para Raspberry Pi)

⚠️ **Atenção**: Modelos mais complexos (CNN, LSTM) podem elevar significativamente a temperatura. Monitore durante os testes!

## 📝 Notas Importantes

1. **Tempo de Execução**: 
   - Modelos simples (scikit-learn): segundos
   - Modelos TensorFlow: minutos (especialmente no Pi Zero 2W)
   - CNN no Pi Zero 2W pode levar 30-60 minutos

2. **Memória**:
   - Pi Zero 2W tem apenas 512MB de RAM
   - Use a versão otimizada do TensorFlow Lite quando disponível
   - Monitore o uso de memória durante execuções longas

3. **Temperatura**:
   - Modelos complexos podem elevar a temperatura acima de 70°C
   - Considere usar cooling ativo ou pausas entre testes

4. **TensorFlow Lite**:
   - Versão otimizada para dispositivos embarcados
   - Reduz tamanho do modelo e uso de memória
   - Pode ter pequena perda de precisão

## 🎓 Objetivos do TCC

- Comparar desempenho de diferentes algoritmos de ML em hardware limitado
- Avaliar trade-offs entre precisão e eficiência computacional
- Analisar viabilidade de ML em dispositivos embarcados de baixo custo
- Documentar otimizações necessárias para cada tipo de modelo

## 📄 Licença

Este projeto é parte de um Trabalho de Conclusão de Curso (TCC).

## 👤 Autor

Desenvolvido por Gustavo dos Santos Arnoni como parte do Trabalho de Conclusão de Curso na graduação de Engenharia de Software na Unicesumar.

---

**Última atualização**: 01 de Dezembro de 2025

