#!/usr/bin/env python3
"""
TCC: Machine Learning em Dispositivos Embarcados
Modelo 6: CNN (Convolutional Neural Network) com MNIST Dataset
Dataset: Imagens de dígitos escritos à mão (28x28 pixels)
Tarefa: Classificação (reconhecer dígitos 0-9)
"""

import time
import psutil
import platform
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

def get_cpu_temp():
    """Lê temperatura da CPU (Raspberry Pi)"""
    try:
        with open('/sys/class/thermal/thermal_zone0/temp', 'r') as f:
            return float(f.read()) / 1000.0
    except:
        return None

def get_hardware_name():
    """Detecta qual Raspberry Pi está sendo usado"""
    try:
        with open('/proc/device-tree/model', 'r') as f:
            model = f.read().strip()
            if 'Raspberry Pi 5' in model:
                return 'Raspberry Pi 5'
            elif 'Raspberry Pi Zero 2' in model:
                return 'Raspberry Pi Zero 2W'
            else:
                return model
    except:
        return platform.machine()

def monitor_resources():
    """Coleta métricas de recursos do sistema"""
    return {
        'cpu_percent': psutil.cpu_percent(interval=0.1),
        'memory_mb': psutil.virtual_memory().used / (1024**2),
        'memory_percent': psutil.virtual_memory().percent
    }

def main():
    print("="*80)
    print("MODELO 6: CNN (Convolutional Neural Network) - MNIST Dataset")
    print("="*80)
    
    # Detectar hardware
    hardware = get_hardware_name()
    print(f"\n🖥️  Hardware: {hardware}")
    print(f"🧠 TensorFlow: {tf.__version__}")
    
    # Carregar dataset
    print("\n🖼️  1. CARREGANDO DATASET")
    print("-" * 80)
    print("Dataset: MNIST")
    print("Descrição: Dígitos escritos à mão (0-9)")
    print("Imagens: 28x28 pixels em escala de cinza")
    print("Classes: 10 dígitos (0, 1, 2, 3, 4, 5, 6, 7, 8, 9)")
    
    # Carregar MNIST
    (X_train_full, y_train_full), (X_test_full, y_test_full) = keras.datasets.mnist.load_data()
    
    print(f"\n✓ Dataset completo carregado:")
    print(f"   Treino: {X_train_full.shape[0]:,} imagens")
    print(f"   Teste: {X_test_full.shape[0]:,} imagens")
    
    # Usar subset para não demorar muito
    print(f"\n⚡ Usando SUBSET do dataset (para teste mais rápido):")
    subset_size_train = 6000
    subset_size_test = 1000
    
    # Selecionar subset aleatório
    np.random.seed(42)
    train_indices = np.random.choice(len(X_train_full), subset_size_train, replace=False)
    test_indices = np.random.choice(len(X_test_full), subset_size_test, replace=False)
    
    X_train = X_train_full[train_indices]
    y_train = y_train_full[train_indices]
    X_test = X_test_full[test_indices]
    y_test = y_test_full[test_indices]
    
    print(f"   Treino: {X_train.shape[0]:,} imagens")
    print(f"   Teste: {X_test.shape[0]:,} imagens")
    
    # Preparar dados
    print("\n📊 2. PREPARANDO DADOS")
    print("-" * 80)
    
    # Normalizar pixels (0-255 → 0-1)
    X_train = X_train.astype('float32') / 255.0
    X_test = X_test.astype('float32') / 255.0
    
    # Adicionar dimensão do canal (28, 28) → (28, 28, 1)
    X_train = np.expand_dims(X_train, -1)
    X_test = np.expand_dims(X_test, -1)
    
    print(f"✓ Formato das imagens: {X_train.shape[1:]}")
    print(f"✓ Range de pixels: [{X_train.min():.1f}, {X_train.max():.1f}]")
    print(f"✓ Distribuição das classes (treino):")
    unique, counts = np.unique(y_train, return_counts=True)
    for digit, count in zip(unique, counts):
        print(f"   Dígito {digit}: {count} imagens ({count/len(y_train)*100:.1f}%)")
    
    # Métricas antes do treinamento
    print("\n🔧 3. RECURSOS - ANTES DO TREINAMENTO")
    print("-" * 80)
    resources_before = monitor_resources()
    temp_before = get_cpu_temp()
    
    print(f"RAM: {resources_before['memory_mb']:.1f} MB ({resources_before['memory_percent']:.1f}%)")
    print(f"CPU: {resources_before['cpu_percent']:.1f}%")
    if temp_before:
        print(f"Temperatura: {temp_before:.1f}°C")
    
    # Criar modelo CNN
    print("\n🚀 4. CRIANDO ARQUITETURA CNN")
    print("-" * 80)
    print("Arquitetura:")
    print("  Input: (28, 28, 1) - Imagem grayscale")
    print("  Conv2D: 32 filtros 3x3 (ReLU)")
    print("  MaxPooling: 2x2")
    print("  Conv2D: 64 filtros 3x3 (ReLU)")
    print("  MaxPooling: 2x2")
    print("  Flatten")
    print("  Dense: 128 neurônios (ReLU)")
    print("  Dropout: 50%")
    print("  Output: 10 classes (Softmax)")
    
    model = keras.Sequential([
        # Primeira camada convolucional
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1), name='conv1'),
        layers.MaxPooling2D((2, 2), name='pool1'),
        
        # Segunda camada convolucional
        layers.Conv2D(64, (3, 3), activation='relu', name='conv2'),
        layers.MaxPooling2D((2, 2), name='pool2'),
        
        # Flatten e camadas densas
        layers.Flatten(name='flatten'),
        layers.Dense(128, activation='relu', name='dense1'),
        layers.Dropout(0.5, name='dropout'),
        layers.Dense(10, activation='softmax', name='output')
    ])
    
    # Compilar modelo
    print("\n✓ Compilando modelo:")
    print("  Optimizer: Adam")
    print("  Loss: Sparse Categorical Crossentropy")
    print("  Metrics: Accuracy")
    
    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    # Resumo do modelo
    print("\n✓ Resumo da Arquitetura:")
    model.summary()
    
    # Calcular parâmetros
    total_params = model.count_params()
    print(f"\n✓ Total de parâmetros treináveis: {total_params:,}")
    
    # Treinamento
    print("\n🚀 5. TREINANDO MODELO")
    print("-" * 80)
    print("Hiperparâmetros:")
    print("  - epochs: 10")
    print("  - batch_size: 32")
    print("  - validation_split: 0.2")
    print()
    print("⏰ ATENÇÃO: Vai demorar ~5-10 minutos!")
    print("🌡️  Monitore a temperatura em outro terminal!")
    print()
    
    start_time = time.time()
    
    history = model.fit(
        X_train, y_train,
        epochs=10,
        batch_size=32,
        validation_split=0.2,
        verbose=1
    )
    
    training_time = time.time() - start_time
    
    print(f"\n✓ Tempo de treinamento: {training_time:.4f}s ({training_time/60:.2f} min)")
    
    # Inferência
    print("\n⚡ 6. EXECUTANDO INFERÊNCIA")
    print("-" * 80)
    
    # Medir tempo de inferência
    start_time = time.time()
    y_pred_probs = model.predict(X_test, verbose=0)
    y_pred = np.argmax(y_pred_probs, axis=1)
    inference_time = time.time() - start_time
    
    print(f"✓ Tempo de inferência total: {inference_time:.4f}s")
    print(f"✓ Tempo por amostra: {(inference_time/len(X_test))*1000:.4f}ms")
    print(f"✓ Throughput: {len(X_test)/inference_time:.0f} imagens/s")
    
    # Métricas de performance do modelo
    print("\n📈 7. MÉTRICAS DO MODELO")
    print("-" * 80)
    
    # Acurácia
    accuracy = accuracy_score(y_test, y_pred)
    print(f"✓ Acurácia: {accuracy:.4f} ({accuracy*100:.2f}%)")
    
    # Loss final
    final_loss = history.history['loss'][-1]
    final_val_loss = history.history['val_loss'][-1]
    print(f"✓ Loss (treino): {final_loss:.4f}")
    print(f"✓ Loss (validação): {final_val_loss:.4f}")
    
    # Acurácia de treino
    final_train_acc = history.history['accuracy'][-1]
    final_val_acc = history.history['val_accuracy'][-1]
    print(f"✓ Acurácia treino: {final_train_acc:.4f}")
    print(f"✓ Acurácia validação: {final_val_acc:.4f}")
    
    # Matriz de confusão
    cm = confusion_matrix(y_test, y_pred)
    print(f"\n✓ Matriz de Confusão:")
    print(f"   Predito →")
    print(f"   Real ↓")
    print("   ", end="")
    for i in range(10):
        print(f"{i:>4}", end="")
    print()
    for i in range(10):
        print(f"   {i}: ", end="")
        for j in range(10):
            print(f"{cm[i][j]:>3}", end=" ")
        print()
    
    # Report por classe
    print(f"\n✓ Métricas por Classe (Dígitos):")
    report = classification_report(
        y_test, y_pred,
        target_names=[str(i) for i in range(10)],
        output_dict=True
    )
    
    for digit in range(10):
        digit_str = str(digit)
        print(f"   Dígito {digit}:")
        print(f"      Precision: {report[digit_str]['precision']:.3f}")
        print(f"      Recall:    {report[digit_str]['recall']:.3f}")
        print(f"      F1-Score:  {report[digit_str]['f1-score']:.3f}")
    
    # Análise de overfitting
    print(f"\n✓ Análise de Overfitting:")
    diff_acc = abs(final_train_acc - final_val_acc)
    diff_loss = abs(final_loss - final_val_loss)
    print(f"   Diferença Acurácia (treino-val): {diff_acc:.4f}")
    print(f"   Diferença Loss (treino-val): {diff_loss:.4f}")
    
    if diff_acc < 0.05:
        print("   → Sem overfitting significativo ✓")
    elif diff_acc < 0.10:
        print("   → Leve overfitting")
    else:
        print("   → Overfitting detectado ⚠")
    
    # Exemplos de predições
    print(f"\n✓ Exemplos de Predições:")
    for i in range(min(5, len(X_test))):
        real = y_test[i]
        pred = y_pred[i]
        conf = y_pred_probs[i][pred]
        status = "✓" if real == pred else "✗"
        print(f"   {status} Real: {real}, Predito: {pred} (confiança: {conf:.2%})")
    
    # Métricas de recursos após treinamento
    print("\n🔧 8. RECURSOS - APÓS TREINAMENTO")
    print("-" * 80)
    resources_after = monitor_resources()
    temp_after = get_cpu_temp()
    
    print(f"RAM: {resources_after['memory_mb']:.1f} MB ({resources_after['memory_percent']:.1f}%)")
    print(f"CPU: {resources_after['cpu_percent']:.1f}%")
    if temp_after:
        print(f"Temperatura: {temp_after:.1f}°C")
        if temp_before:
            delta_temp = temp_after - temp_before
            print(f"Δ Temperatura: {delta_temp:+.1f}°C")
    
    # Resumo para copiar para planilha
    print("\n" + "="*80)
    print("📋 RESUMO - COPIAR PARA PLANILHA")
    print("="*80)
    print("\nFormato: Modelo | Hardware | Dataset | Tarefa | Métrica | Valor | Tempo Treino | Tempo Inf. | RAM | CPU | Temp | Data")
    print("-" * 80)
    
    from datetime import datetime
    hoje = datetime.now().strftime('%Y-%m-%d')
    
    print(f"CNN | {hardware} | MNIST | Classificação | Acurácia | "
          f"{accuracy:.4f} | {training_time:.4f} | {inference_time*1000:.4f} | "
          f"{resources_after['memory_mb']:.1f} | {resources_after['cpu_percent']:.1f} | "
          f"{temp_after if temp_after else 0:.1f} | {hoje}")
    
    print("\n" + "="*80)
    print("✅ TESTE CONCLUÍDO!")
    print("="*80)
    
    # Interpretação dos resultados
    print("\n💡 INTERPRETAÇÃO:")
    if accuracy >= 0.95:
        print("✓ Acurácia excelente! CNN reconhece dígitos muito bem.")
    elif accuracy >= 0.90:
        print("✓ Acurácia boa. CNN teve bom desempenho.")
    elif accuracy >= 0.85:
        print("✓ Acurácia razoável. Pode precisar mais épocas.")
    else:
        print("⚠ Acurácia baixa. Considere aumentar épocas ou complexidade.")
    
    print(f"\n💡 COMPARAÇÃO COM MLP:")
    print(f"✓ MLP: Rede simples (3k parâmetros, dados tabulares)")
    print(f"✓ CNN: Rede convolucional ({total_params:,} parâmetros, imagens)")
    print(f"✓ CNN especializada em detectar padrões visuais!")
    
    if temp_after and temp_after > 70:
        print("\n⚠ ATENÇÃO: Temperatura alta! Aguarde esfriar antes do próximo teste.")
    elif temp_after and temp_after < 65:
        print("\n✓ Temperatura boa para modelo complexo!")
    
    # Salvar resultados em JSON
    results = {
        'modelo': 'CNN',
        'hardware': hardware,
        'dataset': 'MNIST',
        'tarefa': 'Classificação',
        'metrica_principal': 'Acurácia',
        'valor_metrica': float(accuracy),
        'tempo_treino_s': float(training_time),
        'tempo_inferencia_ms': float(inference_time * 1000),
        'tempo_por_amostra_ms': float((inference_time/len(X_test)) * 1000),
        'throughput_amostras_s': float(len(X_test)/inference_time),
        'ram_mb': float(resources_after['memory_mb']),
        'ram_percent': float(resources_after['memory_percent']),
        'cpu_percent': float(resources_after['cpu_percent']),
        'temp_antes_c': float(temp_before) if temp_before else None,
        'temp_depois_c': float(temp_after) if temp_after else None,
        'delta_temp_c': float(temp_after - temp_before) if (temp_after and temp_before) else None,
        'amostras_treino': int(len(X_train)),
        'amostras_teste': int(len(X_test)),
        'imagem_shape': list(X_train.shape[1:]),
        'classes': 10,
        'arquitetura': {
            'conv1_filters': 32,
            'conv2_filters': 64,
            'dense_neurons': 128,
            'dropout_rate': 0.5,
            'total_params': int(total_params)
        },
        'hiperparametros': {
            'epochs': 10,
            'batch_size': 32,
            'optimizer': 'adam',
            'loss': 'sparse_categorical_crossentropy'
        },
        'metricas_treinamento': {
            'final_loss': float(final_loss),
            'final_val_loss': float(final_val_loss),
            'final_train_accuracy': float(final_train_acc),
            'final_val_accuracy': float(final_val_acc),
            'overfitting_diff_acc': float(diff_acc),
            'overfitting_diff_loss': float(diff_loss)
        },
        'metricas_por_classe': {
            str(i): {
                'precision': float(report[str(i)]['precision']),
                'recall': float(report[str(i)]['recall']),
                'f1_score': float(report[str(i)]['f1-score'])
            }
            for i in range(10)
        },
        'data_teste': hoje
    }
    
    import json
    from pathlib import Path
    
    # Criar diretório se não existir
    results_dir = Path("../../results/cnn")
    results_dir.mkdir(parents=True, exist_ok=True)
    
    # Nome do arquivo com timestamp
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    filename = results_dir / f"{hardware.replace(' ', '_')}_{timestamp}.json"
    
    with open(filename, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print(f"\n💾 Resultados salvos em: {filename}")
    print()

if __name__ == "__main__":
    main()