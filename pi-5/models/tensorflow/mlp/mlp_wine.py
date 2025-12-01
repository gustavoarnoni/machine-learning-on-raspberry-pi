"""
TCC: Machine Learning em Dispositivos Embarcados
Modelo 5: MLP (Multi-Layer Perceptron) com Wine Quality Dataset
Dataset: Características químicas de vinhos
Tarefa: Classificação (qualidade do vinho)
"""

import time
import psutil
import platform
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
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
    print("MODELO 5: MLP (Multi-Layer Perceptron) - Wine Quality Dataset")
    print("="*80)
    
    # Detectar hardware
    hardware = get_hardware_name()
    print(f"\n🖥️  Hardware: {hardware}")
    print(f"🧠 TensorFlow: {tf.__version__}")
    
    # Carregar dataset
    print("\n🍷 1. CARREGANDO DATASET")
    print("-" * 80)
    print("Dataset: Wine Quality")
    print("Descrição: Características químicas de vinhos")
    print("Features: 13 propriedades químicas")
    print("Classes: 3 tipos de vinho")
    
    wine = load_wine()
    X, y = wine.data, wine.target
    feature_names = wine.feature_names
    target_names = wine.target_names
    
    print(f"\n✓ Total de amostras: {X.shape[0]:,}")
    print(f"✓ Features: {X.shape[1]}")
    print(f"✓ Classes: {len(np.unique(y))}")
    print(f"\n✓ Distribuição das classes:")
    for i, name in enumerate(target_names):
        count = np.sum(y == i)
        print(f"   - {name}: {count} amostras ({count/len(y)*100:.1f}%)")
    
    # Split treino/teste
    print("\n📊 2. PREPARANDO DADOS")
    print("-" * 80)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    
    # Normalização (importante para redes neurais)
    print("✓ Aplicando normalização (StandardScaler)")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    print(f"✓ Amostras de treino: {X_train.shape[0]:,}")
    print(f"✓ Amostras de teste: {X_test.shape[0]:,}")
    
    # Métricas antes do treinamento
    print("\n🔧 3. RECURSOS - ANTES DO TREINAMENTO")
    print("-" * 80)
    resources_before = monitor_resources()
    temp_before = get_cpu_temp()
    
    print(f"RAM: {resources_before['memory_mb']:.1f} MB ({resources_before['memory_percent']:.1f}%)")
    print(f"CPU: {resources_before['cpu_percent']:.1f}%")
    if temp_before:
        print(f"Temperatura: {temp_before:.1f}°C")
    
    # Criar modelo
    print("\n🚀 4. CRIANDO ARQUITETURA DA REDE NEURAL")
    print("-" * 80)
    print("Arquitetura:")
    print("  Input Layer:  13 features")
    print("  Hidden Layer 1: 64 neurônios (ReLU)")
    print("  Dropout: 30%")
    print("  Hidden Layer 2: 32 neurônios (ReLU)")
    print("  Dropout: 30%")
    print("  Output Layer: 3 classes (Softmax)")
    
    model = keras.Sequential([
        layers.Dense(64, activation='relu', input_shape=(X_train_scaled.shape[1],), name='hidden1'),
        layers.Dropout(0.3, name='dropout1'),
        layers.Dense(32, activation='relu', name='hidden2'),
        layers.Dropout(0.3, name='dropout2'),
        layers.Dense(len(np.unique(y)), activation='softmax', name='output')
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
    print("  - epochs: 50")
    print("  - batch_size: 32")
    print("  - validation_split: 0.2")
    print()
    
    start_time = time.time()
    
    history = model.fit(
        X_train_scaled, y_train,
        epochs=50,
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
    y_pred_probs = model.predict(X_test_scaled, verbose=0)
    y_pred = np.argmax(y_pred_probs, axis=1)
    inference_time = time.time() - start_time
    
    print(f"✓ Tempo de inferência total: {inference_time:.4f}s")
    print(f"✓ Tempo por amostra: {(inference_time/len(X_test))*1000:.4f}ms")
    print(f"✓ Throughput: {len(X_test)/inference_time:.0f} amostras/s")
    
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
    for i, name in enumerate(target_names):
        print(f"   {name:12s}: {cm[i]}")
    
    # Report detalhado
    print(f"\n✓ Métricas por Classe:")
    report = classification_report(y_test, y_pred, target_names=target_names, output_dict=True)
    for name in target_names:
        print(f"   {name}:")
        print(f"      Precision: {report[name]['precision']:.3f}")
        print(f"      Recall:    {report[name]['recall']:.3f}")
        print(f"      F1-Score:  {report[name]['f1-score']:.3f}")
    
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
    
    print(f"MLP | {hardware} | Wine Quality | Classificação | Acurácia | "
          f"{accuracy:.4f} | {training_time:.4f} | {inference_time*1000:.4f} | "
          f"{resources_after['memory_mb']:.1f} | {resources_after['cpu_percent']:.1f} | "
          f"{temp_after if temp_after else 0:.1f} | {hoje}")
    
    print("\n" + "="*80)
    print("✅ TESTE CONCLUÍDO!")
    print("="*80)
    
    # Interpretação dos resultados
    print("\n💡 INTERPRETAÇÃO:")
    if accuracy >= 0.95:
        print("✓ Acurácia excelente! MLP aprendeu muito bem os padrões.")
    elif accuracy >= 0.85:
        print("✓ Acurácia boa. MLP teve bom desempenho.")
    elif accuracy >= 0.75:
        print("✓ Acurácia razoável. Pode precisar mais épocas ou ajustar arquitetura.")
    else:
        print("⚠ Acurácia baixa. Considere aumentar complexidade do modelo.")
    
    print(f"\n💡 COMPARAÇÃO COM RANDOM FOREST:")
    print(f"✓ Random Forest (mesmo dataset): 100% acurácia")
    print(f"✓ MLP: {accuracy*100:.1f}% acurácia")
    print(f"✓ Tempo treino RF: 0.13s vs MLP: {training_time:.1f}s")
    print(f"✓ Trade-off: RF mais simples, MLP mais flexível")
    
    if temp_after and temp_after > 70:
        print("\n⚠ ATENÇÃO: Temperatura alta! Considere pausas entre testes.")
    elif temp_after and temp_after < 60:
        print("\n✓ Temperatura boa! Cooling funcionando bem.")
    
    # Salvar resultados em JSON
    results = {
        'modelo': 'MLP',
        'hardware': hardware,
        'dataset': 'Wine Quality',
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
        'features': int(X.shape[1]),
        'classes': int(len(np.unique(y))),
        'arquitetura': {
            'input_layer': int(X.shape[1]),
            'hidden_layer_1': 64,
            'dropout_1': 0.3,
            'hidden_layer_2': 32,
            'dropout_2': 0.3,
            'output_layer': int(len(np.unique(y))),
            'total_params': int(total_params)
        },
        'hiperparametros': {
            'epochs': 50,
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
            str(name): {
                'precision': float(report[name]['precision']),
                'recall': float(report[name]['recall']),
                'f1_score': float(report[name]['f1-score'])
            }
            for name in target_names
        },
        'data_teste': hoje
    }
    
    import json
    from pathlib import Path
    
    # Criar diretório se não existir
    results_dir = Path("../../results/mlp")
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