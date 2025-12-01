#!/usr/bin/env python3
"""
TCC: Machine Learning em Dispositivos Embarcados
Script de Conversão: CNN para TensorFlow Lite

ESTE SCRIPT:
1. Treina o modelo CNN com TensorFlow completo
2. Salva o modelo .h5 (formato original)
3. Converte para .tflite (formato otimizado)
4. Testa que a conversão funcionou
5. Mostra diferença de tamanho dos arquivos

⚠️ RODE APENAS NO RASPBERRY PI 5 (1 vez)
📁 Modelos salvos em: models/saved_models/
"""

import time
import psutil
import platform
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.metrics import accuracy_score
from datetime import datetime
from pathlib import Path
import json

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
    print("CONVERSÃO: CNN (MNIST) → TensorFlow Lite")
    print("="*80)
    
    # Detectar hardware
    hardware = get_hardware_name()
    print(f"\n🖥️  Hardware: {hardware}")
    print(f"🧠 TensorFlow: {tf.__version__}")
    
    # Criar diretórios
    models_dir = Path("models/saved_models")
    models_dir.mkdir(parents=True, exist_ok=True)
    results_dir = Path("results/cnn_conversion")
    results_dir.mkdir(parents=True, exist_ok=True)
    
    # ====================================================================
    # PASSO 1: CARREGAR E PREPARAR DADOS
    # ====================================================================
    print("\n🖼️  1. CARREGANDO DATASET")
    print("-" * 80)
    
    # Carregar MNIST
    (X_train_full, y_train_full), (X_test_full, y_test_full) = keras.datasets.mnist.load_data()
    
    print(f"✓ Dataset MNIST carregado")
    print(f"   Treino: {X_train_full.shape[0]:,} imagens")
    print(f"   Teste: {X_test_full.shape[0]:,} imagens")
    
    # Usar subset (mais rápido para teste)
    subset_size_train = 6000
    subset_size_test = 1000
    
    np.random.seed(42)
    train_indices = np.random.choice(len(X_train_full), subset_size_train, replace=False)
    test_indices = np.random.choice(len(X_test_full), subset_size_test, replace=False)
    
    X_train = X_train_full[train_indices]
    y_train = y_train_full[train_indices]
    X_test = X_test_full[test_indices]
    y_test = y_test_full[test_indices]
    
    print(f"\n⚡ Usando SUBSET:")
    print(f"   Treino: {X_train.shape[0]:,} imagens")
    print(f"   Teste: {X_test.shape[0]:,} imagens")
    
    # Normalizar e preparar
    X_train = X_train.astype('float32') / 255.0
    X_test = X_test.astype('float32') / 255.0
    
    # Adicionar dimensão do canal (28, 28) → (28, 28, 1)
    X_train = np.expand_dims(X_train, -1)
    X_test = np.expand_dims(X_test, -1)
    
    print(f"\n✓ Dados preparados:")
    print(f"   Formato: {X_train.shape[1:]}")
    print(f"   Range: [{X_train.min():.1f}, {X_train.max():.1f}]")
    
    # ====================================================================
    # PASSO 2: CRIAR E TREINAR MODELO TENSORFLOW
    # ====================================================================
    print("\n🚀 2. CRIANDO E TREINANDO MODELO CNN")
    print("-" * 80)
    
    # Criar arquitetura CNN
    print("Arquitetura:")
    print("  Conv2D: 32 filtros 3x3 (ReLU)")
    print("  MaxPooling: 2x2")
    print("  Conv2D: 64 filtros 3x3 (ReLU)")
    print("  MaxPooling: 2x2")
    print("  Flatten + Dense 128 (ReLU)")
    print("  Dropout: 50%")
    print("  Output: 10 classes (Softmax)")
    
    model = keras.Sequential([
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1), name='conv1'),
        layers.MaxPooling2D((2, 2), name='pool1'),
        layers.Conv2D(64, (3, 3), activation='relu', name='conv2'),
        layers.MaxPooling2D((2, 2), name='pool2'),
        layers.Flatten(name='flatten'),
        layers.Dense(128, activation='relu', name='dense1'),
        layers.Dropout(0.5, name='dropout'),
        layers.Dense(10, activation='softmax', name='output')
    ])
    
    # Compilar
    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    total_params = model.count_params()
    print(f"\n✓ Total de parâmetros: {total_params:,}")
    
    # Treinar
    print("\n⏰ Treinando... (vai demorar ~5-10 minutos)")
    
    resources_before = monitor_resources()
    temp_before = get_cpu_temp()
    
    start_time = time.time()
    
    history = model.fit(
        X_train, y_train,
        epochs=10,
        batch_size=32,
        validation_split=0.2,
        verbose=1
    )
    
    training_time = time.time() - start_time
    
    print(f"\n✓ Treinamento concluído: {training_time:.2f}s ({training_time/60:.2f} min)")
    
    # Avaliar no conjunto de teste
    y_pred_probs = model.predict(X_test, verbose=0)
    y_pred = np.argmax(y_pred_probs, axis=1)
    accuracy_original = accuracy_score(y_test, y_pred)
    
    print(f"✓ Acurácia do modelo original: {accuracy_original:.4f} ({accuracy_original*100:.2f}%)")
    
    # ====================================================================
    # PASSO 3: SALVAR MODELO TENSORFLOW (.h5)
    # ====================================================================
    print("\n💾 3. SALVANDO MODELO TENSORFLOW")
    print("-" * 80)
    
    h5_path = models_dir / "cnn_mnist_full.h5"
    model.save(h5_path)
    h5_size_mb = h5_path.stat().st_size / (1024**2)
    
    print(f"✓ Modelo .h5 salvo: {h5_path}")
    print(f"✓ Tamanho: {h5_size_mb:.2f} MB")
    
    # ====================================================================
    # PASSO 4: CONVERTER PARA TENSORFLOW LITE
    # ====================================================================
    print("\n🔄 4. CONVERTENDO PARA TENSORFLOW LITE")
    print("-" * 80)
    print("O que é TensorFlow Lite?")
    print("  - Versão OTIMIZADA para dispositivos embarcados")
    print("  - Menor tamanho de arquivo")
    print("  - Inferência mais rápida")
    print("  - Menor uso de memória")
    print()
    
    # Converter
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    
    # Otimizações (opcional, mas recomendado)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    
    tflite_model = converter.convert()
    
    # Salvar
    tflite_path = models_dir / "cnn_mnist.tflite"
    with open(tflite_path, 'wb') as f:
        f.write(tflite_model)
    
    tflite_size_mb = tflite_path.stat().st_size / (1024**2)
    size_reduction = ((h5_size_mb - tflite_size_mb) / h5_size_mb) * 100
    
    print(f"✓ Modelo .tflite salvo: {tflite_path}")
    print(f"✓ Tamanho: {tflite_size_mb:.2f} MB")
    print(f"✓ Redução: {size_reduction:.1f}%")
    
    # ====================================================================
    # PASSO 5: VALIDAR CONVERSÃO
    # ====================================================================
    print("\n✅ 5. VALIDANDO CONVERSÃO")
    print("-" * 80)
    print("Testando se o modelo TF Lite funciona corretamente...")
    
    # Carregar interpretador TF Lite
    interpreter = tf.lite.Interpreter(model_path=str(tflite_path))
    interpreter.allocate_tensors()
    
    # Pegar detalhes de input/output
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    
    print(f"\n✓ Input shape: {input_details[0]['shape']}")
    print(f"✓ Output shape: {output_details[0]['shape']}")
    
    # Testar com algumas amostras
    n_samples_test = min(100, len(X_test))
    y_pred_tflite = []
    
    for i in range(n_samples_test):
        # Preparar input
        input_data = np.array([X_test[i]], dtype=np.float32)
        interpreter.set_tensor(input_details[0]['index'], input_data)
        
        # Executar inferência
        interpreter.invoke()
        
        # Pegar output
        output_data = interpreter.get_tensor(output_details[0]['index'])
        y_pred_tflite.append(np.argmax(output_data))
    
    # Calcular acurácia do modelo TF Lite
    accuracy_tflite = accuracy_score(y_test[:n_samples_test], y_pred_tflite)
    
    print(f"\n✓ Acurácia TF Lite: {accuracy_tflite:.4f} ({accuracy_tflite*100:.2f}%)")
    print(f"✓ Diferença vs Original: {abs(accuracy_original - accuracy_tflite):.4f}")
    
    if abs(accuracy_original - accuracy_tflite) < 0.01:
        print("✓ Conversão PERFEITA! Acurácias praticamente idênticas! ✨")
    elif abs(accuracy_original - accuracy_tflite) < 0.05:
        print("✓ Conversão BOA! Pequena diferença aceitável.")
    else:
        print("⚠️  ATENÇÃO: Diferença maior que esperada. Verifique!")
    
    # ====================================================================
    # PASSO 6: MÉTRICAS DE RECURSOS
    # ====================================================================
    print("\n🔧 6. RECURSOS DO SISTEMA")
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
    
    # ====================================================================
    # PASSO 7: SALVAR RELATÓRIO
    # ====================================================================
    print("\n📊 7. SALVANDO RELATÓRIO")
    print("-" * 80)
    
    hoje = datetime.now().strftime('%Y-%m-%d')
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    
    results = {
        'modelo': 'CNN',
        'dataset': 'MNIST',
        'hardware': hardware,
        'data': hoje,
        'timestamp': timestamp,
        'tensorflow_version': tf.__version__,
        
        'treinamento': {
            'amostras_treino': int(len(X_train)),
            'amostras_teste': int(len(X_test)),
            'epochs': 10,
            'batch_size': 32,
            'tempo_s': float(training_time),
            'tempo_min': float(training_time / 60)
        },
        
        'arquitetura': {
            'input_shape': list(X_train.shape[1:]),
            'conv1_filters': 32,
            'conv2_filters': 64,
            'dense_neurons': 128,
            'dropout_rate': 0.5,
            'total_params': int(total_params)
        },
        
        'arquivos': {
            'h5': {
                'path': str(h5_path),
                'size_mb': float(h5_size_mb)
            },
            'tflite': {
                'path': str(tflite_path),
                'size_mb': float(tflite_size_mb),
                'size_reduction_percent': float(size_reduction)
            }
        },
        
        'acuracia': {
            'original': float(accuracy_original),
            'tflite': float(accuracy_tflite),
            'diferenca': float(abs(accuracy_original - accuracy_tflite))
        },
        
        'recursos': {
            'ram_mb': float(resources_after['memory_mb']),
            'ram_percent': float(resources_after['memory_percent']),
            'cpu_percent': float(resources_after['cpu_percent']),
            'temp_antes_c': float(temp_before) if temp_before else None,
            'temp_depois_c': float(temp_after) if temp_after else None,
            'delta_temp_c': float(temp_after - temp_before) if (temp_after and temp_before) else None
        }
    }
    
    # Salvar JSON
    json_path = results_dir / f"conversion_report_{timestamp}.json"
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print(f"✓ Relatório salvo: {json_path}")
    
    # ====================================================================
    # RESUMO FINAL
    # ====================================================================
    print("\n" + "="*80)
    print("✅ CONVERSÃO CONCLUÍDA COM SUCESSO!")
    print("="*80)
    
    print("\n📁 ARQUIVOS GERADOS:")
    print(f"   1. {h5_path}")
    print(f"      → Modelo TensorFlow completo ({h5_size_mb:.2f} MB)")
    print(f"   2. {tflite_path}")
    print(f"      → Modelo TF Lite otimizado ({tflite_size_mb:.2f} MB)")
    print(f"   3. {json_path}")
    print(f"      → Relatório da conversão")
    
    print("\n🎯 PRÓXIMOS PASSOS:")
    print("   1. Copie o arquivo .tflite para o Raspberry Pi Zero 2W")
    print(f"      scp {tflite_path} pi@pi-zero:~/tcc/models/saved_models/")
    print()
    print("   2. No Pi 5, rode:")
    print("      python3 cnn_mnist_tflite.py")
    print()
    print("   3. No Pi Zero 2W, rode:")
    print("      python3 cnn_mnist_tflite.py")
    print()
    print("   4. Compare os resultados entre os dois hardwares!")
    print()
    
    if temp_after and temp_after > 70:
        print("⚠️  ATENÇÃO: Temperatura alta! Aguarde esfriar.")
    
    print()

if __name__ == "__main__":
    main()