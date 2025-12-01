#!/usr/bin/env python3
"""
TCC: Machine Learning em Dispositivos Embarcados
Script de Conversão: LSTM para TensorFlow Lite

ESTE SCRIPT:
1. Treina o modelo LSTM com TensorFlow completo
2. Salva o modelo .h5 (formato original)
3. Converte para .tflite (formato otimizado)
4. Salva o scaler (necessário para normalização)
5. Testa que a conversão funcionou

⚠️ RODE APENAS NO RASPBERRY PI 5 (1 vez)
📁 Modelos salvos em: models/saved_models/
"""

import time
import psutil
import platform
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from datetime import datetime
from pathlib import Path
import json
import pickle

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

def create_sequences(data, seq_length=12):
    """
    Cria sequências de tempo para treinar o LSTM
    
    Exemplo: Se seq_length=12 e data=[1,2,3,...,144]
    X[0] = [1,2,3,...,12]  -> y[0] = 13
    X[1] = [2,3,4,...,13]  -> y[1] = 14
    """
    X, y = [], []
    for i in range(len(data) - seq_length):
        X.append(data[i:i+seq_length])
        y.append(data[i+seq_length])
    return np.array(X), np.array(y)

def main():
    print("="*80)
    print("CONVERSÃO: LSTM (Air Passengers) → TensorFlow Lite")
    print("="*80)
    
    # Detectar hardware
    hardware = get_hardware_name()
    print(f"\n🖥️  Hardware: {hardware}")
    print(f"🧠 TensorFlow: {tf.__version__}")
    
    # Criar diretórios
    models_dir = Path("models/saved_models")
    models_dir.mkdir(parents=True, exist_ok=True)
    results_dir = Path("results/lstm_conversion")
    results_dir.mkdir(parents=True, exist_ok=True)
    
    # ====================================================================
    # PASSO 1: CARREGAR E PREPARAR DADOS
    # ====================================================================
    print("\n✈️  1. CARREGANDO DATASET")
    print("-" * 80)
    
    # Carregar CSV
    csv_path = Path("./datasets/AirPassengers.csv")
    if not csv_path.exists():
        print(f"❌ ERRO: Dataset não encontrado em {csv_path}")
        print("   Certifique-se de ter o arquivo AirPassengers.csv")
        return
    
    df = pd.read_csv(csv_path)
    print(f"✓ Dataset carregado: {len(df)} registros")
    print(f"   Período: {df['Month'].iloc[0]} até {df['Month'].iloc[-1]}")
    print(f"   Passageiros: min={df['#Passengers'].min()}, max={df['#Passengers'].max()}")
    
    # Extrair valores
    data = df['#Passengers'].values.astype(float)
    
    # Normalizar (IMPORTANTE para LSTM!)
    print("\n✓ Aplicando normalização (MinMaxScaler)")
    print("  Por quê? LSTM funciona melhor com valores entre 0-1")
    
    scaler = MinMaxScaler(feature_range=(0, 1))
    data_normalized = scaler.fit_transform(data.reshape(-1, 1))
    
    print(f"  Range original: [{data.min():.0f}, {data.max():.0f}]")
    print(f"  Range normalizado: [{data_normalized.min():.3f}, {data_normalized.max():.3f}]")
    
    # Criar sequências
    seq_length = 12  # 12 meses para prever o próximo
    print(f"\n✓ Criando sequências temporais (lookback={seq_length} meses)")
    
    X, y = create_sequences(data_normalized, seq_length)
    
    print(f"  Total de sequências: {len(X)}")
    print(f"  Shape de X: {X.shape} (amostras, timesteps, features)")
    print(f"  Shape de y: {y.shape}")
    
    # Split treino/teste (80/20)
    split_idx = int(0.8 * len(X))
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]
    
    print(f"\n✓ Split treino/teste (80/20):")
    print(f"   Treino: {len(X_train)} sequências")
    print(f"   Teste: {len(X_test)} sequências")
    
    # ====================================================================
    # PASSO 2: CRIAR E TREINAR MODELO TENSORFLOW
    # ====================================================================
    print("\n🚀 2. CRIANDO E TREINANDO MODELO LSTM")
    print("-" * 80)
    
    print("Arquitetura:")
    print("  Input: (12, 1) - Sequência de 12 meses")
    print("  LSTM: 32 unidades")
    print("  Dense: 16 neurônios (ReLU)")
    print("  Output: 1 neurônio (valor contínuo)")
    
    model = keras.Sequential([
        layers.LSTM(32, input_shape=(seq_length, 1), name='lstm'),
        layers.Dense(16, activation='relu', name='dense'),
        layers.Dense(1, name='output')
    ])
    
    # Compilar
    model.compile(
        optimizer='adam',
        loss='mse',
        metrics=['mae']
    )
    
    total_params = model.count_params()
    print(f"\n✓ Total de parâmetros: {total_params:,}")
    
    # Treinar
    print("\n⏰ Treinando... (vai demorar ~2-5 minutos)")
    
    resources_before = monitor_resources()
    temp_before = get_cpu_temp()
    
    start_time = time.time()
    
    history = model.fit(
        X_train, y_train,
        epochs=50,
        batch_size=8,
        validation_split=0.2,
        verbose=1
    )
    
    training_time = time.time() - start_time
    
    print(f"\n✓ Treinamento concluído: {training_time:.2f}s ({training_time/60:.2f} min)")
    
    # Avaliar no conjunto de teste
    y_pred = model.predict(X_test, verbose=0)
    
    # Desnormalizar para métricas reais
    y_test_real = scaler.inverse_transform(y_test.reshape(-1, 1)).flatten()
    y_pred_real = scaler.inverse_transform(y_pred).flatten()
    
    # Métricas
    mae = mean_absolute_error(y_test_real, y_pred_real)
    mse = mean_squared_error(y_test_real, y_pred_real)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test_real, y_pred_real)
    mape = np.mean(np.abs((y_test_real - y_pred_real) / y_test_real)) * 100
    
    print(f"✓ MAE (Mean Absolute Error): {mae:.2f} passageiros")
    print(f"✓ RMSE (Root MSE): {rmse:.2f} passageiros")
    print(f"✓ R² Score: {r2:.4f} ({r2*100:.2f}%)")
    print(f"✓ MAPE: {mape:.2f}%")
    
    # ====================================================================
    # PASSO 3: SALVAR MODELO TENSORFLOW (.h5)
    # ====================================================================
    print("\n💾 3. SALVANDO MODELO TENSORFLOW")
    print("-" * 80)
    
    h5_path = models_dir / "lstm_airline_full.h5"
    model.save(h5_path)
    h5_size_mb = h5_path.stat().st_size / (1024**2)
    
    print(f"✓ Modelo .h5 salvo: {h5_path}")
    print(f"✓ Tamanho: {h5_size_mb:.2f} MB")
    
    # ====================================================================
    # PASSO 4: SALVAR SCALER (IMPORTANTE!)
    # ====================================================================
    print("\n💾 4. SALVANDO SCALER")
    print("-" * 80)
    print("Por quê salvar o scaler?")
    print("  - LSTM foi treinado com dados normalizados (0-1)")
    print("  - Para inferência, precisamos normalizar novos dados")
    print("  - E desnormalizar as predições para valores reais")
    
    scaler_path = models_dir / "lstm_airline_scaler.pkl"
    with open(scaler_path, 'wb') as f:
        pickle.dump(scaler, f)
    
    scaler_size_kb = scaler_path.stat().st_size / 1024
    
    print(f"✓ Scaler salvo: {scaler_path}")
    print(f"✓ Tamanho: {scaler_size_kb:.2f} KB")
    
    # ====================================================================
    # PASSO 5: CONVERTER PARA TENSORFLOW LITE
    # ====================================================================
    print("\n🔄 5. CONVERTENDO PARA TENSORFLOW LITE")
    print("-" * 80)
    
    # Converter
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    
    converter.target_spec.supported_ops = [
        tf.lite.OpsSet.TFLITE_BUILTINS,  # Operações padrão do TFLite
        tf.lite.OpsSet.SELECT_TF_OPS     # Permite usar ops do TensorFlow “puro”
    ]
    converter._experimental_lower_tensor_list_ops = False


    tflite_model = converter.convert()
    
    # Salvar
    tflite_path = models_dir / "lstm_airline.tflite"
    with open(tflite_path, 'wb') as f:
        f.write(tflite_model)
    
    tflite_size_mb = tflite_path.stat().st_size / (1024**2)
    size_reduction = ((h5_size_mb - tflite_size_mb) / h5_size_mb) * 100
    
    print(f"✓ Modelo .tflite salvo: {tflite_path}")
    print(f"✓ Tamanho: {tflite_size_mb:.2f} MB")
    print(f"✓ Redução: {size_reduction:.1f}%")
    
    # ====================================================================
    # PASSO 6: VALIDAR CONVERSÃO
    # ====================================================================
    print("\n✅ 6. VALIDANDO CONVERSÃO")
    print("-" * 80)
    
    # Carregar interpretador TF Lite
    interpreter = tf.lite.Interpreter(model_path=str(tflite_path))
    interpreter.allocate_tensors()
    
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    
    print(f"✓ Input shape: {input_details[0]['shape']}")
    print(f"✓ Output shape: {output_details[0]['shape']}")
    
    # Testar com algumas amostras
    y_pred_tflite = []
    
    for i in range(len(X_test)):
        input_data = np.array([X_test[i]], dtype=np.float32)
        interpreter.set_tensor(input_details[0]['index'], input_data)
        interpreter.invoke()
        output_data = interpreter.get_tensor(output_details[0]['index'])
        y_pred_tflite.append(output_data[0][0])
    
    y_pred_tflite = np.array(y_pred_tflite)
    
    # Desnormalizar
    y_pred_tflite_real = scaler.inverse_transform(y_pred_tflite.reshape(-1, 1)).flatten()
    
    # Calcular métricas do TF Lite
    mae_tflite = mean_absolute_error(y_test_real, y_pred_tflite_real)
    
    print(f"\n✓ MAE TF Lite: {mae_tflite:.2f} passageiros")
    print(f"✓ MAE Original: {mae:.2f} passageiros")
    print(f"✓ Diferença: {abs(mae - mae_tflite):.2f} passageiros")
    
    if abs(mae - mae_tflite) < 2:
        print("✓ Conversão PERFEITA! MAEs praticamente idênticos! ✨")
    elif abs(mae - mae_tflite) < 5:
        print("✓ Conversão BOA! Pequena diferença aceitável.")
    else:
        print("⚠️  ATENÇÃO: Diferença maior que esperada.")
    
    # ====================================================================
    # PASSO 7: RECURSOS
    # ====================================================================
    print("\n🔧 7. RECURSOS DO SISTEMA")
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
    # PASSO 8: SALVAR RELATÓRIO
    # ====================================================================
    print("\n📊 8. SALVANDO RELATÓRIO")
    print("-" * 80)
    
    hoje = datetime.now().strftime('%Y-%m-%d')
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    
    results = {
        'modelo': 'LSTM',
        'dataset': 'AirPassengers',
        'hardware': hardware,
        'data': hoje,
        'timestamp': timestamp,
        'tensorflow_version': tf.__version__,
        
        'treinamento': {
            'total_registros': int(len(df)),
            'sequencias_treino': int(len(X_train)),
            'sequencias_teste': int(len(X_test)),
            'seq_length': int(seq_length),
            'epochs': 50,
            'batch_size': 8,
            'tempo_s': float(training_time),
            'tempo_min': float(training_time / 60)
        },
        
        'arquitetura': {
            'lstm_units': 32,
            'dense_neurons': 16,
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
            },
            'scaler': {
                'path': str(scaler_path),
                'size_kb': float(scaler_size_kb)
            }
        },
        
        'metricas': {
            'original': {
                'mae': float(mae),
                'mse': float(mse),
                'rmse': float(rmse),
                'r2': float(r2),
                'mape_percent': float(mape)
            },
            'tflite': {
                'mae': float(mae_tflite),
                'diferenca_mae': float(abs(mae - mae_tflite))
            }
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
    print(f"   3. {scaler_path}")
    print(f"      → Scaler para normalização ({scaler_size_kb:.2f} KB)")
    print(f"   4. {json_path}")
    print(f"      → Relatório da conversão")
    
    print("\n🎯 PRÓXIMOS PASSOS:")
    print("   1. Copie os arquivos .tflite e .pkl para o Pi Zero 2W:")
    print(f"      scp {tflite_path} pi-zero:~/tcc/models/saved_models/")
    print(f"      scp {scaler_path} pi-zero:~/tcc/models/saved_models/")
    print()
    print("   2. No Pi 5, rode:")
    print("      python3 lstm_airline_tflite_optimized.py")
    print()
    print("   3. No Pi Zero 2W, rode:")
    print("      python3 lstm_airline_tflite_optimized.py")
    print()
    print("   4. Compare os resultados!")
    print()

if __name__ == "__main__":
    main()