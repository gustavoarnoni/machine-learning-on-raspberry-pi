#!/usr/bin/env python3
"""
TCC: Machine Learning em Dispositivos Embarcados
Modelo 7: LSTM (Long Short-Term Memory) com Air Passengers Dataset
Dataset: Passageiros de companhias aéreas ao longo do tempo
Tarefa: Previsão de Séries Temporais (regressão)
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
    
    Isso permite que o modelo aprenda padrões temporais!
    """
    X, y = [], []
    for i in range(len(data) - seq_length):
        X.append(data[i:i+seq_length])
        y.append(data[i+seq_length])
    return np.array(X), np.array(y)

def main():
    print("="*80)
    print("MODELO 7: LSTM (Long Short-Term Memory) - Air Passengers Dataset")
    print("="*80)
    
    # Detectar hardware
    hardware = get_hardware_name()
    print(f"\n🖥️  Hardware: {hardware}")
    print(f"🧠 TensorFlow: {tf.__version__}")
    
    # Carregar dataset
    print("\n✈️  1. CARREGANDO DATASET")
    print("-" * 80)
    print("Dataset: Air Passengers")
    print("Descrição: Número de passageiros por mês (1949-1960)")
    print("Tipo: Série temporal univariada")
    print("Objetivo: Prever número de passageiros no próximo mês")
    
    # Carregar CSV
    df = pd.read_csv('../../datasets/AirPassengers.csv')
    print(f"\n✓ Dataset carregado:")
    print(f"   Total de registros: {len(df):,}")
    print(f"   Período: {df['Month'].iloc[0]} até {df['Month'].iloc[-1]}")
    print(f"   Passageiros: min={df['#Passengers'].min()}, max={df['#Passengers'].max()}")
    
    # Extrair valores
    data = df['#Passengers'].values.astype(float)
    
    print(f"\n✓ Primeiros 10 valores:")
    for i in range(10):
        print(f"   {df['Month'].iloc[i]}: {data[i]:.0f} passageiros")
    
    # Preparar dados
    print("\n📊 2. PREPARANDO DADOS")
    print("-" * 80)
    
    # Normalizar (importante para LSTM!)
    print("✓ Aplicando normalização (MinMaxScaler)")
    print("  Por quê? LSTM funciona melhor com valores entre 0-1")
    
    scaler = MinMaxScaler(feature_range=(0, 1))
    data_normalized = scaler.fit_transform(data.reshape(-1, 1))
    
    print(f"  Range original: [{data.min():.0f}, {data.max():.0f}]")
    print(f"  Range normalizado: [{data_normalized.min():.3f}, {data_normalized.max():.3f}]")
    
    # Criar sequências
    seq_length = 12  # Usar 12 meses para prever o próximo
    print(f"\n✓ Criando sequências temporais (lookback={seq_length} meses)")
    print(f"  Exemplo: usar Jan-Dez para prever Janeiro do ano seguinte")
    
    X, y = create_sequences(data_normalized, seq_length)
    
    print(f"  Total de sequências criadas: {len(X):,}")
    print(f"  Shape de X: {X.shape} (amostras, timesteps, features)")
    print(f"  Shape de y: {y.shape} (amostras, 1)")
    
    # Split treino/teste (80/20)
    split_idx = int(0.8 * len(X))
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]
    
    print(f"\n✓ Split treino/teste (80/20):")
    print(f"   Treino: {len(X_train):,} sequências")
    print(f"   Teste: {len(X_test):,} sequências")
    
    # Métricas antes do treinamento
    print("\n🔧 3. RECURSOS - ANTES DO TREINAMENTO")
    print("-" * 80)
    resources_before = monitor_resources()
    temp_before = get_cpu_temp()
    
    print(f"RAM: {resources_before['memory_mb']:.1f} MB ({resources_before['memory_percent']:.1f}%)")
    print(f"CPU: {resources_before['cpu_percent']:.1f}%")
    if temp_before:
        print(f"Temperatura: {temp_before:.1f}°C")
    
    # Criar modelo LSTM
    print("\n🚀 4. CRIANDO ARQUITETURA LSTM")
    print("-" * 80)
    print("Arquitetura:")
    print("  Input: (12, 1) - Sequência de 12 meses")
    print("  LSTM: 32 unidades (com memória de longo prazo)")
    print("  Dense: 16 neurônios (ReLU)")
    print("  Output: 1 neurônio (valor contínuo)")
    print()
    print("💡 O que é LSTM?")
    print("  - Long Short-Term Memory (Memória de Curto-Longo Prazo)")
    print("  - Tipo especial de RNN que LEMBRA padrões no tempo")
    print("  - Perfeito para séries temporais!")
    
    model = keras.Sequential([
        layers.LSTM(32, input_shape=(seq_length, 1), name='lstm'),
        layers.Dense(16, activation='relu', name='dense'),
        layers.Dense(1, name='output')
    ])
    
    # Compilar modelo
    print("\n✓ Compilando modelo:")
    print("  Optimizer: Adam")
    print("  Loss: MSE (Mean Squared Error) - para regressão")
    print("  Metrics: MAE (Mean Absolute Error)")
    
    model.compile(
        optimizer='adam',
        loss='mse',
        metrics=['mae']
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
    print("  - batch_size: 8")
    print("  - validation_split: 0.2")
    print()
    print("⏰ ATENÇÃO: Vai demorar ~2-5 minutos!")
    print()
    
    start_time = time.time()
    
    history = model.fit(
        X_train, y_train,
        epochs=50,
        batch_size=8,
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
    y_pred = model.predict(X_test, verbose=0)
    inference_time = time.time() - start_time
    
    print(f"✓ Tempo de inferência total: {inference_time:.4f}s")
    print(f"✓ Tempo por amostra: {(inference_time/len(X_test))*1000:.4f}ms")
    print(f"✓ Throughput: {len(X_test)/inference_time:.0f} previsões/s")
    
    # Desnormalizar previsões para valores reais
    y_test_real = scaler.inverse_transform(y_test.reshape(-1, 1)).flatten()
    y_pred_real = scaler.inverse_transform(y_pred).flatten()
    
    # Métricas de performance do modelo
    print("\n📈 7. MÉTRICAS DO MODELO")
    print("-" * 80)
    
    # MSE, MAE, RMSE, R²
    mse = mean_squared_error(y_test_real, y_pred_real)
    mae = mean_absolute_error(y_test_real, y_pred_real)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test_real, y_pred_real)
    
    print(f"✓ MSE (Mean Squared Error): {mse:.2f}")
    print(f"✓ MAE (Mean Absolute Error): {mae:.2f} passageiros")
    print(f"✓ RMSE (Root MSE): {rmse:.2f} passageiros")
    print(f"✓ R² Score: {r2:.4f} ({r2*100:.2f}%)")
    print()
    print("💡 Interpretação:")
    print(f"  - Em média, o modelo erra por {mae:.0f} passageiros")
    print(f"  - R²={r2:.2f} significa que o modelo explica {r2*100:.0f}% da variação")
    
    # Loss final
    final_loss = history.history['loss'][-1]
    final_val_loss = history.history['val_loss'][-1]
    print(f"\n✓ Loss (treino): {final_loss:.6f}")
    print(f"✓ Loss (validação): {final_val_loss:.6f}")
    
    # MAE de treino
    final_train_mae = history.history['mae'][-1]
    final_val_mae = history.history['val_mae'][-1]
    print(f"✓ MAE treino: {final_train_mae:.6f}")
    print(f"✓ MAE validação: {final_val_mae:.6f}")
    
    # Análise de overfitting
    print(f"\n✓ Análise de Overfitting:")
    diff_loss = abs(final_loss - final_val_loss)
    diff_mae = abs(final_train_mae - final_val_mae)
    print(f"   Diferença Loss (treino-val): {diff_loss:.6f}")
    print(f"   Diferença MAE (treino-val): {diff_mae:.6f}")
    
    if diff_loss < 0.01:
        print("   → Sem overfitting significativo ✓")
    elif diff_loss < 0.05:
        print("   → Leve overfitting")
    else:
        print("   → Overfitting detectado ⚠")
    
    # Exemplos de previsões
    print(f"\n✓ Exemplos de Previsões (valores reais):")
    print(f"   {'Mês':<15} {'Real':>10} {'Previsto':>10} {'Erro':>10}")
    print(f"   {'-'*15} {'-'*10} {'-'*10} {'-'*10}")
    
    # Pegar últimos meses do dataset original para mostrar os meses
    start_idx = len(df) - seq_length - len(X_test)
    
    for i in range(min(10, len(X_test))):
        month_idx = start_idx + seq_length + i
        if month_idx < len(df):
            month = df['Month'].iloc[month_idx]
        else:
            month = f"Futuro +{month_idx - len(df) + 1}"
        
        real = y_test_real[i]
        pred = y_pred_real[i]
        erro = abs(real - pred)
        print(f"   {month:<15} {real:>10.0f} {pred:>10.0f} {erro:>10.0f}")
    
    # Calcular erro percentual médio
    mape = np.mean(np.abs((y_test_real - y_pred_real) / y_test_real)) * 100
    print(f"\n✓ MAPE (Mean Absolute Percentage Error): {mape:.2f}%")
    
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
    
    print(f"LSTM | {hardware} | AirPassengers | Previsão | MAE | "
          f"{mae:.2f} | {training_time:.4f} | {inference_time*1000:.4f} | "
          f"{resources_after['memory_mb']:.1f} | {resources_after['cpu_percent']:.1f} | "
          f"{temp_after if temp_after else 0:.1f} | {hoje}")
    
    print("\n" + "="*80)
    print("✅ TESTE CONCLUÍDO!")
    print("="*80)
    
    # Interpretação dos resultados
    print("\n💡 INTERPRETAÇÃO:")
    if mape < 5:
        print("✓ Erro muito baixo! LSTM está prevendo com excelente precisão.")
    elif mape < 10:
        print("✓ Erro bom. LSTM aprendeu os padrões temporais.")
    elif mape < 15:
        print("✓ Erro razoável. LSTM capturou tendências gerais.")
    else:
        print("⚠ Erro alto. Considere mais épocas ou mais dados.")
    
    print(f"\n💡 POR QUE LSTM?")
    print(f"✓ LSTM tem 'memória': lembra padrões antigos")
    print(f"✓ Perfeito para séries temporais (vendas, temperatura, etc)")
    print(f"✓ Captura sazonalidade e tendências")
    
    if temp_after and temp_after > 70:
        print("\n⚠ ATENÇÃO: Temperatura alta! Aguarde esfriar antes do próximo teste.")
    elif temp_after and temp_after < 65:
        print("\n✓ Temperatura boa para modelo recorrente!")
    
    # Salvar resultados em JSON
    results = {
        'modelo': 'LSTM',
        'hardware': hardware,
        'dataset': 'AirPassengers',
        'tarefa': 'Previsão de Séries Temporais',
        'metrica_principal': 'MAE',
        'valor_metrica': float(mae),
        'mse': float(mse),
        'rmse': float(rmse),
        'r2_score': float(r2),
        'mape_percent': float(mape),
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
        'total_registros': int(len(df)),
        'sequencias_treino': int(len(X_train)),
        'sequencias_teste': int(len(X_test)),
        'seq_length': int(seq_length),
        'arquitetura': {
            'lstm_units': 32,
            'dense_neurons': 16,
            'total_params': int(total_params)
        },
        'hiperparametros': {
            'epochs': 50,
            'batch_size': 8,
            'optimizer': 'adam',
            'loss': 'mse'
        },
        'metricas_treinamento': {
            'final_loss': float(final_loss),
            'final_val_loss': float(final_val_loss),
            'final_train_mae': float(final_train_mae),
            'final_val_mae': float(final_val_mae),
            'overfitting_diff_loss': float(diff_loss),
            'overfitting_diff_mae': float(diff_mae)
        },
        'data_teste': hoje
    }
    
    import json
    from pathlib import Path
    
    # Criar diretório se não existir
    results_dir = Path("../../results/lstm")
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