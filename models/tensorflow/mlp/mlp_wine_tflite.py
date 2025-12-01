#!/usr/bin/env python3
"""
TCC: Machine Learning em Dispositivos Embarcados
Script de Inferência: MLP com TensorFlow Lite

ESTE SCRIPT:
1. Carrega o modelo .tflite (já convertido)
2. Faz inferência usando TF Lite
3. Mede tempo, RAM, CPU, temperatura
4. Salva resultados em JSON

RODA: Nos 2 Raspberry Pi (Pi 5 e Pi Zero 2W)

IMPORTANTE: Execute primeiro o mlp_wine_convert.py no Pi 5!
"""

import time
import psutil
import platform
import numpy as np
import tensorflow as tf
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from pathlib import Path
import json
import pickle
from datetime import datetime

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
    print("⚡ INFERÊNCIA: MLP Wine com TensorFlow Lite")
    print("="*80)
    
    hardware = get_hardware_name()
    print(f"\n🖥️  Hardware: {hardware}")
    print(f"🧠 TensorFlow: {tf.__version__}")
    
    # ==========================================================================
    # PARTE 1: CARREGAR DATASET (IGUAL AO ORIGINAL)
    # ==========================================================================
    print("\n🍷 1. CARREGANDO DATASET")
    print("-" * 80)
    
    wine = load_wine()
    X, y = wine.data, wine.target
    target_names = wine.target_names
    
    print(f"✓ Dataset Wine carregado")
    print(f"✓ Amostras: {X.shape[0]}, Features: {X.shape[1]}, Classes: {len(np.unique(y))}")
    
    # Split treino/teste (mesmo split do treinamento)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    
    print(f"✓ Teste: {len(X_test)} amostras")
    
    # ==========================================================================
    # PARTE 2: CARREGAR SCALER E NORMALIZAR
    # ==========================================================================
    print("\n📊 2. NORMALIZANDO DADOS")
    print("-" * 80)
    
    models_dir = Path("saved_models")
    scaler_path = models_dir / "mlp_wine_scaler.pkl"
    
    if not scaler_path.exists():
        print(f"❌ ERRO: Scaler não encontrado em {scaler_path}")
        print("   Execute primeiro: mlp_wine_convert.py")
        return
    
    with open(scaler_path, 'rb') as f:
        scaler = pickle.load(f)
    
    X_test_scaled = scaler.transform(X_test)
    print(f"✓ Dados normalizados usando scaler salvo")
    
    # ==========================================================================
    # PARTE 3: CARREGAR MODELO TENSORFLOW LITE ⭐
    # ==========================================================================
    print("\n⚡ 3. CARREGANDO MODELO TF LITE")
    print("-" * 80)
    
    tflite_path = models_dir / "mlp_wine.tflite"
    
    if not tflite_path.exists():
        print(f"❌ ERRO: Modelo TF Lite não encontrado em {tflite_path}")
        print("   Execute primeiro: mlp_wine_convert.py")
        return
    
    # Carregar interpretador TF Lite
    interpreter = tf.lite.Interpreter(model_path=str(tflite_path))
    interpreter.allocate_tensors()
    
    # Obter detalhes de entrada/saída
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    
    tflite_size = tflite_path.stat().st_size / (1024 * 1024)  # MB
    
    print(f"✓ Modelo TF Lite carregado: {tflite_path.name}")
    print(f"✓ Tamanho do modelo: {tflite_size:.2f} MB")
    print(f"✓ Input shape: {input_details[0]['shape']}")
    print(f"✓ Output shape: {output_details[0]['shape']}")
    print(f"✓ Input dtype: {input_details[0]['dtype']}")
    
    # ==========================================================================
    # PARTE 4: MÉTRICAS ANTES DA INFERÊNCIA
    # ==========================================================================
    print("\n🔧 4. RECURSOS - ANTES DA INFERÊNCIA")
    print("-" * 80)
    resources_before = monitor_resources()
    temp_before = get_cpu_temp()
    
    print(f"RAM: {resources_before['memory_mb']:.1f} MB ({resources_before['memory_percent']:.1f}%)")
    print(f"CPU: {resources_before['cpu_percent']:.1f}%")
    if temp_before:
        print(f"Temperatura: {temp_before:.1f}°C")
    
    # ==========================================================================
    # PARTE 5: INFERÊNCIA COM TF LITE ⚡
    # ==========================================================================
    print("\n⚡ 5. EXECUTANDO INFERÊNCIA TF LITE")
    print("-" * 80)
    print("💡 Diferença vs TensorFlow completo:")
    print("   TF: model.predict(X_test)")
    print("   TF Lite: loop com interpreter.invoke() para cada amostra")
    print()
    
    # Medir tempo de inferência
    start_time = time.time()
    
    predictions = []
    for i in range(len(X_test_scaled)):
        # Preparar input (TF Lite precisa de float32)
        input_data = X_test_scaled[i:i+1].astype(np.float32)
        
        # Fazer predição
        interpreter.set_tensor(input_details[0]['index'], input_data)
        interpreter.invoke()
        output_data = interpreter.get_tensor(output_details[0]['index'])
        
        predictions.append(output_data[0])
    
    inference_time = time.time() - start_time
    
    predictions = np.array(predictions)
    y_pred = np.argmax(predictions, axis=1)
    
    print(f"✓ Inferência concluída!")
    print(f"✓ Tempo total: {inference_time:.4f}s")
    print(f"✓ Tempo por amostra: {(inference_time/len(X_test))*1000:.4f}ms")
    print(f"✓ Throughput: {len(X_test)/inference_time:.0f} amostras/s")
    
    # ==========================================================================
    # PARTE 6: MÉTRICAS DO MODELO
    # ==========================================================================
    print("\n📈 6. MÉTRICAS DO MODELO")
    print("-" * 80)
    
    # Acurácia
    accuracy = accuracy_score(y_test, y_pred)
    print(f"✓ Acurácia: {accuracy:.4f} ({accuracy*100:.2f}%)")
    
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
    
    # Exemplos de predições
    print(f"\n✓ Exemplos de Predições:")
    print(f"   {'Real':<15} {'Predito':<15} {'Confiança':<10} {'Status'}")
    print(f"   {'-'*15} {'-'*15} {'-'*10} {'-'*6}")
    for i in range(min(10, len(X_test))):
        real = target_names[y_test[i]]
        pred = target_names[y_pred[i]]
        conf = predictions[i][y_pred[i]]
        status = "✓" if y_test[i] == y_pred[i] else "✗"
        print(f"   {real:<15} {pred:<15} {conf:.2%}      {status}")
    
    # ==========================================================================
    # PARTE 7: MÉTRICAS APÓS INFERÊNCIA
    # ==========================================================================
    print("\n🔧 7. RECURSOS - APÓS INFERÊNCIA")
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
    
    # ==========================================================================
    # PARTE 8: RESUMO
    # ==========================================================================
    print("\n" + "="*80)
    print("📋 RESUMO - TensorFlow Lite")
    print("="*80)
    
    hoje = datetime.now().strftime('%Y-%m-%d')
    
    print(f"\nMLP_TFLite | {hardware} | Wine Quality | Classificação | Acurácia | "
          f"{accuracy:.4f} | N/A | {inference_time*1000:.4f} | "
          f"{resources_after['memory_mb']:.1f} | {resources_after['cpu_percent']:.1f} | "
          f"{temp_after if temp_after else 0:.1f} | {hoje}")
    
    print("\n" + "="*80)
    print("✅ INFERÊNCIA CONCLUÍDA!")
    print("="*80)
    
    # Interpretação
    print("\n💡 INTERPRETAÇÃO:")
    if accuracy >= 0.95:
        print("✓ Acurácia excelente! Modelo TF Lite mantém alta precisão.")
    elif accuracy >= 0.85:
        print("✓ Acurácia boa. TF Lite funcionando bem.")
    elif accuracy >= 0.75:
        print("✓ Acurácia razoável.")
    else:
        print("⚠ Acurácia baixa.")
    
    print(f"\n💡 VANTAGENS TF LITE:")
    print(f"✓ Modelo compacto ({tflite_size:.2f} MB)")
    print(f"✓ Inferência rápida ({(inference_time/len(X_test))*1000:.2f}ms por amostra)")
    print(f"✓ Baixo uso de RAM ({resources_after['memory_mb']:.0f} MB)")
    print(f"✓ Funciona em hardware limitado!")
    
    if hardware == 'Raspberry Pi Zero 2W':
        print(f"\n🎉 SUCESSO! TF Lite rodando no Pi Zero 2W!")
        print(f"   Este modelo seria muito pesado com TensorFlow completo.")
    
    if temp_after and temp_after > 70:
        print("\n⚠ ATENÇÃO: Temperatura alta!")
    elif temp_after and temp_after < 65:
        print("\n✓ Temperatura boa!")
    
    # ==========================================================================
    # PARTE 9: SALVAR RESULTADOS
    # ==========================================================================
    print("\n💾 8. SALVANDO RESULTADOS")
    print("-" * 80)
    
    results = {
        'modelo': 'MLP_TFLite',
        'hardware': hardware,
        'dataset': 'Wine Quality',
        'tarefa': 'Classificação',
        'tecnologia': 'TensorFlow Lite',
        'metrica_principal': 'Acurácia',
        'valor_metrica': float(accuracy),
        'tempo_inferencia_ms': float(inference_time * 1000),
        'tempo_por_amostra_ms': float((inference_time/len(X_test)) * 1000),
        'throughput_amostras_s': float(len(X_test)/inference_time),
        'ram_mb': float(resources_after['memory_mb']),
        'ram_percent': float(resources_after['memory_percent']),
        'cpu_percent': float(resources_after['cpu_percent']),
        'temp_antes_c': float(temp_before) if temp_before else None,
        'temp_depois_c': float(temp_after) if temp_after else None,
        'delta_temp_c': float(temp_after - temp_before) if (temp_after and temp_before) else None,
        'amostras_teste': int(len(X_test)),
        'tamanho_modelo_mb': float(tflite_size),
        'metricas_por_classe': {
            str(name): {
                'precision': float(report[name]['precision']),
                'recall': float(report[name]['recall']),
                'f1_score': float(report[name]['f1-score'])
            }
            for name in target_names
        },
        'data_teste': hoje,
        'timestamp': datetime.now().strftime('%Y%m%d_%H%M%S')
    }
    
    # Criar diretório se não existir
    results_dir = Path("../../../results/mlp_tflite")
    results_dir.mkdir(parents=True, exist_ok=True)
    
    # Nome do arquivo com timestamp
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    filename = results_dir / f"{hardware.replace(' ', '_')}_{timestamp}.json"
    
    with open(filename, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print(f"✓ Resultados salvos: {filename}")
    
    print("\n🚀 PRÓXIMOS PASSOS:")
    if hardware == 'Raspberry Pi 5':
        print("   1. Agora rode este mesmo script no Pi Zero 2W")
        print("   2. Compare os resultados entre os dois hardwares")
        print("   3. Depois converta CNN e LSTM")
    else:
        print("   1. Compare com os resultados do Pi 5")
        print("   2. Analise as diferenças de desempenho")
    
    print()

if __name__ == "__main__":
    main()