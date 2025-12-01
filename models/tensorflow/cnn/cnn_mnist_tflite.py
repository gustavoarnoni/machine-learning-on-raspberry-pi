#!/usr/bin/env python3
"""
TCC: Machine Learning em Dispositivos Embarcados
Script de Inferência: CNN com TensorFlow Lite

ESTE SCRIPT:
1. Carrega o modelo CNN .tflite (já convertido)
2. Faz inferência usando TensorFlow Lite
3. Mede tempo, RAM, CPU, temperatura
4. Salva resultados detalhados

⚠️ RODE NOS 2 RASPBERRY PIs (Pi 5 e Pi Zero 2W)
📦 Requer: O arquivo cnn_mnist.tflite (gerado pelo script de conversão)
📁 Resultados salvos em: results/cnn_tflite/
"""

import time
import psutil
import platform
import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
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
    print("INFERÊNCIA: CNN (MNIST) com TensorFlow Lite")
    print("="*80)
    
    # Detectar hardware
    hardware = get_hardware_name()
    print(f"\n🖥️  Hardware: {hardware}")
    print(f"🧠 TensorFlow: {tf.__version__}")
    
    # Verificar se modelo existe
    model_path = Path("models/saved_models/cnn_mnist.tflite")
    
    if not model_path.exists():
        print(f"\n❌ ERRO: Modelo não encontrado!")
        print(f"   Procurado em: {model_path.absolute()}")
        print(f"\n💡 SOLUÇÃO:")
        print(f"   1. No Pi 5, rode primeiro: python3 cnn_mnist_convert.py")
        print(f"   2. Copie o arquivo .tflite para este Pi:")
        print(f"      scp pi5:~/tcc/models/saved_models/cnn_mnist.tflite {model_path}")
        return
    
    # Criar diretório de resultados
    results_dir = Path("results/cnn_tflite")
    results_dir.mkdir(parents=True, exist_ok=True)
    
    # ====================================================================
    # PASSO 1: CARREGAR DADOS
    # ====================================================================
    print("\n🖼️  1. CARREGANDO DATASET MNIST")
    print("-" * 80)
    
    from tensorflow import keras
    
    # Carregar dados de teste
    (_, _), (X_test_full, y_test_full) = keras.datasets.mnist.load_data()
    
    print(f"✓ Dataset carregado: {X_test_full.shape[0]:,} imagens de teste")
    
    # Usar subset
    subset_size = 1000
    np.random.seed(42)
    test_indices = np.random.choice(len(X_test_full), subset_size, replace=False)
    
    X_test = X_test_full[test_indices]
    y_test = y_test_full[test_indices]
    
    # Normalizar
    X_test = X_test.astype('float32') / 255.0
    X_test = np.expand_dims(X_test, -1)  # (28, 28) → (28, 28, 1)
    
    print(f"✓ Usando {len(X_test):,} imagens para teste")
    print(f"✓ Formato: {X_test.shape[1:]}")
    
    # ====================================================================
    # PASSO 2: CARREGAR MODELO TFLITE
    # ====================================================================
    print("\n📦 2. CARREGANDO MODELO TENSORFLOW LITE")
    print("-" * 80)
    
    model_size_mb = model_path.stat().st_size / (1024**2)
    print(f"✓ Modelo: {model_path}")
    print(f"✓ Tamanho: {model_size_mb:.2f} MB")
    
    # Carregar interpretador TF Lite
    interpreter = tf.lite.Interpreter(model_path=str(model_path))
    interpreter.allocate_tensors()
    
    # Pegar detalhes de input/output
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    
    print(f"\n✓ Input tensor:")
    print(f"   Shape: {input_details[0]['shape']}")
    print(f"   Type: {input_details[0]['dtype']}")
    
    print(f"\n✓ Output tensor:")
    print(f"   Shape: {output_details[0]['shape']}")
    print(f"   Type: {output_details[0]['dtype']}")
    
    # ====================================================================
    # PASSO 3: MÉTRICAS ANTES DA INFERÊNCIA
    # ====================================================================
    print("\n🔧 3. RECURSOS - ANTES DA INFERÊNCIA")
    print("-" * 80)
    
    resources_before = monitor_resources()
    temp_before = get_cpu_temp()
    
    print(f"RAM: {resources_before['memory_mb']:.1f} MB ({resources_before['memory_percent']:.1f}%)")
    print(f"CPU: {resources_before['cpu_percent']:.1f}%")
    if temp_before:
        print(f"Temperatura: {temp_before:.1f}°C")
    
    # ====================================================================
    # PASSO 4: EXECUTAR INFERÊNCIA
    # ====================================================================
    print("\n⚡ 4. EXECUTANDO INFERÊNCIA")
    print("-" * 80)
    print(f"Processando {len(X_test):,} imagens...")
    
    y_pred = []
    y_pred_probs = []
    inference_times = []
    
    # Inferência amostra por amostra (para medir tempo por imagem)
    for i, image in enumerate(X_test):
        # Preparar input
        input_data = np.array([image], dtype=np.float32)
        interpreter.set_tensor(input_details[0]['index'], input_data)
        
        # Medir tempo de inferência
        start = time.time()
        interpreter.invoke()
        inference_time = time.time() - start
        
        # Pegar output
        output_data = interpreter.get_tensor(output_details[0]['index'])
        
        y_pred.append(np.argmax(output_data))
        y_pred_probs.append(output_data[0])
        inference_times.append(inference_time)
        
        # Progresso a cada 100 imagens
        if (i + 1) % 100 == 0:
            print(f"   Processadas: {i+1}/{len(X_test)} imagens")
    
    # Converter para numpy arrays
    y_pred = np.array(y_pred)
    y_pred_probs = np.array(y_pred_probs)
    
    # Estatísticas de tempo
    total_inference_time = sum(inference_times)
    mean_time = np.mean(inference_times)
    std_time = np.std(inference_times)
    min_time = np.min(inference_times)
    max_time = np.max(inference_times)
    
    print(f"\n✓ Inferência concluída!")
    print(f"   Tempo total: {total_inference_time:.4f}s")
    print(f"   Tempo médio por imagem: {mean_time*1000:.4f}ms")
    print(f"   Desvio padrão: {std_time*1000:.4f}ms")
    print(f"   Tempo mínimo: {min_time*1000:.4f}ms")
    print(f"   Tempo máximo: {max_time*1000:.4f}ms")
    print(f"   Throughput: {len(X_test)/total_inference_time:.0f} imagens/s")
    
    # ====================================================================
    # PASSO 5: MÉTRICAS DO MODELO
    # ====================================================================
    print("\n📈 5. MÉTRICAS DO MODELO")
    print("-" * 80)
    
    # Acurácia
    accuracy = accuracy_score(y_test, y_pred)
    print(f"✓ Acurácia: {accuracy:.4f} ({accuracy*100:.2f}%)")
    
    # Report por classe
    report = classification_report(
        y_test, y_pred,
        target_names=[str(i) for i in range(10)],
        output_dict=True
    )
    
    print(f"\n✓ Métricas por Classe (Dígitos):")
    for digit in range(10):
        digit_str = str(digit)
        print(f"   Dígito {digit}:")
        print(f"      Precision: {report[digit_str]['precision']:.3f}")
        print(f"      Recall:    {report[digit_str]['recall']:.3f}")
        print(f"      F1-Score:  {report[digit_str]['f1-score']:.3f}")
    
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
    
    # Exemplos de predições
    print(f"\n✓ Exemplos de Predições:")
    for i in range(min(10, len(X_test))):
        real = y_test[i]
        pred = y_pred[i]
        conf = y_pred_probs[i][pred]
        status = "✓" if real == pred else "✗"
        print(f"   {status} Real: {real}, Predito: {pred} (confiança: {conf:.2%})")
    
    # ====================================================================
    # PASSO 6: RECURSOS DEPOIS DA INFERÊNCIA
    # ====================================================================
    print("\n🔧 6. RECURSOS - DEPOIS DA INFERÊNCIA")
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
    # PASSO 7: SALVAR RESULTADOS
    # ====================================================================
    print("\n💾 7. SALVANDO RESULTADOS")
    print("-" * 80)
    
    hoje = datetime.now().strftime('%Y-%m-%d')
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    
    results = {
        'modelo': 'CNN',
        'formato': 'TensorFlow Lite',
        'dataset': 'MNIST',
        'hardware': hardware,
        'data': hoje,
        'timestamp': timestamp,
        'tensorflow_version': tf.__version__,
        
        'arquivo_modelo': {
            'path': str(model_path),
            'size_mb': float(model_size_mb)
        },
        
        'dados': {
            'amostras_teste': int(len(X_test)),
            'input_shape': list(X_test.shape[1:]),
            'classes': 10
        },
        
        'inferencia': {
            'tempo_total_s': float(total_inference_time),
            'tempo_medio_ms': float(mean_time * 1000),
            'desvio_padrao_ms': float(std_time * 1000),
            'tempo_min_ms': float(min_time * 1000),
            'tempo_max_ms': float(max_time * 1000),
            'throughput_amostras_s': float(len(X_test) / total_inference_time)
        },
        
        'metricas': {
            'acuracia': float(accuracy),
            'por_classe': {
                str(i): {
                    'precision': float(report[str(i)]['precision']),
                    'recall': float(report[str(i)]['recall']),
                    'f1_score': float(report[str(i)]['f1-score']),
                    'support': int(report[str(i)]['support'])
                }
                for i in range(10)
            },
            'macro_avg': {
                'precision': float(report['macro avg']['precision']),
                'recall': float(report['macro avg']['recall']),
                'f1_score': float(report['macro avg']['f1-score'])
            },
            'weighted_avg': {
                'precision': float(report['weighted avg']['precision']),
                'recall': float(report['weighted avg']['recall']),
                'f1_score': float(report['weighted avg']['f1-score'])
            }
        },
        
        'matriz_confusao': cm.tolist(),
        
        'recursos': {
            'antes': {
                'ram_mb': float(resources_before['memory_mb']),
                'ram_percent': float(resources_before['memory_percent']),
                'cpu_percent': float(resources_before['cpu_percent']),
                'temperatura_c': float(temp_before) if temp_before else None
            },
            'depois': {
                'ram_mb': float(resources_after['memory_mb']),
                'ram_percent': float(resources_after['memory_percent']),
                'cpu_percent': float(resources_after['cpu_percent']),
                'temperatura_c': float(temp_after) if temp_after else None
            },
            'delta': {
                'ram_mb': float(resources_after['memory_mb'] - resources_before['memory_mb']),
                'temperatura_c': float(temp_after - temp_before) if (temp_after and temp_before) else None
            }
        }
    }
    
    # Salvar JSON
    json_filename = f"{hardware.replace(' ', '_')}_{timestamp}.json"
    json_path = results_dir / json_filename
    
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print(f"✓ Resultados salvos: {json_path}")
    
    # ====================================================================
    # RESUMO FINAL
    # ====================================================================
    print("\n" + "="*80)
    print("📋 RESUMO - COPIAR PARA PLANILHA")
    print("="*80)
    
    print(f"\nModelo: CNN (TF Lite)")
    print(f"Hardware: {hardware}")
    print(f"Dataset: MNIST ({len(X_test)} imagens)")
    print(f"Acurácia: {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"Tempo médio: {mean_time*1000:.4f}ms por imagem")
    print(f"Throughput: {len(X_test)/total_inference_time:.0f} imagens/s")
    print(f"RAM: {resources_after['memory_mb']:.1f} MB")
    print(f"CPU: {resources_after['cpu_percent']:.1f}%")
    if temp_after:
        print(f"Temperatura: {temp_after:.1f}°C")
    
    # Formato CSV para copiar
    print("\n" + "-"*80)
    print("Formato CSV:")
    print("Modelo,Hardware,Dataset,Formato,Acuracia,Tempo_ms,Throughput,RAM_MB,CPU_%,Temp_C,Data")
    print(f"CNN,{hardware},MNIST,TFLite,{accuracy:.4f},{mean_time*1000:.4f},"
          f"{len(X_test)/total_inference_time:.0f},{resources_after['memory_mb']:.1f},"
          f"{resources_after['cpu_percent']:.1f},{temp_after if temp_after else 0:.1f},{hoje}")
    
    print("\n" + "="*80)
    print("✅ INFERÊNCIA CONCLUÍDA!")
    print("="*80)
    
    print("\n💡 INTERPRETAÇÃO:")
    if accuracy >= 0.95:
        print("✓ Acurácia excelente! Modelo TF Lite manteve alta precisão.")
    elif accuracy >= 0.90:
        print("✓ Acurácia boa. Modelo funcionou bem.")
    else:
        print("⚠️  Acurácia mais baixa que esperado.")
    
    print(f"\n💡 CONTEXTO DO HARDWARE:")
    if 'Pi 5' in hardware:
        print("   Este é o Pi 5 - hardware mais potente")
        print("   Esperado: Inferência rápida, temperatura controlada")
    elif 'Pi Zero 2' in hardware:
        print("   Este é o Pi Zero 2W - hardware limitado")
        print("   Esperado: Inferência mais lenta, mas funcional")
        print("   ⚡ TF Lite permite rodar CNN mesmo em hardware fraco!")
    
    if temp_after and temp_after > 70:
        print("\n⚠️  ATENÇÃO: Temperatura alta! Aguarde esfriar.")
    elif temp_after and temp_after < 60:
        print("\n✓ Temperatura boa!")
    
    print("\n🎯 PRÓXIMOS PASSOS:")
    if 'Pi 5' in hardware:
        print("   1. Agora rode este mesmo script no Pi Zero 2W")
        print("   2. Compare os resultados entre os dois hardwares")
        print("   3. CNN vai ser mais desafiador que MLP no hardware limitado!")
    else:
        print("   1. Compare com os resultados do Pi 5")
        print("   2. Analise o impacto da complexidade do CNN")
        print("   3. Depois converta o LSTM!")
    
    print()

if __name__ == "__main__":
    main()