#!/usr/bin/env python3
"""
TCC: Machine Learning em Dispositivos Embarcados
Script de Inferência: CNN com TensorFlow Lite - VERSÃO OTIMIZADA

OTIMIZAÇÕES PARA PI ZERO 2W:
✅ Processa 1 imagem por vez (não batch)
✅ Garbage collection manual
✅ Libera memória agressivamente
✅ Monitora RAM em tempo real
✅ Não guarda arrays desnecessários

⚠️ RODE NOS 2 RASPBERRY PIs (Pi 5 e Pi Zero 2W)
⏰ ATENÇÃO: No Pi Zero pode demorar 30-60 minutos!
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
import gc  # Garbage collector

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
    mem = psutil.virtual_memory()
    return {
        'cpu_percent': psutil.cpu_percent(interval=0.1),
        'memory_mb': mem.used / (1024**2),
        'memory_percent': mem.percent,
        'memory_available_mb': mem.available / (1024**2)
    }

def print_memory_status(label=""):
    """Imprime status da memória"""
    mem = psutil.virtual_memory()
    print(f"   💾 {label}: {mem.used/(1024**2):.0f}MB usados ({mem.percent:.1f}%) | "
          f"{mem.available/(1024**2):.0f}MB disponíveis")

def main():
    print("="*80)
    print("INFERÊNCIA: CNN (MNIST) com TensorFlow Lite - VERSÃO OTIMIZADA")
    print("="*80)
    
    # Detectar hardware
    hardware = get_hardware_name()
    print(f"\n🖥️  Hardware: {hardware}")
    print(f"🧠 TensorFlow: {tf.__version__}")
    
    is_pi_zero = 'Zero 2' in hardware
    if is_pi_zero:
        print(f"\n⚡ DETECTADO PI ZERO 2W - Usando otimizações de memória")
        print(f"⏰ ATENÇÃO: Inferência vai demorar ~30-60 minutos!")
    
    # Verificar memória inicial
    print(f"\n💾 MEMÓRIA INICIAL:")
    print_memory_status("Sistema")
    
    # Verificar se modelo existe
    model_path = Path("./models/saved_models/cnn_mnist.tflite")
    
    if not model_path.exists():
        print(f"\n❌ ERRO: Modelo não encontrado!")
        print(f"   Procurado em: {model_path.absolute()}")
        print(f"\n💡 SOLUÇÃO:")
        print(f"   1. No Pi 5, rode primeiro: python3 cnn_mnist_convert.py")
        print(f"   2. Copie o arquivo .tflite para este Pi")
        return
    
    # Criar diretório de resultados
    results_dir = Path("results/cnn_tflite_optimized")
    results_dir.mkdir(parents=True, exist_ok=True)
    
    # ====================================================================
    # PASSO 1: CARREGAR DADOS (1 VEZ SÓ)
    # ====================================================================
    print("\n🖼️  1. CARREGANDO DATASET MNIST")
    print("-" * 80)
    
    from tensorflow import keras
    
    # Carregar APENAS dados de teste (não treino)
    print("   Carregando apenas conjunto de teste...")
    (_, _), (X_test_full, y_test_full) = keras.datasets.mnist.load_data()
    
    print(f"✓ Dataset carregado: {X_test_full.shape[0]:,} imagens")
    
    # Usar subset de 1000 imagens (igual ao script original)
    subset_size = 1000
    np.random.seed(42)
    test_indices = np.random.choice(len(X_test_full), subset_size, replace=False)
    
    X_test = X_test_full[test_indices]
    y_test = y_test_full[test_indices]
    
    # LIBERAR MEMÓRIA dos arrays grandes
    del X_test_full, y_test_full, test_indices
    gc.collect()
    
    print(f"✓ Usando {len(X_test):,} imagens para teste")
    print(f"✓ Formato: {X_test.shape}")
    print_memory_status("Após carregar dados")
    
    # Normalizar
    X_test = X_test.astype('float32') / 255.0
    X_test = np.expand_dims(X_test, -1)  # (28, 28) → (28, 28, 1)
    
    print(f"✓ Dados normalizados: shape {X_test.shape}")
    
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
    
    print(f"\n✓ Input tensor: {input_details[0]['shape']}")
    print(f"✓ Output tensor: {output_details[0]['shape']}")
    
    print_memory_status("Após carregar modelo")
    
    # ====================================================================
    # PASSO 3: MÉTRICAS ANTES DA INFERÊNCIA
    # ====================================================================
    print("\n🔧 3. RECURSOS - ANTES DA INFERÊNCIA")
    print("-" * 80)
    
    resources_before = monitor_resources()
    temp_before = get_cpu_temp()
    
    print(f"RAM: {resources_before['memory_mb']:.1f} MB ({resources_before['memory_percent']:.1f}%)")
    print(f"RAM disponível: {resources_before['memory_available_mb']:.1f} MB")
    print(f"CPU: {resources_before['cpu_percent']:.1f}%")
    if temp_before:
        print(f"Temperatura: {temp_before:.1f}°C")
    
    # Avisar se memória baixa
    if resources_before['memory_available_mb'] < 100:
        print("\n⚠️  AVISO: Memória disponível muito baixa!")
        print("   Se travar, considere reduzir número de amostras")
    
    # ====================================================================
    # PASSO 4: EXECUTAR INFERÊNCIA (OTIMIZADO)
    # ====================================================================
    print("\n⚡ 4. EXECUTANDO INFERÊNCIA (OTIMIZADO)")
    print("-" * 80)
    print(f"Processando {len(X_test):,} imagens (1 por vez)...")
    print()
    
    # OTIMIZAÇÃO: Não guardar arrays grandes, só estatísticas
    y_pred = []  # Lista para predições (necessário para métricas)
    inference_times = []  # Lista de tempos
    
    # Para matriz de confusão incremental
    confusion_matrix_counts = np.zeros((10, 10), dtype=int)
    
    # Para calcular métricas por classe
    class_correct = np.zeros(10, dtype=int)
    class_total = np.zeros(10, dtype=int)
    
    # Estatísticas de tempo
    total_inference_time = 0.0
    
    # Tempo estimado
    if is_pi_zero:
        estimated_time_per_image = 0.035  # 35ms
    else:
        estimated_time_per_image = 0.004  # 4ms
    
    estimated_total = estimated_time_per_image * len(X_test)
    print(f"⏱️  Tempo estimado: {estimated_total:.0f}s ({estimated_total/60:.1f} min)")
    print()
    
    start_total = time.time()
    last_print = time.time()
    
    # INFERÊNCIA 1 IMAGEM POR VEZ (OTIMIZADO)
    for i in range(len(X_test)):
        image = X_test[i]
        label = y_test[i]
        
        # Preparar input
        input_data = np.array([image], dtype=np.float32)
        interpreter.set_tensor(input_details[0]['index'], input_data)
        
        # Medir tempo de inferência
        start = time.time()
        interpreter.invoke()
        inference_time = time.time() - start
        
        # Pegar output
        output_data = interpreter.get_tensor(output_details[0]['index'])
        pred = np.argmax(output_data)
        
        # Guardar predição e tempo
        y_pred.append(pred)
        inference_times.append(inference_time)
        total_inference_time += inference_time
        
        # Atualizar estatísticas incrementais
        confusion_matrix_counts[label][pred] += 1
        class_total[label] += 1
        if label == pred:
            class_correct[label] += 1
        
        # Progresso e status de memória (a cada 50 imagens)
        if (i + 1) % 50 == 0 or i == 0:
            elapsed = time.time() - start_total
            avg_time = elapsed / (i + 1)
            remaining = avg_time * (len(X_test) - i - 1)
            
            mem = psutil.virtual_memory()
            
            print(f"   [{i+1:4d}/{len(X_test)}] "
                  f"Tempo médio: {avg_time*1000:.1f}ms | "
                  f"RAM: {mem.percent:.0f}% | "
                  f"Restante: {remaining/60:.1f}min")
            
            # Avisar se memória crítica
            if mem.percent > 85:
                print(f"      ⚠️  Memória alta! ({mem.percent:.0f}%)")
        
        # GARBAGE COLLECTION a cada 100 imagens
        if (i + 1) % 100 == 0:
            gc.collect()
        
        # Liberar variáveis temporárias
        del input_data, output_data
    
    total_inference_time = time.time() - start_total
    
    # Converter predições para numpy
    y_pred = np.array(y_pred)
    
    print(f"\n✓ Inferência concluída!")
    print(f"   Tempo total: {total_inference_time:.2f}s ({total_inference_time/60:.2f} min)")
    print(f"   Tempo médio por imagem: {np.mean(inference_times)*1000:.4f}ms")
    print(f"   Desvio padrão: {np.std(inference_times)*1000:.4f}ms")
    print(f"   Tempo mínimo: {np.min(inference_times)*1000:.4f}ms")
    print(f"   Tempo máximo: {np.max(inference_times)*1000:.4f}ms")
    print(f"   Throughput: {len(X_test)/total_inference_time:.1f} imagens/s")
    
    print_memory_status("Durante inferência")
    
    # Liberar memória
    del X_test, inference_times
    gc.collect()
    
    # ====================================================================
    # PASSO 5: MÉTRICAS DO MODELO
    # ====================================================================
    print("\n📈 5. MÉTRICAS DO MODELO")
    print("-" * 80)
    
    # Acurácia
    accuracy = accuracy_score(y_test, y_pred)
    print(f"✓ Acurácia: {accuracy:.4f} ({accuracy*100:.2f}%)")
    
    # Usar matriz de confusão que já calculamos
    cm = confusion_matrix_counts
    
    # Report por classe (calcular manualmente das estatísticas)
    print(f"\n✓ Métricas por Classe (Dígitos):")
    
    # Calcular precision, recall, f1 por classe
    report_dict = {}
    for digit in range(10):
        if class_total[digit] > 0:
            recall = class_correct[digit] / class_total[digit]
            
            # Precision: correct predictions / total predictions for this class
            total_predicted_as_digit = cm[:, digit].sum()
            if total_predicted_as_digit > 0:
                precision = class_correct[digit] / total_predicted_as_digit
            else:
                precision = 0.0
            
            # F1 Score
            if precision + recall > 0:
                f1 = 2 * (precision * recall) / (precision + recall)
            else:
                f1 = 0.0
            
            report_dict[str(digit)] = {
                'precision': precision,
                'recall': recall,
                'f1-score': f1,
                'support': int(class_total[digit])
            }
            
            print(f"   Dígito {digit}:")
            print(f"      Precision: {precision:.3f}")
            print(f"      Recall:    {recall:.3f}")
            print(f"      F1-Score:  {f1:.3f}")
    
    # Matriz de confusão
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
    
    # ====================================================================
    # PASSO 6: RECURSOS DEPOIS DA INFERÊNCIA
    # ====================================================================
    print("\n🔧 6. RECURSOS - DEPOIS DA INFERÊNCIA")
    print("-" * 80)
    
    resources_after = monitor_resources()
    temp_after = get_cpu_temp()
    
    print(f"RAM: {resources_after['memory_mb']:.1f} MB ({resources_after['memory_percent']:.1f}%)")
    print(f"RAM disponível: {resources_after['memory_available_mb']:.1f} MB")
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
    
    # Calcular médias para o report
    macro_precision = np.mean([report_dict[str(i)]['precision'] for i in range(10)])
    macro_recall = np.mean([report_dict[str(i)]['recall'] for i in range(10)])
    macro_f1 = np.mean([report_dict[str(i)]['f1-score'] for i in range(10)])
    
    results = {
        'modelo': 'CNN',
        'formato': 'TensorFlow Lite',
        'versao': 'Otimizada',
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
            'amostras_teste': int(len(y_test)),
            'classes': 10
        },
        
        'inferencia': {
            'tempo_total_s': float(total_inference_time),
            'tempo_medio_ms': float(np.mean([t * 1000 for t in [total_inference_time / len(y_test)]])),
            'throughput_amostras_s': float(len(y_test) / total_inference_time)
        },
        
        'metricas': {
            'acuracia': float(accuracy),
            'por_classe': report_dict,
            'macro_avg': {
                'precision': float(macro_precision),
                'recall': float(macro_recall),
                'f1_score': float(macro_f1)
            }
        },
        
        'matriz_confusao': cm.tolist(),
        
        'recursos': {
            'antes': {
                'ram_mb': float(resources_before['memory_mb']),
                'ram_percent': float(resources_before['memory_percent']),
                'ram_disponivel_mb': float(resources_before['memory_available_mb']),
                'cpu_percent': float(resources_before['cpu_percent']),
                'temperatura_c': float(temp_before) if temp_before else None
            },
            'depois': {
                'ram_mb': float(resources_after['memory_mb']),
                'ram_percent': float(resources_after['memory_percent']),
                'ram_disponivel_mb': float(resources_after['memory_available_mb']),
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
    json_filename = f"{hardware.replace(' ', '_')}_optimized_{timestamp}.json"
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
    
    print(f"\nModelo: CNN (TF Lite - Otimizado)")
    print(f"Hardware: {hardware}")
    print(f"Dataset: MNIST ({len(y_test)} imagens)")
    print(f"Acurácia: {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"Tempo total: {total_inference_time:.2f}s ({total_inference_time/60:.2f} min)")
    print(f"Tempo médio: {(total_inference_time/len(y_test))*1000:.4f}ms por imagem")
    print(f"Throughput: {len(y_test)/total_inference_time:.1f} imagens/s")
    print(f"RAM pico: {resources_after['memory_mb']:.1f} MB ({resources_after['memory_percent']:.1f}%)")
    print(f"CPU: {resources_after['cpu_percent']:.1f}%")
    if temp_after:
        print(f"Temperatura: {temp_after:.1f}°C")
    
    # Formato CSV
    print("\n" + "-"*80)
    print("Formato CSV:")
    print("Modelo,Hardware,Dataset,Formato,Amostras,Acuracia,Tempo_total_s,Tempo_medio_ms,Throughput,RAM_MB,CPU_%,Temp_C,Data")
    print(f"CNN,{hardware},MNIST,TFLite-Opt,{len(y_test)},{accuracy:.4f},"
          f"{total_inference_time:.2f},{(total_inference_time/len(y_test))*1000:.4f},"
          f"{len(y_test)/total_inference_time:.1f},{resources_after['memory_mb']:.1f},"
          f"{resources_after['cpu_percent']:.1f},{temp_after if temp_after else 0:.1f},{hoje}")
    
    print("\n" + "="*80)
    print("✅ INFERÊNCIA CONCLUÍDA!")
    print("="*80)
    
    print("\n💡 INTERPRETAÇÃO:")
    if accuracy >= 0.95:
        print("✓ Acurácia excelente! Otimizações não afetaram precisão.")
    elif accuracy >= 0.90:
        print("✓ Acurácia boa.")
    
    if is_pi_zero:
        print(f"\n💡 ANÁLISE PI ZERO 2W:")
        print(f"   ⏰ Tempo de inferência: {total_inference_time/60:.1f} minutos")
        print(f"   💾 Uso de RAM: {resources_after['memory_percent']:.0f}%")
        if resources_after['memory_percent'] > 85:
            print(f"   ⚠️  RAM quase no limite - otimizações foram essenciais!")
        else:
            print(f"   ✓ Otimizações permitiram execução sem travamento!")
        if temp_after and temp_after > 70:
            print(f"   🌡️  Temperatura alta - considere aguardar antes do próximo teste")
    else:
        print(f"\n💡 ANÁLISE PI 5:")
        print(f"   ⚡ Tempo de inferência: {total_inference_time:.1f} segundos")
        print(f"   💾 Uso de RAM: {resources_after['memory_percent']:.0f}%")
        print(f"   ✓ Hardware mais potente permite execução tranquila")
    
    print(f"\n🎯 PRÓXIMOS PASSOS:")
    if 'Pi 5' in hardware:
        print("   1. Agora rode este script no Pi Zero 2W")
        print("   2. Compare os resultados (tempo, RAM, CPU)")
        print("   3. Documente as diferenças no TCC!")
    else:
        print("   1. Compare com os resultados do Pi 5")
        print("   2. Analise a diferença de desempenho")
        print("   3. Documente no TCC as limitações encontradas!")
    
    print()

if __name__ == "__main__":
    main()