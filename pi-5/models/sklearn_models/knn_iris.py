#!/usr/bin/env python3
"""
TCC: Machine Learning em Dispositivos Embarcados
Modelo 4: KNN com Iris Dataset
Dataset: Medidas de pétalas e sépalas de flores
Tarefa: Classificação (3 espécies de flores)
"""

import time
import psutil
import platform
import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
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
    print("MODELO 4: KNN (K-Nearest Neighbors) - Iris Dataset")
    print("="*80)
    
    # Detectar hardware
    hardware = get_hardware_name()
    print(f"\n🖥️  Hardware: {hardware}")
    
    # Carregar dataset
    print("\n🌸 1. CARREGANDO DATASET")
    print("-" * 80)
    print("Dataset: Iris")
    print("Descrição: Medidas de pétalas e sépalas de flores íris")
    print("Features: 4 medidas (comprimento/largura de pétala e sépala)")
    print("Classes: 3 espécies (Setosa, Versicolor, Virginica)")
    
    iris = load_iris()
    X, y = iris.data, iris.target
    feature_names = iris.feature_names
    target_names = iris.target_names
    
    print(f"\n✓ Total de amostras: {X.shape[0]:,}")
    print(f"✓ Features: {X.shape[1]}")
    print(f"✓ Classes: {len(np.unique(y))}")
    print(f"✓ Nomes das classes: {list(target_names)}")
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
    
    # Normalização (recomendado para KNN por usar distâncias)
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
    
    # Treinamento
    print("\n🚀 4. TREINANDO MODELO")
    print("-" * 80)
    print("Hiperparâmetros:")
    print("  - n_neighbors: 5 (número de vizinhos)")
    print("  - metric: euclidean (distância)")
    print("  - weights: uniform (todos vizinhos têm mesmo peso)")
    
    model = KNeighborsClassifier(
        n_neighbors=5,
        metric='euclidean',
        weights='uniform'
    )
    
    start_time = time.time()
    model.fit(X_train_scaled, y_train)
    training_time = time.time() - start_time
    
    print(f"\n✓ Tempo de treinamento: {training_time:.4f}s")
    print(f"✓ Amostras armazenadas: {len(X_train)}")
    print("  (KNN não 'treina', apenas guarda os dados)")
    
    # Inferência
    print("\n⚡ 5. EXECUTANDO INFERÊNCIA")
    print("-" * 80)
    
    # Medir tempo de inferência
    start_time = time.time()
    y_pred = model.predict(X_test_scaled)
    inference_time = time.time() - start_time
    
    print(f"✓ Tempo de inferência total: {inference_time:.4f}s")
    print(f"✓ Tempo por amostra: {(inference_time/len(X_test))*1000:.4f}ms")
    print(f"✓ Throughput: {len(X_test)/inference_time:.0f} amostras/s")
    
    # Nota sobre KNN
    print("\n💡 Nota sobre KNN:")
    print("   - 'Treino' é instantâneo (apenas guarda dados)")
    print("   - Inferência é mais lenta (calcula distância para todos vizinhos)")
    print(f"   - Para cada predição: compara com {len(X_train)} amostras")
    
    # Métricas de performance do modelo
    print("\n📈 6. MÉTRICAS DO MODELO")
    print("-" * 80)
    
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
    
    # Análise dos erros
    errors = np.sum(y_test != y_pred)
    print(f"\n✓ Total de erros: {errors}/{len(y_test)}")
    if errors > 0:
        print(f"✓ Amostras mal classificadas:")
        error_indices = np.where(y_test != y_pred)[0]
        for idx in error_indices[:5]:  # Mostrar no máximo 5
            print(f"   - Real: {target_names[y_test[idx]]}, "
                  f"Predito: {target_names[y_pred[idx]]}")
    
    # Métricas de recursos após treinamento
    print("\n🔧 7. RECURSOS - APÓS TREINAMENTO")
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
    
    print(f"KNN | {hardware} | Iris | Classificação | Acurácia | "
          f"{accuracy:.4f} | {training_time:.4f} | {inference_time*1000:.4f} | "
          f"{resources_after['memory_mb']:.1f} | {resources_after['cpu_percent']:.1f} | "
          f"{temp_after if temp_after else 0:.1f} | {hoje}")
    
    print("\n" + "="*80)
    print("✅ TESTE CONCLUÍDO!")
    print("="*80)
    
    # Interpretação dos resultados
    print("\n💡 INTERPRETAÇÃO:")
    if accuracy >= 0.98:
        print("✓ Acurácia excelente! KNN classificou quase perfeitamente.")
    elif accuracy >= 0.90:
        print("✓ Acurácia muito boa. KNN teve bom desempenho.")
    elif accuracy >= 0.80:
        print("✓ Acurácia boa. Algumas confusões entre classes similares.")
    else:
        print("⚠ Acurácia moderada. Pode precisar ajustar K ou features.")
    
    print(f"\n💡 COMPARAÇÃO KNN:")
    print(f"✓ KNN não 'aprende' padrões (lazy learning)")
    print(f"✓ Treino instantâneo, mas inferência mais lenta")
    print(f"✓ Tempo de inferência aumenta linearmente com tamanho do dataset")
    
    if temp_after and temp_after > 70:
        print("\n⚠ ATENÇÃO: Temperatura alta! Considere pausas entre testes.")
    elif temp_after and temp_after < 55:
        print("\n✓ Temperatura excelente! Cooling funcionando perfeitamente.")
    
    # Salvar resultados em JSON
    results = {
        'modelo': 'KNN',
        'hardware': hardware,
        'dataset': 'Iris',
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
        'n_neighbors': 5,
        'metric': 'euclidean',
        'weights': 'uniform',
        'erros_classificacao': int(errors),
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
    results_dir = Path("../../results/knn")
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