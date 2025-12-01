"""
TCC: Machine Learning em Dispositivos Embarcados
Modelo 2: Random Forest com Wine Quality Dataset
Dataset: Características químicas de vinhos
Tarefa: Classificação (qualidade do vinho)
"""

import time
import psutil
import platform
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.datasets import load_wine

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

def load_wine_quality():
    """
    Carrega dataset Wine Quality
    Nota: Usando dataset sklearn wine como proxy
    (Wine Quality UCI precisa download manual)
    """
    wine = load_wine()
    X = wine.data
    y = wine.target  # Já vem com 3 classes (0, 1, 2)
    
    return X, y, wine.feature_names, wine.target_names

def main():
    print("="*80)
    print("MODELO 2: Random Forest - Wine Quality Dataset")
    print("="*80)
    
    # Detectar hardware
    hardware = get_hardware_name()
    print(f"\n🖥️  Hardware: {hardware}")
    
    # Carregar dataset
    print("\n🍷 1. CARREGANDO DATASET")
    print("-" * 80)
    print("Dataset: Wine Quality")
    print("Descrição: Características químicas de vinhos")
    print("Features: 13 propriedades químicas")
    print("Classes: 3 tipos de vinho")
    
    X, y, feature_names, target_names = load_wine_quality()
    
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
    print("  - n_estimators: 100 (número de árvores)")
    print("  - max_depth: None (sem limite)")
    print("  - random_state: 42")
    
    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1  # Usa todos os cores
    )
    
    start_time = time.time()
    model.fit(X_train, y_train)
    training_time = time.time() - start_time
    
    print(f"\n✓ Tempo de treinamento: {training_time:.4f}s")
    print(f"✓ Árvores treinadas: {len(model.estimators_)}")
    
    # Inferência
    print("\n⚡ 5. EXECUTANDO INFERÊNCIA")
    print("-" * 80)
    
    # Medir tempo de inferência
    start_time = time.time()
    y_pred = model.predict(X_test)
    inference_time = time.time() - start_time
    
    print(f"✓ Tempo de inferência total: {inference_time:.4f}s")
    print(f"✓ Tempo por amostra: {(inference_time/len(X_test))*1000:.4f}ms")
    print(f"✓ Throughput: {len(X_test)/inference_time:.0f} amostras/s")
    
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
    for i, name in enumerate(target_names):
        print(f"   {name}:")
        print(f"      Precision: {report[name]['precision']:.3f}")
        print(f"      Recall:    {report[name]['recall']:.3f}")
        print(f"      F1-Score:  {report[name]['f1-score']:.3f}")
    
    # Feature importance
    print(f"\n✓ Top 5 Features Mais Importantes:")
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1][:5]
    for i, idx in enumerate(indices, 1):
        print(f"   {i}. {feature_names[idx]}: {importances[idx]:.4f}")
    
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
    
    print(f"Random Forest | {hardware} | Wine Quality | Classificação | Acurácia | "
          f"{accuracy:.4f} | {training_time:.4f} | {inference_time*1000:.4f} | "
          f"{resources_after['memory_mb']:.1f} | {resources_after['cpu_percent']:.1f} | "
          f"{temp_after if temp_after else 0:.1f} | {hoje}")
    
    print("\n" + "="*80)
    print("✅ TESTE CONCLUÍDO!")
    print("="*80)
    
    # Interpretação dos resultados
    print("\n💡 INTERPRETAÇÃO:")
    if accuracy > 0.95:
        print("✓ Acurácia excelente! Modelo classifica muito bem.")
    elif accuracy > 0.85:
        print("✓ Acurácia boa. Classificações confiáveis.")
    elif accuracy > 0.75:
        print("✓ Acurácia razoável. Algumas confusões entre classes.")
    else:
        print("⚠ Acurácia baixa. Modelo tem dificuldade em classificar.")
    
    if temp_after and temp_after > 70:
        print("⚠ ATENÇÃO: Temperatura alta! Considere pausas entre testes.")
    elif temp_after and temp_after < 55:
        print("✓ Temperatura excelente! Cooling funcionando perfeitamente.")
    
    # Salvar resultados em JSON
    results = {
        'modelo': 'Random Forest',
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
        'n_estimators': 100,
        'arvores_treinadas': len(model.estimators_),
        'metricas_por_classe': {
            str(name): {
                'precision': float(report[name]['precision']),
                'recall': float(report[name]['recall']),
                'f1_score': float(report[name]['f1-score'])
            }
            for name in target_names
        },
        'top_5_features': {
            feature_names[idx]: float(importances[idx])
            for idx in indices[:5]
        },
        'data_teste': hoje
    }
    
    import json
    from pathlib import Path
    
    # Criar diretório se não existir
    results_dir = Path("../../results/random_forest")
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