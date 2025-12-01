"""
TCC: Machine Learning em Dispositivos Embarcados
Modelo Baseline: Linear Regression com Iris Dataset
"""

import time
import psutil
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import numpy as np

def monitor_resources():
    """Coleta métricas de recursos do sistema"""
    return {
        'cpu_percent': psutil.cpu_percent(interval=0.1),
        'memory_mb': psutil.virtual_memory().used / (1024**2),
        'memory_percent': psutil.virtual_memory().percent
    }

def get_cpu_temp():
    """Lê temperatura da CPU"""
    try:
        with open('/sys/class/thermal/thermal_zone0/temp', 'r') as f:
            return float(f.read()) / 1000.0
    except:
        return None

def main():
    print("="*60)
    print("BASELINE: Linear Regression - Iris Dataset")
    print("="*60)
    
    # Carregar dataset
    print("\n1. Carregando Iris Dataset...")
    iris = load_iris()
    X, y = iris.data, iris.target
    print(f"   Dataset: {X.shape[0]} amostras, {X.shape[1]} features")
    
    # Split treino/teste
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )
    print(f"   Treino: {X_train.shape[0]} amostras")
    print(f"   Teste: {X_test.shape[0]} amostras")
    
    # Métricas antes do treinamento
    resources_before = monitor_resources()
    temp_before = get_cpu_temp()
    
    # Treinamento
    print("\n2. Treinando modelo...")
    model = LinearRegression()
    
    start_time = time.time()
    model.fit(X_train, y_train)
    training_time = time.time() - start_time
    
    print(f"   Tempo de treinamento: {training_time:.4f}s")
    
    # Inferência
    print("\n3. Executando inferência...")
    start_time = time.time()
    y_pred = model.predict(X_test)
    inference_time = time.time() - start_time
    
    print(f"   Tempo de inferência: {inference_time:.4f}s")
    print(f"   Tempo por amostra: {(inference_time/len(X_test))*1000:.4f}ms")
    
    # Métricas de performance
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    print("\n4. Métricas do Modelo:")
    print(f"   MSE (Mean Squared Error): {mse:.4f}")
    print(f"   R² Score: {r2:.4f}")
    
    # Métricas de recursos
    resources_after = monitor_resources()
    temp_after = get_cpu_temp()
    
    print("\n5. Métricas de Hardware:")
    print(f"   CPU: {resources_after['cpu_percent']:.1f}%")
    print(f"   Memória: {resources_after['memory_mb']:.2f} MB "
          f"({resources_after['memory_percent']:.1f}%)")
    if temp_after:
        print(f"   Temperatura: {temp_after:.1f}°C")
    
    # Salvar resultados
    results = {
        'dataset': 'Iris',
        'model': 'Linear Regression',
        'samples_train': len(X_train),
        'samples_test': len(X_test),
        'training_time': training_time,
        'inference_time': inference_time,
        'mse': mse,
        'r2_score': r2,
        'cpu_percent': resources_after['cpu_percent'],
        'memory_mb': resources_after['memory_mb'],
        'temperature': temp_after
    }
    
    # Salvar em arquivo
    import json
    from datetime import datetime
    from pathlib import Path
    
    # Criar diretório se não existir
    results_dir = Path("../../results/linear_regression")
    results_dir.mkdir(parents=True, exist_ok=True)
    
    # Nome do arquivo com timestamp
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = results_dir / f"baseline_lr_iris_{timestamp}.json"
    
    with open(filename, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print(f"\n✓ Resultados salvos em: {filename}")
    print("="*60)

if __name__ == "__main__":
    main()