#!/usr/bin/env python3
"""
TCC: Machine Learning em Dispositivos Embarcados
Script de Conversão: MLP para TensorFlow Lite

ESTE SCRIPT:
1. Treina o modelo MLP com TensorFlow completo
2. Salva o modelo .h5 (formato original)
3. Converte para .tflite (formato otimizado)
4. Testa que a conversão funcionou

RODA: 1 vez no Pi 5 (para treinar e converter)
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
from sklearn.metrics import accuracy_score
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

def main():
    print("="*80)
    print("🔄 CONVERSÃO: MLP Wine → TensorFlow Lite")
    print("="*80)
    
    hardware = get_hardware_name()
    print(f"\n🖥️  Hardware: {hardware}")
    print(f"🧠 TensorFlow: {tf.__version__}")
    
    # ==========================================================================
    # PARTE 1: CARREGAR E PREPARAR DADOS (IGUAL AO ORIGINAL)
    # ==========================================================================
    print("\n🍷 1. CARREGANDO DATASET")
    print("-" * 80)
    
    wine = load_wine()
    X, y = wine.data, wine.target
    
    print(f"✓ Dataset Wine carregado")
    print(f"✓ Amostras: {X.shape[0]}, Features: {X.shape[1]}, Classes: {len(np.unique(y))}")
    
    # Split treino/teste
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    
    # Normalização
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    print(f"✓ Treino: {len(X_train)}, Teste: {len(X_test)}")
    
    # ==========================================================================
    # PARTE 2: CRIAR E TREINAR MODELO (IGUAL AO ORIGINAL)
    # ==========================================================================
    print("\n🚀 2. CRIANDO E TREINANDO MODELO")
    print("-" * 80)
    print("Arquitetura: Input(13) → Dense(64) → Dropout(0.3) → Dense(32) → Dropout(0.3) → Output(3)")
    
    model = keras.Sequential([
        layers.Dense(64, activation='relu', input_shape=(X_train_scaled.shape[1],), name='hidden1'),
        layers.Dropout(0.3, name='dropout1'),
        layers.Dense(32, activation='relu', name='hidden2'),
        layers.Dropout(0.3, name='dropout2'),
        layers.Dense(len(np.unique(y)), activation='softmax', name='output')
    ])
    
    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    total_params = model.count_params()
    print(f"✓ Total de parâmetros: {total_params:,}")
    
    # Treinar
    print("\n⏳ Treinando... (50 epochs)")
    start_time = time.time()
    
    history = model.fit(
        X_train_scaled, y_train,
        epochs=50,
        batch_size=32,
        validation_split=0.2,
        verbose=0  # Silencioso para não poluir output
    )
    
    training_time = time.time() - start_time
    print(f"✓ Treinamento concluído em {training_time:.2f}s ({training_time/60:.2f} min)")
    
    # Testar acurácia
    y_pred_probs = model.predict(X_test_scaled, verbose=0)
    y_pred = np.argmax(y_pred_probs, axis=1)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"✓ Acurácia no teste: {accuracy:.4f} ({accuracy*100:.2f}%)")
    
    # ==========================================================================
    # PARTE 3: SALVAR MODELO ORIGINAL (.h5)
    # ==========================================================================
    print("\n💾 3. SALVANDO MODELO ORIGINAL")
    print("-" * 80)
    
    # Criar pasta se não existir
    models_dir = Path("saved_models")
    models_dir.mkdir(parents=True, exist_ok=True)
    
    h5_path = models_dir / "mlp_wine.h5"
    model.save(h5_path)
    
    h5_size = h5_path.stat().st_size / (1024 * 1024)  # MB
    print(f"✓ Modelo salvo: {h5_path}")
    print(f"✓ Tamanho: {h5_size:.2f} MB")
    
    # ==========================================================================
    # PARTE 4: CONVERTER PARA TENSORFLOW LITE ⭐ NOVO!
    # ==========================================================================
    print("\n⭐ 4. CONVERTENDO PARA TENSORFLOW LITE")
    print("-" * 80)
    print("💡 O que é TF Lite Converter?")
    print("   - Pega o modelo TensorFlow completo")
    print("   - Otimiza para dispositivos móveis/embarcados")
    print("   - Reduz tamanho e melhora velocidade")
    print()
    
    # Criar conversor
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    
    # Configurações de otimização (opcional, mas recomendado)
    print("✓ Aplicando otimizações...")
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    
    # Converter!
    print("✓ Convertendo...")
    tflite_model = converter.convert()
    
    # Salvar .tflite
    tflite_path = models_dir / "mlp_wine.tflite"
    with open(tflite_path, 'wb') as f:
        f.write(tflite_model)
    
    tflite_size = tflite_path.stat().st_size / (1024 * 1024)  # MB
    print(f"✓ Modelo TF Lite salvo: {tflite_path}")
    print(f"✓ Tamanho: {tflite_size:.2f} MB")
    
    # Comparação de tamanhos
    reduction = ((h5_size - tflite_size) / h5_size) * 100
    print(f"\n📊 COMPARAÇÃO DE TAMANHOS:")
    print(f"   TensorFlow (.h5):  {h5_size:.2f} MB")
    print(f"   TF Lite (.tflite): {tflite_size:.2f} MB")
    print(f"   Redução: {reduction:.1f}%")
    
    # ==========================================================================
    # PARTE 5: TESTAR O MODELO CONVERTIDO
    # ==========================================================================
    print("\n🧪 5. TESTANDO MODELO CONVERTIDO")
    print("-" * 80)
    print("💡 Vamos testar se o .tflite funciona igual ao .h5")
    print()
    
    # Carregar interpretador TF Lite
    interpreter = tf.lite.Interpreter(model_path=str(tflite_path))
    interpreter.allocate_tensors()
    
    # Obter detalhes de entrada/saída
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    
    print(f"✓ Interpretador TF Lite carregado")
    print(f"✓ Input shape: {input_details[0]['shape']}")
    print(f"✓ Output shape: {output_details[0]['shape']}")
    
    # Fazer predições com TF Lite
    print("\n✓ Testando inferência TF Lite...")
    tflite_predictions = []
    
    for i in range(len(X_test_scaled)):
        # Preparar input (TF Lite precisa de float32 e shape correto)
        input_data = X_test_scaled[i:i+1].astype(np.float32)
        
        # Fazer predição
        interpreter.set_tensor(input_details[0]['index'], input_data)
        interpreter.invoke()
        output_data = interpreter.get_tensor(output_details[0]['index'])
        
        tflite_predictions.append(output_data[0])
    
    tflite_predictions = np.array(tflite_predictions)
    y_pred_tflite = np.argmax(tflite_predictions, axis=1)
    accuracy_tflite = accuracy_score(y_test, y_pred_tflite)
    
    print(f"✓ Acurácia TF Lite: {accuracy_tflite:.4f} ({accuracy_tflite*100:.2f}%)")
    
    # Comparar predições
    diff = np.abs(y_pred_probs - tflite_predictions).max()
    matches = (y_pred == y_pred_tflite).sum()
    
    print(f"\n📊 COMPARAÇÃO TF vs TF Lite:")
    print(f"   Acurácia TF:      {accuracy:.4f}")
    print(f"   Acurácia TF Lite: {accuracy_tflite:.4f}")
    print(f"   Diferença máxima nas probabilidades: {diff:.6f}")
    print(f"   Predições idênticas: {matches}/{len(X_test)} ({matches/len(X_test)*100:.1f}%)")
    
    if accuracy == accuracy_tflite:
        print("\n✅ SUCESSO! Conversão perfeita - resultados idênticos!")
    elif diff < 0.01:
        print("\n✅ SUCESSO! Conversão excelente - diferenças mínimas!")
    else:
        print("\n⚠️  Conversão OK, mas há pequenas diferenças (normal em otimizações)")
    
    # ==========================================================================
    # PARTE 6: SALVAR TAMBÉM O SCALER (para usar na inferência)
    # ==========================================================================
    print("\n💾 6. SALVANDO SCALER")
    print("-" * 80)
    print("💡 O scaler é necessário para normalizar novos dados na inferência!")
    
    import pickle
    scaler_path = models_dir / "mlp_wine_scaler.pkl"
    with open(scaler_path, 'wb') as f:
        pickle.dump(scaler, f)
    
    print(f"✓ Scaler salvo: {scaler_path}")
    
    # ==========================================================================
    # PARTE 7: RESUMO FINAL
    # ==========================================================================
    print("\n" + "="*80)
    print("✅ CONVERSÃO CONCLUÍDA!")
    print("="*80)
    
    print("\n📁 ARQUIVOS GERADOS:")
    print(f"   1. {h5_path.name} ({h5_size:.2f} MB) - Modelo TensorFlow completo")
    print(f"   2. {tflite_path.name} ({tflite_size:.2f} MB) - Modelo TF Lite otimizado")
    print(f"   3. {scaler_path.name} - Scaler para normalização")
    
    print("\n🚀 PRÓXIMOS PASSOS:")
    print("   1. Use o script 'mlp_wine_tflite.py' para fazer inferência")
    print("   2. Rode no Pi 5 primeiro para testar")
    print("   3. Depois rode no Pi Zero 2W para comparar")
    
    print("\n💡 VANTAGENS DO TF LITE:")
    print(f"   ✓ Modelo {reduction:.0f}% menor")
    print("   ✓ Inferência mais rápida")
    print("   ✓ Usa menos RAM")
    print("   ✓ Funciona no Pi Zero 2W!")
    
    # Salvar info da conversão
    conversion_info = {
        'modelo': 'MLP',
        'dataset': 'Wine Quality',
        'hardware_conversao': hardware,
        'tensorflow_version': tf.__version__,
        'data_conversao': time.strftime('%Y-%m-%d %H:%M:%S'),
        'tempo_treinamento_s': float(training_time),
        'acuracia_tf': float(accuracy),
        'acuracia_tflite': float(accuracy_tflite),
        'total_parametros': int(total_params),
        'tamanho_h5_mb': float(h5_size),
        'tamanho_tflite_mb': float(tflite_size),
        'reducao_tamanho_percent': float(reduction),
        'max_diff_probabilidades': float(diff),
        'predicoes_identicas': int(matches),
        'predicoes_total': int(len(X_test)),
        'arquivos': {
            'modelo_h5': str(h5_path),
            'modelo_tflite': str(tflite_path),
            'scaler': str(scaler_path)
        }
    }
    
    info_path = models_dir / "mlp_wine_conversion_info.json"
    with open(info_path, 'w', encoding='utf-8') as f:
        json.dump(conversion_info, f, indent=2, ensure_ascii=False)
    
    print(f"\n💾 Info da conversão salva: {info_path}")
    print()

if __name__ == "__main__":
    main()