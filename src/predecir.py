"""
Producción · Proyecto lluvia La Morita (Tumbaco)
Se ejecuta cada hora con GitHub Actions (.github/workflows/clima.yml).

1. Ingesta: Open-Meteo, últimas 24 h reales + próximas 6 h.
2. Aplica los 5 modelos empaquetados (recetas de Orange).
3. Auditoría de las últimas 24 h (matriz de confusión por modelo).
4. Predice la próxima hora y verifica las predicciones pasadas.
5. Guarda data/auditoria_24h.csv, data/historial_predicciones.csv y data/estado_clima.json.
"""
import json
import math
import pickle
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import requests

# ============================================================
# CONFIGURACIÓN
# ============================================================
LAT, LON = -0.222, -78.381                 # La Morita, Tumbaco (redondeado)
SECTOR = 'La Morita, Tumbaco'
ZONA = 'America/Guayaquil'
MODELO_PRINCIPAL = 'Random Forest'         # el que se muestra primero en el dashboard

RAIZ = Path(__file__).resolve().parent.parent
DATA = RAIZ / 'data'
MODELS = RAIZ / 'models'
COLS = ['temperature_2m', 'relative_humidity_2m', 'wind_speed_10m']

# ============================================================
# 1. REGRESIÓN LINEAL (coeficientes de Orange)
# ============================================================
lin_int = -6.9415
lin_t   = 0.204719
lin_h   = 0.0449536
lin_v   = 0.0473795
UMBRAL_MM = 0.3      # elegido con los 14 días de entrenamiento (exactitud balanceada)

def predecir_lineal(row):
    mm = (lin_int + lin_t*row['temperature_2m'] + lin_h*row['relative_humidity_2m']
          + lin_v*row['wind_speed_10m'])
    return ('Si' if mm > UMBRAL_MM else 'No'), round(mm, 3)

# ============================================================
# 2. REGRESIÓN LOGÍSTICA (coeficientes de Orange, valores directos)
# ============================================================
log_int = -43.0852
log_t   = 1.30867
log_h   = 0.250511
log_v   = 0.228756

def predecir_logistica(row):
    z = (log_int + log_t*row['temperature_2m'] + log_h*row['relative_humidity_2m']
         + log_v*row['wind_speed_10m'])
    prob = 1 / (1 + math.exp(-z))
    return ('Si' if prob >= 0.5 else 'No'), round(prob * 100, 1)

# ============================================================
# 3. ÁRBOL DE DECISIÓN (reglas de Orange: profundidad 5, mínimo 15 por hoja)
# ============================================================
def predecir_arbol(row):
    t = row['temperature_2m']
    h = row['relative_humidity_2m']
    v = row['wind_speed_10m']

    if t <= 13.0:
        return 'No'  # [17 No,  2 Si]
    else:
        if h <= 96:
            if t <= 14.9:
                if h <= 92:
                    return 'No'  # [23 No,  2 Si]
                else:
                    if v <= 2.6:
                        return 'No'  # [22 No,  6 Si]
                    else:
                        return 'No'  # [ 8 No,  8 Si]
            else:
                if h <= 67:
                    if v <= 6.6:
                        return 'No'  # [30 No,  8 Si]
                    else:
                        return 'Si'  # [ 9 No, 13 Si]
                else:
                    if t <= 18.0:
                        return 'Si'  # [32 No, 49 Si]
                    else:
                        return 'Si'  # [ 1 No, 21 Si]
        else:
            if v <= 3.7:
                if t <= 14.8:
                    if h <= 98:
                        return 'No'  # [18 No, 17 Si]
                    else:
                        return 'Si'  # [ 5 No, 12 Si]
                else:
                    return 'Si'  # [ 3 No, 12 Si]
            else:
                return 'Si'  # [ 2 No, 16 Si]

# ============================================================
# 4 y 5. RANDOM FOREST y kNN (archivos exportados de Orange en models/)
# ============================================================
ARCHIVO_RF  = MODELS / 'rf_desde_orange.pkl'
ARCHIVO_KNN = MODELS / 'knn_desde_orange.pkl'
INDICE_SI = 1        # en Orange: 0 = 'No', 1 = 'Si'

# ============================================================
# EJECUCIÓN (no hace falta cambiar nada desde aquí)
# ============================================================

def cargar_pkl(ruta):
    with open(ruta, 'rb') as f:
        return pickle.load(f)


def con_pkl(modelo):
    def predecir(row):
        x = [[row[c] for c in COLS]]
        prob = modelo.predict_proba(x)[0][INDICE_SI]
        return ('Si' if prob >= 0.5 else 'No'), round(prob * 100, 1)
    return predecir


def ingesta():
    params = {
        'latitude': LAT, 'longitude': LON,
        'hourly': 'temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m',
        'past_days': 1, 'forecast_days': 2, 'timezone': ZONA,
    }
    r = requests.get('https://api.open-meteo.com/v1/forecast', params=params, timeout=30)
    r.raise_for_status()
    df = pd.DataFrame(r.json()['hourly']).dropna(subset=COLS)
    df['time_dt'] = pd.to_datetime(df['time'])
    ahora = datetime.now(ZoneInfo(ZONA)).replace(tzinfo=None)
    pasado = df[df['time_dt'] <= ahora].tail(24).copy()
    pasado['real'] = pasado['precipitation'].apply(lambda x: 'Si' if x > 0 else 'No')
    futuro = df[df['time_dt'] > ahora].head(6).copy()
    return ahora, pasado, futuro


def matriz(real, pred):
    vp = int(((real == 'Si') & (pred == 'Si')).sum())
    vn = int(((real == 'No') & (pred == 'No')).sum())
    fp = int(((real == 'No') & (pred == 'Si')).sum())
    fn = int(((real == 'Si') & (pred == 'No')).sum())
    total = vp + vn + fp + fn
    return {'VP': vp, 'VN': vn, 'FP': fp, 'FN': fn, 'horas': total,
            'efectividad': round((vp + vn) / total * 100, 1) if total else None}


def leer_csv(ruta, columnas):
    if ruta.exists():
        return pd.read_csv(ruta, dtype={'hora_objetivo': str, 'real': object, 'acierto': object})
    return pd.DataFrame(columns=columnas)


def main():
    DATA.mkdir(exist_ok=True)
    modelos = {
        'Regresión lineal':    (predecir_lineal, 'mm'),
        'Regresión logística': (predecir_logistica, 'probabilidad'),
        'Árbol de decisión':   (lambda r: (predecir_arbol(r), None), None),
        'Random Forest':       (con_pkl(cargar_pkl(ARCHIVO_RF)), 'probabilidad'),
        'kNN':                 (con_pkl(cargar_pkl(ARCHIVO_KNN)), 'probabilidad'),
    }

    ahora, pasado, futuro = ingesta()
    ultima_hora = pasado['time'].iloc[-1]
    hora_objetivo = futuro['time'].iloc[0]
    print(f'Hora Ecuador: {ahora:%Y-%m-%d %H:%M} | última hora de datos: {ultima_hora} '
          f'| hora objetivo: {hora_objetivo}')

    # Si ya se procesó esta misma hora de datos, no se hace nada (evita commits repetidos)
    ruta_estado = DATA / 'estado_clima.json'
    if ruta_estado.exists():
        anterior = json.loads(ruta_estado.read_text(encoding='utf-8'))
        if anterior.get('ultima_hora_datos') == ultima_hora:
            print('Sin datos nuevos de Open-Meteo: no se actualiza nada.')
            return

    fecha = f'{ahora:%Y-%m-%d %H:%M}'

    # --- Auditoría de las últimas 24 h (cada modelo contra la lluvia real) ---
    filas_aud = []
    for nombre, (fn, _) in modelos.items():
        pred = pasado.apply(lambda r: fn(r)[0], axis=1)
        filas_aud.append({'fecha_ejecucion': fecha, 'ultima_hora_datos': ultima_hora,
                          'modelo': nombre, **matriz(pasado['real'], pred),
                          'horas_con_lluvia': int((pasado['real'] == 'Si').sum())})
    auditoria = pd.DataFrame(filas_aud)
    auditoria.to_csv(DATA / 'auditoria_24h.csv', index=False)

    # --- Historial: verificar predicciones pasadas con la lluvia real ---
    cols_hist = ['fecha_ejecucion', 'hora_objetivo', 'modelo', 'prediccion', 'valor_extra',
                 'tipo_valor_extra', 'temperatura', 'humedad', 'viento',
                 'lluvia_real_mm', 'real', 'acierto']
    hist = leer_csv(DATA / 'historial_predicciones.csv', cols_hist)
    hist['lluvia_real_mm'] = hist['lluvia_real_mm'].astype(float)
    reales = pasado.set_index('time')['precipitation']
    for i, fila in hist.iterrows():
        if pd.isna(fila['real']) and fila['hora_objetivo'] in reales.index:
            mm = float(reales[fila['hora_objetivo']])
            real = 'Si' if mm > 0 else 'No'
            hist.loc[i, ['lluvia_real_mm', 'real', 'acierto']] = [
                mm, real, 'Si' if fila['prediccion'] == real else 'No']

    # --- Predicción de la próxima hora (si ya existe, no se copia otra vez) ---
    prox = futuro.iloc[0]
    ya = set(zip(hist['hora_objetivo'], hist['modelo']))
    nuevas = []
    for nombre, (fn, tipo) in modelos.items():
        if (hora_objetivo, nombre) in ya:
            continue
        pred, extra = fn(prox)
        nuevas.append({'fecha_ejecucion': fecha, 'hora_objetivo': hora_objetivo,
                       'modelo': nombre, 'prediccion': pred, 'valor_extra': extra,
                       'tipo_valor_extra': tipo,
                       'temperatura': prox['temperature_2m'],
                       'humedad': prox['relative_humidity_2m'],
                       'viento': prox['wind_speed_10m']})
    if nuevas:
        hist = pd.concat([hist, pd.DataFrame(nuevas)], ignore_index=True)
    hist = hist.sort_values(['hora_objetivo', 'modelo']).reset_index(drop=True)
    hist[cols_hist].to_csv(DATA / 'historial_predicciones.csv', index=False)

    # --- Estado para el dashboard ---
    efectividad_vivo = {}
    for nombre in modelos:
        v = hist[(hist['modelo'] == nombre) & hist['acierto'].notna()]
        aciertos = int((v['acierto'] == 'Si').sum())
        efectividad_vivo[nombre] = {
            'horas_verificadas': int(len(v)), 'aciertos': aciertos,
            'fallos': int(len(v)) - aciertos,
            'efectividad': round(aciertos / len(v) * 100, 1) if len(v) else None}

    pronostico = []
    for _, r in futuro.iterrows():
        item = {'hora': r['time'], 'temperatura': r['temperature_2m'],
                'humedad': r['relative_humidity_2m'], 'viento': r['wind_speed_10m'],
                'modelos': {}}
        for nombre, (fn, tipo) in modelos.items():
            pred, extra = fn(r)
            item['modelos'][nombre] = {'prediccion': pred, 'valor_extra': extra,
                                       'tipo_valor_extra': tipo}
        pronostico.append(item)

    estado = {
        'sector': SECTOR, 'latitud': LAT, 'longitud': LON,
        'fecha_ejecucion': fecha,
        'ultima_hora_datos': ultima_hora,
        'hora_objetivo': hora_objetivo,
        'modelo_principal': MODELO_PRINCIPAL,
        'umbral_lineal_mm': UMBRAL_MM,
        'proxima_hora': pronostico[0]['modelos'],
        'pronostico_6h': pronostico,
        'efectividad_vivo': efectividad_vivo,
        'auditoria_24h': {f['modelo']: {k: f[k] for k in
                          ('VP', 'VN', 'FP', 'FN', 'horas', 'efectividad', 'horas_con_lluvia')}
                          for f in filas_aud},
    }
    ruta_estado.write_text(json.dumps(estado, ensure_ascii=False, indent=2), encoding='utf-8')

    principal = estado['proxima_hora'][MODELO_PRINCIPAL]
    print(f'{MODELO_PRINCIPAL}: ¿llueve a las {hora_objetivo[-5:]}? {principal["prediccion"]} '
          f'({principal["valor_extra"]}% de probabilidad)')
    print(auditoria[['modelo', 'efectividad', 'VP', 'VN', 'FP', 'FN']].to_string(index=False))


if __name__ == '__main__':
    main()
