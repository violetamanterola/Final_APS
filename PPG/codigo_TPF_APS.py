# -*- coding: utf-8 -*-
"""
Created on Mon Jun 29 11:44:53 2026

@author: viole
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from scipy.signal import butter, sosfiltfilt, welch, find_peaks
from IPython.display import display

CARPETA_DATOS = Path(".")

FS = 500

SUJETOS = [1, 3, 5, 7, 10]

CONDICIONES = {
    "sentado": "sit",
    "caminando": "walk",
    "corriendo": "run"
}

PPG_COL = "pleth_1" #elijo un canal de ppg, si tengo tiempo debería probar otrosss

# secciono en ventanas, con solapamiento 50%
VENTANA_S = 10
PASO_S = 5

F_LOW = 0.75
F_HIGH = 5.0

# una vez filtrada achico aun mas el rango para q sea más fisiológico
FMIN_HR = 0.75
FMAX_HR = 3.5

#%%
def cargar_csv(nombre_archivo):
    return pd.read_csv(CARPETA_DATOS / nombre_archivo)


def limpiar_senal(x):
    s = pd.Series(x.astype(float))
    s = s.replace([np.inf, -np.inf], np.nan)
    s = s.interpolate(limit_direction="both")
    return s.to_numpy()


def filtro_pasabanda(x, fs, f_low=0.75, f_high=5.0, orden=4):
    x = limpiar_senal(x)
    x = x - np.mean(x)

    sos = butter(
        orden,
        [f_low / (fs / 2), f_high / (fs / 2)],
        btype="bandpass",
        output="sos"
    )

    return sosfiltfilt(sos, x)


def crear_ventanas(n_muestras, fs, ventana_s, paso_s):
    ventana = int(ventana_s * fs)
    paso = int(paso_s * fs)

    ventanas = []

    for inicio in range(0, n_muestras - ventana + 1, paso):
        fin = inicio + ventana
        centro = (inicio + fin) / (2 * fs)
        ventanas.append((inicio, fin, centro))

    return ventanas


def normalizar(x):
    x = np.asarray(x)
    return (x - np.mean(x)) / np.std(x)

#%% para obtener HR desde la col peaks, no tengo necesariamente q filtrarla
def estimar_hr_ecg_desde_peaks(peaks, fs, ventanas):
    peaks = np.asarray(peaks)
    indices_picos = np.flatnonzero(peaks > 0) # estan marcadas con un 1 =>

    hr_ecg = []

    for inicio, fin, centro in ventanas:
        idx = indices_picos[(indices_picos >= inicio) & (indices_picos < fin)]

        if len(idx) >= 2:
            tiempos_picos = idx / fs
            rr = np.diff(tiempos_picos)
            # descarto intervalos muy cortos q no serian fisiologicos
            rr = rr[(rr > 0.3) & (rr < 2.0)]

            if len(rr) > 0:
                hr = 60 / np.median(rr)
            else:
                hr = np.nan
        else:
            hr = np.nan

        hr_ecg.append(hr)

    return np.array(hr_ecg)

#%%
def estimar_hr_ppg_simple(ppg_filtrada, fs, ventanas, fmin=0.75, fmax=3.5):
    tiempos = []
    hr_ppg = []

    for inicio, fin, centro in ventanas:
        segmento = ppg_filtrada[inicio:fin]
        segmento = segmento - np.mean(segmento)

        freqs, psd = welch(segmento,fs=fs,nperseg=len(segmento),nfft=4 * len(segmento))
        # me quedo con las freceucnias q me interesan
        mascara = (freqs >= fmin) & (freqs <= fmax)

        freqs_validas = freqs[mascara]
        psd_valida = psd[mascara]

        f_pico = freqs_validas[np.argmax(psd_valida)]
        # paso a valor de ritmo cardíaco (HR)
        hr = f_pico * 60
        
        # guardo tiempo central y el valor de HR ppg
        tiempos.append(centro)
        hr_ppg.append(hr)

    return np.array(tiempos), np.array(hr_ppg)

#%%
def estimar_hr_ppg_tracking(
    ppg_filtrada,
    fs,
    ventanas,
    fmin=0.75,
    fmax=3.5,
    salto_max_bpm=25,
):
    tiempos = []
    hr_ppg = []
    hr_anterior = None
    # defino un min de potencia para no cosiderar cualquier pico chico
    umbral_potencia_min = 0.05  # 5% del max de la PSD
    
    # recorro ventanas
    for inicio, fin, centro in ventanas:
        segmento = ppg_filtrada[inicio:fin]
        segmento = segmento - np.mean(segmento)

        freqs, psd = welch(segmento,fs=fs, nperseg=len(segmento), nfft=4 * len(segmento))
        # me quedo con las freceucnias q me interesan
        mascara = (freqs >= fmin) & (freqs <= fmax)

        freqs_validas = freqs[mascara]
        psd_valida = psd[mascara]

        # para entonces no tomar picos insignificantes
        umbral_potencia = umbral_potencia_min * np.max(psd_valida)
        
        # busco picos dentro de la estimacion espec de potencia
        idx_picos, _ = find_peaks(psd_valida, height=umbral_potencia)
        idx_pico_max = np.argmax(psd_valida)

        if len(idx_picos) == 0:
            idx_picos = np.array([idx_pico_max]) #si no encuentro un pico sup, me quedo con el maximo
        else:
            idx_picos = np.unique(np.append(idx_picos, idx_pico_max))

        # paso de a valores de ritmo cardiaco
        freqs_candidatas = freqs_validas[idx_picos] #Hz
        psd_candidatas = psd_valida[idx_picos] # potencia de cada pcio
        hr_candidatas = freqs_candidatas * 60

        if hr_anterior is None: #osea q estoy en la primer ventana 
            idx_elegido = np.argmax(psd_candidatas) #elijo el q tenga mayor potencai de ahí

        else:
            diferencias = np.abs(hr_candidatas - hr_anterior)
            # si la diferencia es menor al salto max permitido (q elegí 25 bpm)
            candidatos_cercanos = diferencias <= salto_max_bpm
            # si exsisten candidatos selecciono dentro de esos el q mayor potencia tenga
            if np.any(candidatos_cercanos):
                idx_cercanos = np.where(candidatos_cercanos)[0]
                idx_elegido = idx_cercanos[np.argmax(psd_candidatas[idx_cercanos])]
            else:
                idx_elegido = np.argmin(diferencias)

        hr = hr_candidatas[idx_elegido]
        
        # como se repite para cada ventana voy guardando
        hr_anterior = hr
        tiempos.append(centro)
        hr_ppg.append(hr)

    return np.array(tiempos), np.array(hr_ppg)

#%% para comparar los resultados utilizo metricas de error
def calcular_metricas(hr_ecg, hr_ppg):
    hr_ecg = np.asarray(hr_ecg)
    hr_ppg = np.asarray(hr_ppg)

    mascara = ~np.isnan(hr_ecg) & ~np.isnan(hr_ppg)

    error = hr_ppg[mascara] - hr_ecg[mascara]
    error_abs = np.abs(error)

    return {
        "MAE [bpm]": np.mean(error_abs),
        "RMSE [bpm]": np.sqrt(np.mean(error**2)),
        "Error máximo [bpm]": np.max(error_abs),
        "Ventanas error > 10 bpm [%]": 100 * np.mean(error_abs > 10)
    }

#%% calculo la energía acelerómetro
def calcular_energia_acelerometro(df, ventanas):
    ax = df["a_x"].to_numpy(float)
    ay = df["a_y"].to_numpy(float)
    az = df["a_z"].to_numpy(float)

    acc_mag = np.sqrt(ax**2 + ay**2 + az**2)

    energia = []

    for inicio, fin, centro in ventanas:
        segmento = acc_mag[inicio:fin]
        segmento = segmento - np.mean(segmento)
        energia.append(np.mean(segmento**2))

    return np.array(energia)

#%% funcion para q procese tdoso los sujetos pero estime con METODO SIMPLE
def procesar_registro_simple(sujeto, condicion, codigo_condicion):
    archivo = f"s{sujeto}_{codigo_condicion}.csv"
    path = CARPETA_DATOS / archivo

    if not path.exists():
        print(f"No se encontró {archivo}")
        return None, None

    df = cargar_csv(archivo)

    n = len(df)
    t = np.arange(n) / FS

    ppg_cruda = df[PPG_COL].to_numpy(float)
    ppg_filtrada = filtro_pasabanda(ppg_cruda, FS, F_LOW, F_HIGH)

    ventanas = crear_ventanas(n, FS, VENTANA_S, PASO_S)

    tiempos, hr_ppg = estimar_hr_ppg_simple(
        ppg_filtrada,
        FS,
        ventanas,
        FMIN_HR,
        FMAX_HR
    )

    hr_ecg = estimar_hr_ecg_desde_peaks(
        df["peaks"].to_numpy(),
        FS,
        ventanas
    )
    energia_acc = calcular_energia_acelerometro(df, ventanas)

    resultados = pd.DataFrame({
        "sujeto": sujeto,
        "condicion": condicion,
        "tiempo_s": tiempos,
        "hr_ecg_bpm": hr_ecg,
        "hr_ppg_bpm": hr_ppg,
        "energia_acc": energia_acc
    }).dropna()

    metricas = calcular_metricas(
        resultados["hr_ecg_bpm"],
        resultados["hr_ppg_bpm"]
    )

    resumen = {
        "Sujeto": sujeto,
        "Condición": condicion,
        **metricas,
        "Energía media acelerómetro": resultados["energia_acc"].mean()
    }

    datos = {
        "df": df,
        "t": t,
        "ppg_cruda": ppg_cruda,
        "ppg_filtrada": ppg_filtrada,
        "ventanas": ventanas,
        "resultados": resultados
    }

    return datos, resumen
#%% proceso datos
datos_simple = {}
resumenes_simple = []

for sujeto in SUJETOS:
    for condicion, codigo in CONDICIONES.items():
        print(f"Procesando sujeto {sujeto} - {condicion}")

        datos, resumen = procesar_registro_simple(
            sujeto,
            condicion,
            codigo
        )

        if datos is not None:
            datos_simple[(sujeto, condicion)] = datos
            resumenes_simple.append(resumen)

df_resumen_simple = pd.DataFrame(resumenes_simple)
# display(tabla_condicion)
print(df_resumen_simple.to_string(index=False))
#%% PPG cruda vs filtrada MODO REPRESENTATIVO SUJETO (lo puedo cambiar)
def graficar_ppg_cruda_filtrada(sujeto=10, condicion="caminando", inicio=60, duracion_s=10):
    datos = datos_simple[(sujeto, condicion)]

    t = datos["t"]
    ppg_cruda = datos["ppg_cruda"]
    ppg_filtrada = datos["ppg_filtrada"]

    i0 = int(inicio * FS)
    i1 = int((inicio + duracion_s) * FS)

    plt.figure(figsize=(12, 4))
    plt.plot(
        t[i0:i1],
        normalizar(ppg_cruda[i0:i1]),
        label="PPG cruda normalizada",
        alpha=0.7
    )
    plt.plot(
        t[i0:i1],
        normalizar(ppg_filtrada[i0:i1]),
        label="PPG filtrada normalizada"
    )

    plt.title(f"PPG cruda vs filtrada - sujeto {sujeto} {condicion}")
    plt.xlabel("Tiempo [s]")
    plt.ylabel("Amplitud normalizada")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()

graficar_ppg_cruda_filtrada(10, "sentado", inicio=60, duracion_s=10)
graficar_ppg_cruda_filtrada(10, "caminando", inicio=60, duracion_s=10)
graficar_ppg_cruda_filtrada(10, "corriendo", inicio=60, duracion_s=10)

#%% PSD de la señal PPG cruda y filtrada para ver el funcionamiento del filtro

def graficar_psd_ppg_cruda_filtrada(sujeto=10, condicion="sentado", fmax_plot=50):
    datos = datos_simple[(sujeto, condicion)]

    ppg_cruda = datos["ppg_cruda"]
    ppg_filtrada = datos["ppg_filtrada"]

    # quito media para calcular PSD
    ppg_cruda = ppg_cruda - np.mean(ppg_cruda)
    ppg_filtrada = ppg_filtrada - np.mean(ppg_filtrada)

    freqs_cruda, psd_cruda = welch(
        ppg_cruda,
        fs=FS,
        nperseg=10 * FS,
        nfft=4 * 10 * FS
    )

    freqs_filtrada, psd_filtrada = welch(
        ppg_filtrada,
        fs=FS,
        nperseg=10 * FS,
        nfft=4 * 10 * FS
    )

    # paso a dB y normalizo respecto del máximo de la cruda
    psd_cruda_db = 10 * np.log10(psd_cruda / np.max(psd_cruda))
    psd_filtrada_db = 10 * np.log10(psd_filtrada / np.max(psd_cruda))

    mascara_cruda = freqs_cruda <= fmax_plot
    mascara_filtrada = freqs_filtrada <= fmax_plot

    plt.figure(figsize=(10, 4))

    plt.plot(
        freqs_cruda[mascara_cruda],
        psd_cruda_db[mascara_cruda],
        label="PPG cruda"
    )

    plt.plot(
        freqs_filtrada[mascara_filtrada],
        psd_filtrada_db[mascara_filtrada],
        label="PPG filtrada"
    )

    plt.axvline(
        F_LOW,
        linestyle="--",
        label=f"f corte inferior = {F_LOW} Hz"
    )

    plt.axvline(
        F_HIGH,
        linestyle="--",
        label=f"f corte superior = {F_HIGH} Hz"
    )

    plt.title(f"PSD de PPG cruda y filtrada - sujeto {sujeto} {condicion}")
    plt.xlabel("Frecuencia [Hz]")
    plt.ylabel("PSD [dB]")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()


graficar_psd_ppg_cruda_filtrada(10, "sentado")
#%% grafico curvas de ritmo cardíaco para comparar visualemte
def graficar_hr_simple(sujeto=10, condicion="caminando"):
    datos = datos_simple[(sujeto, condicion)]
    resultados = datos["resultados"]

    # calculo MAE para tener una idea cuando veo el grafico
    mae = np.mean(np.abs(resultados["hr_ppg_bpm"] - resultados["hr_ecg_bpm"]))

    plt.figure(figsize=(12, 4))

    plt.plot(
        resultados["tiempo_s"],
        resultados["hr_ecg_bpm"],
        label="HR referencia ECG"
    )

    plt.plot(
        resultados["tiempo_s"],
        resultados["hr_ppg_bpm"],
        label="HR estimada PPG"
    )

    plt.title(f"Frecuencia cardíaca - sujeto {sujeto} {condicion} | MAE = {mae:.2f} bpm")
    plt.xlabel("Tiempo [s]")
    plt.ylabel("Frecuencia cardíaca [bpm]")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()
    
graficar_hr_simple(10, "sentado")
graficar_hr_simple(10, "caminando")
graficar_hr_simple(10, "corriendo")
#%%
tabla_sujeto_condicion = df_resumen_simple[
    [
        "Sujeto",
        "Condición",
        "MAE [bpm]",
        "RMSE [bpm]",
        "Error máximo [bpm]",
    ]
].round(2)

# display(tabla_sujeto_condicion) # para verlo en jupyter xq aca no lo veo bien
print(tabla_sujeto_condicion.to_string(index=False))
# lo paso a excel
# tabla_sujeto_condicion.to_csv("tabla_sujeto_condicion.csv",index=False)

#%% agrupo y pongo el promedio de las condiciones
tabla_condicion = df_resumen_simple.groupby("Condición").agg({
    "MAE [bpm]": "mean",
    "RMSE [bpm]": "mean",
    "Error máximo [bpm]": "mean",
    "Ventanas error > 10 bpm [%]": "mean"
}).reset_index()

tabla_condicion = tabla_condicion.round(2)

# display(tabla_condicion) #para ver en jupyter
print(tabla_condicion.to_string(index=False))
# lo paso a excel
# tabla_condicion.to_csv("tabla_condicion_simple.csv",index=False)

#%% grafico en barras la cantidad de energia de movimiento en cada condicion para q sea mas facil
#agrupo las filas x condicon y calculo energia promedio
energia_condicion = df_resumen_simple.groupby("Condición")["Energía media acelerómetro"].mean().reset_index()

# lo redondeo aprox .3
energia_condicion = energia_condicion.round(3)

display(energia_condicion)

plt.figure(figsize=(7, 4))
plt.bar(energia_condicion["Condición"],energia_condicion["Energía media acelerómetro"],color='teal')

plt.title("Energía media del acelerómetro por condición")
plt.xlabel("Condición")
plt.ylabel("Energía media acelerométrica [$g^2$]")
plt.grid(True, axis="y", alpha=0.3)
plt.tight_layout()
plt.show()

#%% PSD especifico de ventana para ver los errores de estimacion
def graficar_psd_ventana(ppg_filtrada, centro, hr_ref, hr_estim, etiqueta_estim):
    # le paso el metodo con el q estimo asi me sirve para metodo tracking tmb y el centro 
    inicio = centro - VENTANA_S / 2
    fin = centro + VENTANA_S / 2

    i0 = int(inicio * FS)
    i1 = int(fin * FS)

    segmento = ppg_filtrada[i0:i1]
    # Saco la media para que la componente DC no domine el espectro
    segmento = segmento - np.mean(segmento)
    # tengo q volver a calcular la psd de la ventana en especifio
    freqs, psd = welch(segmento,fs=FS, nperseg=len(segmento),nfft=4 * len(segmento))

    mascara = (freqs >= FMIN_HR) & (freqs <= FMAX_HR)
    freqs_bpm = freqs[mascara] * 60
    psd_valida = psd[mascara]
    psd_norm = psd_valida / np.max(psd_valida)

    # calculo el error abs de estimacion
    error = abs(hr_estim - hr_ref)

    plt.figure(figsize=(10, 4))
    plt.plot(freqs_bpm, psd_norm, label="PSD PPG")

    # ploteo las dos estimaciones 
    plt.axvline(
        hr_ref,
        linestyle=":",
        color="red",
        label=f"HR referencia ECG = {hr_ref:.1f} bpm"
    )

    plt.axvline(
        hr_estim,
        linestyle="--",
        color="violet",
        alpha=0.5, # lo hago mas tenue xq dps cuando la estimacion coinccide no la veo
        label=f"{etiqueta_estim} = {hr_estim:.1f} bpm"
    )

    plt.title(f"t = {centro:.1f} s | error = {error:.1f} bpm")
    plt.xlabel("Frecuencia [bpm]")
    plt.ylabel("PSD normalizada")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()
    
#%% caso ventana con mala estimacion 
# esto lo saco de la curva de ritmo cardiaco y veo donde hay un pico q este muy alek¿jado de la curva de ecg
# y veo en donde esta ubicado el centro
# sujeto 10, caminando, t=120s
datos = datos_simple[(10, "caminando")]
resultados = datos["resultados"]

centro = 120

idx = np.argmin(np.abs(resultados["tiempo_s"] - centro))

fila_mala_est = resultados.iloc[idx]

graficar_psd_ventana(
    ppg_filtrada=datos["ppg_filtrada"],
    centro=120,
    hr_ref=fila_mala_est ["hr_ecg_bpm"],
    hr_estim=fila_mala_est ["hr_ppg_bpm"],
    etiqueta_estim="Pico elegido PPG"
)
print(fila_mala_est ) #chequeo q este tomando el tiempo 120s q ke dije
#%% ejemplo ventana con buena estimacion: sujeto 10, sentado, t=380 s
datos = datos_simple[(10, "sentado")]
resultados = datos["resultados"]

centro = 380

idx = np.argmin(np.abs(resultados["tiempo_s"] - centro))

fila_buena_est = resultados.iloc[idx]

graficar_psd_ventana(
    ppg_filtrada=datos["ppg_filtrada"],
    centro=380,
    hr_ref=fila_buena_est["hr_ecg_bpm"],
    hr_estim=fila_buena_est["hr_ppg_bpm"],
    etiqueta_estim="Pico elegido PPG"
)

#%% funcion para procesar todos los sujetos asi comparo SIMPLE vs tracking
# si hago esto dejeraria de ser necexsaria la simple sola creo
def procesar_registro_simple_y_tracking(sujeto, condicion, codigo_condicion):
    archivo = f"s{sujeto}_{codigo_condicion}.csv"
    path = CARPETA_DATOS / archivo

    if not path.exists():
        print(f"No se encontró {archivo}")
        return None, None

    df = cargar_csv(archivo)

    n = len(df)
    t = np.arange(n) / FS

    ppg_cruda = df[PPG_COL].to_numpy(float)
    ppg_filtrada = filtro_pasabanda(ppg_cruda, FS, F_LOW, F_HIGH)

    ventanas = crear_ventanas(n, FS, VENTANA_S, PASO_S)

    # metodo simple
    tiempos, hr_simple = estimar_hr_ppg_simple(
        ppg_filtrada,
        FS,
        ventanas,
        FMIN_HR,
        FMAX_HR
    )

    # metodo tracking
    _, hr_tracking = estimar_hr_ppg_tracking(
        ppg_filtrada,
        FS,
        ventanas,
        FMIN_HR,
        FMAX_HR
    )

    # referencia ECG
    hr_ecg = estimar_hr_ecg_desde_peaks(
        df["peaks"].to_numpy(),
        FS,
        ventanas
    )
    resultados = pd.DataFrame({
    "sujeto": sujeto,
    "condicion": condicion,
    "tiempo_s": tiempos,
    "hr_ecg_bpm": hr_ecg,
    "hr_simple_bpm": hr_simple,
    "hr_tracking_bpm": hr_tracking
    }).dropna()
    metricas_simple = calcular_metricas(resultados["hr_ecg_bpm"], resultados["hr_simple_bpm"])
    metricas_tracking = calcular_metricas(resultados["hr_ecg_bpm"],resultados["hr_tracking_bpm"])
    
    ventanas10_simple = metricas_simple["Ventanas error > 10 bpm [%]"]
    ventanas10_tracking = metricas_tracking["Ventanas error > 10 bpm [%]"]

    mejora_ventanas10 = ventanas10_simple - ventanas10_tracking

    mae_simple = metricas_simple["MAE [bpm]"]
    mae_tracking = metricas_tracking["MAE [bpm]"]

    rmse_simple = metricas_simple["RMSE [bpm]"]
    rmse_tracking = metricas_tracking["RMSE [bpm]"]

    # para caunttifixar mejoras calculo porcentajes => multimplixo *100
    mejora_mae = 100 * (mae_simple - mae_tracking) / mae_simple
    mejora_rmse = 100 * (rmse_simple - rmse_tracking) / rmse_simple

    resumen = {
        "Sujeto": sujeto,
        "Condición": condicion,

        "MAE simple [bpm]": metricas_simple["MAE [bpm]"],
        "MAE tracking [bpm]": metricas_tracking["MAE [bpm]"],
        "Error máximo simple [bpm]": metricas_simple["Error máximo [bpm]"],
        "Ventanas >10 simple [%]": metricas_simple["Ventanas error > 10 bpm [%]"],
        "Mejora MAE [%]": mejora_mae,

        "RMSE simple [bpm]": metricas_simple["RMSE [bpm]"],
        "RMSE tracking [bpm]": metricas_tracking["RMSE [bpm]"],
        "Error máximo tracking [bpm]": metricas_tracking["Error máximo [bpm]"],
        "Ventanas >10 tracking [%]": metricas_tracking["Ventanas error > 10 bpm [%]"],

        "Mejora RMSE [%]": mejora_rmse,
        "Mejora ventanas >10 [p.p.]": mejora_ventanas10,
    }

    datos = {
        "df": df,
        "t": t,
        "ppg_cruda": ppg_cruda,
        "ppg_filtrada": ppg_filtrada,
        "ventanas": ventanas,
        "resultados": resultados
    }

    return datos, resumen

#%% proceso datos comparando simple vs tracking

datos_comparacion = {}
resumenes_comparacion = []

for sujeto in SUJETOS:
    for condicion, codigo in CONDICIONES.items():
        print(f"Procesando sujeto {sujeto} - {condicion}")

        datos, resumen = procesar_registro_simple_y_tracking(
            sujeto,
            condicion,
            codigo
        )

        if datos is not None:
            datos_comparacion[(sujeto, condicion)] = datos
            resumenes_comparacion.append(resumen)

df_comparacion_tracking = pd.DataFrame(resumenes_comparacion)

display(df_comparacion_tracking.round(2))
# lo paso a excel
# df_comparacion_tracking.round(2).to_csv("comparacion_simple_vs_tracking.csv",index=False)

#%% comapracion curvas de HR simple vs tracking del sujeto 10 caminando

datos = datos_comparacion[(10, "caminando")] #puedo cambiar sujeto y ocndiicon pongo solo uno a mdoo represetnativo
resultados = datos["resultados"]

plt.figure(figsize=(12, 4))

plt.plot(
    resultados["tiempo_s"],
    resultados["hr_ecg_bpm"],
    label="HR referencia ECG",
    linewidth=2
)

plt.plot(
    resultados["tiempo_s"],
    resultados["hr_simple_bpm"],
    label="HR PPG - pico dominante",
    alpha=0.8
)

plt.plot(
    resultados["tiempo_s"],
    resultados["hr_tracking_bpm"],
    label="HR PPG - seguimiento temporal",
    linewidth=2
)

plt.title("Método simple vs seguimiento temporal - sujeto 10 caminando")
plt.xlabel("Tiempo [s]")
plt.ylabel("Frecuencia cardíaca [bpm]")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()
#%% datos del sujeto 10 condicion cmainando ambos metodos
fila = df_comparacion_tracking[
    (df_comparacion_tracking["Sujeto"] == 10) &
    (df_comparacion_tracking["Condición"] == "caminando")
].iloc[0]

tabla_s10_caminando = pd.DataFrame({
    "Método": ["Pico dominante", "Seguimiento temporal"],
    "MAE [bpm]": [
        fila["MAE simple [bpm]"],
        fila["MAE tracking [bpm]"]
    ],
    "RMSE [bpm]": [
        fila["RMSE simple [bpm]"],
        fila["RMSE tracking [bpm]"]
    ],
    "Error máximo [bpm]": [
        fila["Error máximo simple [bpm]"],
        fila["Error máximo tracking [bpm]"]
    ],
    "Ventanas error > 10 bpm [%]": [
        fila["Ventanas >10 simple [%]"],
        fila["Ventanas >10 tracking [%]"]
    ]
})

tabla_s10_caminando = tabla_s10_caminando.round(2)
#%% mejoras promedio por condición

tabla_mejorias_condicion = df_comparacion_tracking.groupby("Condición").agg({
    "Mejora MAE [%]": "mean",
    "Mejora RMSE [%]": "mean",
    "Mejora ventanas >10 [p.p.]": "mean"
}).reset_index()

tabla_mejorias_condicion = tabla_mejorias_condicion.round(2)

display(tabla_mejorias_condicion)
# tabla_mejorias_condicion.to_csv("tabla_mejorias_condicion.csv",index=False)

#%% grafico para mostrar los picos R del ECG q es la referencia
def graficar_ecg_con_picos(sujeto=10, condicion="caminando", inicio=20, duracion_s=10):
    datos = datos_simple[(sujeto, condicion)]
    df = datos["df"]

    t = np.arange(len(df)) / FS
    ecg = df["ecg"].to_numpy(float)

    peaks = df["peaks"].to_numpy()

    idx_r = np.flatnonzero(peaks > 0) #xq estan marcados con 1 en la columna

    i0 = int(inicio * FS)
    i1 = int((inicio + duracion_s) * FS)
 

    idx_r_seg = idx_r[(idx_r >= i0) & (idx_r < i1)]
    ecg_seg = ecg[i0:i1]
    ecg_seg = (ecg_seg - np.mean(ecg_seg)) / np.std(ecg_seg)
    plt.figure(figsize=(12, 4))
    plt.plot(t[i0:i1], ecg_seg, label="ECG normalizado")
    plt.scatter(
        t[idx_r_seg],
        ecg_seg[idx_r_seg - i0],
        label="Picos R",
        zorder=3,
        color="red",
    )

    plt.title(f"Señal ECG con picos R marcados - sujeto {sujeto} {condicion}")
    plt.xlabel("Tiempo [s]")
    plt.ylabel("Amplitud ECG normalizada")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()

graficar_ecg_con_picos(10, "caminando", inicio=20, duracion_s=10)