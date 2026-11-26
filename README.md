# Predicción de diabetes con datos de encuestas de salud (HINTS 7)

Trabajo final del Máster en Inteligencia Artificial, Universidad Europea de Madrid.

Modelo de aprendizaje automático en Python que estima la probabilidad de que una persona declare tener diabetes a partir de sus hábitos de salud, sus comorbilidades y sus condiciones socioeconómicas, usando la encuesta HINTS 7.

## Datos

- **Fuente:** HINTS 7 (Health Information National Trends Survey), del Instituto Nacional del Cáncer de EE. UU. Los datos públicos se descargan en <https://hints.cancer.gov>.
- **Muestra válida:** 6,887 participantes, de los cuales 22.3% declara tener diabetes.
- **Variable objetivo:** diagnóstico de diabetes declarado por el participante.
- **Variables predictoras (30):** IMC, edad, sexo, origen hispano, actividad física, sedentarismo, consumo de frutas y verduras, sueño, tabaquismo, alcohol, salud mental (PHQ-4), aislamiento social, ingresos, educación, seguro médico, inseguridad alimentaria, hipertensión, cardiopatía, enfermedad pulmonar y depresión.

## Metodología

1. **Limpieza:** los códigos de respuesta no válida de HINTS se tratan como valores faltantes.
2. **Ingeniería de variables:** cálculo del IMC y su categoría, índice de sedentarismo, deuda de sueño, puntaje PHQ-4 y escalas socioeconómicas.
3. **División de datos:** 80% entrenamiento y 20% prueba, estratificada por diabetes.
4. **Imputación por mediana**, ajustada solo con el conjunto de entrenamiento para evitar fuga de datos.
5. **Desbalance de clases:** comparación de tres estrategias (sin balanceo, `class_weight` y SMOTE). Los modelos finales se entrenan con SMOTE aplicado solo al conjunto de entrenamiento.
6. **Modelos:** regresión logística, Random Forest, Gradient Boosting y XGBoost.
7. **Umbral de cribado:** selección del umbral que maximiza la sensibilidad con una especificidad mínima de 0.65.
8. **Calibración** de probabilidades (isotónica y sigmoide), evaluada con el puntaje de Brier.
9. **Interpretabilidad** con SHAP.
10. **Equidad:** AUC por subgrupos (sexo, edad, ingresos, seguro médico y origen hispano).

## Resultados

Métricas en el conjunto de prueba con umbral de 0.5:

| Modelo | AUC | Sensibilidad | Especificidad | VPP | VPN |
|---|---|---|---|---|---|
| Regresión logística | 0.784 | 0.739 | 0.703 | 0.417 | 0.904 |
| Random Forest | 0.788 | 0.427 | 0.880 | 0.504 | 0.843 |
| Gradient Boosting | 0.779 | 0.336 | 0.917 | 0.536 | 0.828 |
| XGBoost | 0.775 | 0.658 | 0.720 | 0.402 | 0.880 |

Con el umbral de cribado de 0.40, XGBoost alcanza una sensibilidad de 0.782 y una especificidad de 0.654 (VPP 0.393, VPN 0.913).

Según SHAP, la **hipertensión** y la **edad** son las variables con mayor peso en las predicciones, seguidas por el consumo de alcohol, el IMC y el tabaquismo.

![Comparación de modelos](evaluacion_modelos.png)
![Umbral clínico](evaluacion_umbral_clinico.png)
![SHAP](shap_beeswarm.png)

## Limitaciones

- Los datos son autorreportados, por lo que pueden contener errores de memoria o de percepción.
- Es un estudio transversal: el modelo describe asociaciones, no causas.
- No se realizó validación externa con otra población.
- El modelo es un ejercicio académico y **no sustituye un diagnóstico médico**.

## Cómo ejecutarlo

1. Descarga los datos públicos de HINTS 7 desde <https://hints.cancer.gov> y guarda el archivo como `hints7_public.xlsx` en la misma carpeta que `TFM.py`.
2. Instala las dependencias:

   ```bash
   pip install -r requirements.txt
   ```

3. Ejecuta el script:

   ```bash
   python TFM.py
   ```

El script imprime las métricas y genera las gráficas en la misma carpeta.

## Contenido del repositorio

| Archivo | Descripción |
|---|---|
| `TFM.py` | Código completo: limpieza, modelado, evaluación e interpretabilidad |
| `requirements.txt` | Librerías necesarias |
| `*.png` | Gráficas generadas por el script (análisis exploratorio, evaluación, calibración, SHAP y equidad) |

## Autor

**Jorge Aceves Navarro** · Ingeniero en Computación · [GitHub](https://github.com/JorgeAN139)
