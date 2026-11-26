import warnings
warnings.filterwarnings('ignore')

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve, brier_score_loss
from sklearn.impute import SimpleImputer
from sklearn.calibration import CalibratedClassifierCV, calibration_curve

from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier
import shap

plt.style.use('seaborn-v0_8-whitegrid')
RANDOM_STATE = 42
OUT = './'


# ═══════════════════════════════════════════════════════════════════════════════
# 1. CARGA Y LIMPIEZA
# ═══════════════════════════════════════════════════════════════════════════════

df_raw = pd.read_excel("hints7_public.xlsx", engine="openpyxl")

# Códigos negativos HINTS → respuestas no válidas, se tratan como NaN
# -1/-7: inaplicable (skip pattern) | -4/-5: inválido | -6: no imputable | -9: no responde
CODES = [-1, -4, -5, -6, -7, -9]

def c(s):
    return s.replace(CODES, np.nan)

df = df_raw.copy()

# Variable objetivo: 1=diabetes, 2=no diabetes → registros sin respuesta excluidos
df['diabetes'] = c(df['MedConditions_Diabetes']).map({1: 1, 2: 0})
df = df[df['diabetes'].notna()].copy()

print(f"Muestra válida: {len(df):,} | Diabetes: {df['diabetes'].mean():.1%}")


# ═══════════════════════════════════════════════════════════════════════════════
# 2. FEATURE ENGINEERING
# ═══════════════════════════════════════════════════════════════════════════════

# IMC: altura en pies+pulgadas y peso en libras → métrico
altura_m  = (c(df['Height_Feet']) * 12 + c(df['Height_Inches'])) * 0.0254
peso_kg   = c(df['Weight']) * 0.453592
df['IMC'] = (peso_kg / (altura_m ** 2)).clip(10, 70)

# Categoría OMS: 0=bajo peso | 1=normal | 2=sobrepeso | 3=obesidad I | 4=obesidad II+
df['IMC_cat'] = pd.cut(
    df['IMC'], bins=[0, 18.5, 25, 30, 35, 100], labels=[0, 1, 2, 3, 4]
).astype(float)

df['edad']       = c(df['Age'])
df['sexo_mujer'] = c(df['BirthSex']).map({1: 0, 2: 1})
# Hisp_Cat: 10=no hispano | 21-25=subtipos hispanos
df['hispano']    = c(df['Hisp_Cat']).apply(
    lambda x: 0 if x == 10 else (1 if pd.notna(x) and x > 10 else np.nan)
)

# smokeStat: 1=diario | 2=algunos días | 3=ex/nunca
df['fumador'] = c(df['smokeStat']).map({1: 1, 2: 1, 3: 0})

df['ejercicio_dias']    = c(df['TimesModerateExercise'])
df['ejercicio_min_sem'] = c(df['WeeklyMinutesModerateExercise'])
df['fuerza_dias']       = c(df['TimesStrengthTraining'])
df['horas_sentado']     = c(df['AverageTimeSitting'])
df['sedentarismo']      = df['horas_sentado'] + np.clip(7 - df['ejercicio_dias'], 0, 7)

df['frutas']   = c(df['Fruit2'])
df['verduras'] = c(df['Vegetables2'])

df['sueno_sem']  = c(df['SleepWeekdayHr'])
df['sueno_fin']  = c(df['SleepWeekendHr2'])
df['deuda_suen'] = (df['sueno_fin'] - df['sueno_sem']).clip(-5, 5)

df['alcohol_sem'] = c(df['AvgDrinksPerWeek'])
# DrinksOneOccasion: 1=nunca | ≥2=binge
df['binge'] = c(df['DrinksOneOccasion']).map({1: 0, 2: 1, 3: 1, 4: 1, 5: 1})
# No bebedores recibieron skip pattern → binge=0
df.loc[c(df['DrinkDaysPerMonth']) == 0, 'binge'] = 0

# PHQ-4: escala invertida en HINTS (1=casi siempre → 4=nunca) → (5-valor) para alto=malestar
for col in ['LittleInterest', 'Hopeless', 'Nervous', 'Worrying']:
    df[col + '_i'] = 5 - c(df[col])
df['PHQ4'] = df[['LittleInterest_i', 'Hopeless_i', 'Nervous_i', 'Worrying_i']].sum(axis=1, min_count=4)

# FeelLeftOut / FeelIsolated: misma inversión → rango 0-8
df['aislam'] = (6 - c(df['FeelLeftOut'])) + (6 - c(df['FeelIsolated']))

# SDOH: CutSkipMeals2, LackTransportation2, DiffPayMedBills escala invertida
df['inseg_alim'] = 6 - c(df['CutSkipMeals2'])
df['sin_transp'] = 6 - c(df['LackTransportation2'])
df['dif_pagar']  = 6 - c(df['DiffPayMedBills'])
df['ingresos']   = c(df['IncomeRanges'])   # 1=<$10k → 9=>$200k
df['educacion']  = c(df['Education'])      # 1=<8 años → 7=posgrado
df['seguro']     = c(df['HealthInsurance2']).map({1: 1, 2: 0})

df['hta']      = c(df['MedConditions_HighBP']).map({1: 1, 2: 0})
df['cardio']   = c(df['MedConditions_HeartCondition']).map({1: 1, 2: 0})
df['pulmones'] = c(df['MedConditions_LungDisease']).map({1: 1, 2: 0})
df['depresion']= c(df['MedConditions_Depression']).map({1: 1, 2: 0})

FEATS = [
    'IMC', 'IMC_cat', 'edad', 'sexo_mujer', 'hispano',
    'ejercicio_dias', 'ejercicio_min_sem', 'fuerza_dias',
    'horas_sentado', 'sedentarismo',
    'frutas', 'verduras',
    'sueno_sem', 'sueno_fin', 'deuda_suen',
    'fumador', 'alcohol_sem', 'binge',
    'PHQ4', 'aislam',
    'ingresos', 'educacion', 'seguro',
    'inseg_alim', 'sin_transp', 'dif_pagar',
    'hta', 'cardio', 'pulmones', 'depresion',
]

NOMBRES = [
    'IMC', 'Categoría IMC', 'Edad', 'Sexo (mujer)', 'Hispano/Latino',
    'Ejercicio (días/sem)', 'Ejercicio (min/sem)', 'Fuerza (días/sem)',
    'Horas sentado/día', 'Índice sedentarismo',
    'Consumo frutas', 'Consumo verduras',
    'Sueño (días sem)', 'Sueño (fin semana)', 'Deuda de sueño',
    'Fumador activo', 'Alcohol (unid/sem)', 'Binge drinking',
    'Score PHQ-4', 'Aislamiento social',
    'Ingresos del hogar', 'Nivel educativo', 'Seguro médico',
    'Inseg. alimentaria', 'Sin transporte', 'Dificultad pagar',
    'Hipertensión', 'Cardiopatía', 'Enf. pulmonar', 'Depresión dx',
]

df_ml = df[FEATS + ['diabetes']].copy()
print(f"Features: {len(FEATS)} | Shape: {df_ml.shape}")


# ═══════════════════════════════════════════════════════════════════════════════
# 3. EDA
# ═══════════════════════════════════════════════════════════════════════════════

AZUL, ROJO, VERDE = '#1565C0', '#C62828', '#2E7D32'

fig, axes = plt.subplots(2, 3, figsize=(16, 10))
fig.suptitle(
    f'HINTS 7 — Hábitos de salud declarados vs Diabetes  '
    f'(n={len(df_ml):,} | Prevalencia: {df_ml["diabetes"].mean():.1%})',
    fontsize=13, y=1.01
)

ax = axes[0, 0]
conteos = df_ml['diabetes'].value_counts().sort_index()
ax.bar(['Sin diabetes', 'Con diabetes'], conteos.values,
       color=[AZUL, ROJO], alpha=0.85, edgecolor='white', width=0.5)
for i, v in enumerate(conteos.values):
    ax.text(i, v + 60, f'{v:,}\n({v/len(df_ml)*100:.1f}%)',
            ha='center', fontsize=11, fontweight='bold')
ax.set_title('Variable objetivo'); ax.set_ylabel('Participantes')
ax.set_ylim(0, conteos.max() * 1.18)

ax = axes[0, 1]
for val, lbl, col in zip([0, 1], ['Sin diabetes', 'Con diabetes'], [AZUL, ROJO]):
    ax.hist(df_ml[df_ml.diabetes == val]['IMC'].dropna(),
            bins=35, alpha=0.6, label=lbl, color=col, density=True)
ax.axvline(25, color='orange', ls='--', lw=1.5, label='Sobrepeso (25)')
ax.axvline(30, color='red',    ls='--', lw=1.5, label='Obesidad (30)')
ax.set_title('IMC por grupo'); ax.set_xlabel('IMC (kg/m²)')
ax.legend(fontsize=8)

ax = axes[0, 2]
pct_ej = df_ml.groupby('ejercicio_dias')['diabetes'].mean() * 100
pct_ej.plot(kind='bar', ax=ax, color=AZUL, alpha=0.85, edgecolor='white')
ax.axhline(df_ml.diabetes.mean() * 100, color='red', ls='--', lw=1.5, label='Media global')
ax.set_title('% Diabetes por días de ejercicio/semana')
ax.set_xlabel('Días/semana'); ax.set_ylabel('%')
ax.legend(fontsize=8); ax.tick_params(axis='x', rotation=0)

ax = axes[1, 0]
for val, lbl, col in zip([0, 1], ['Sin diabetes', 'Con diabetes'], [AZUL, ROJO]):
    ax.hist(df_ml[df_ml.diabetes == val]['PHQ4'].dropna(),
            bins=13, alpha=0.6, label=lbl, color=col, density=True)
ax.set_title('Score PHQ-4 (Salud Mental)')
ax.set_xlabel('PHQ-4 (0=óptimo → 12=máximo malestar)')
ax.legend(fontsize=8)

ax = axes[1, 1]
combos = {'Hipertensión': 'hta', 'Depresión': 'depresion', 'Cardiopatía': 'cardio'}
x = np.arange(2); w = 0.25
for i, (nom, var) in enumerate(combos.items()):
    pct = df_ml.groupby(var)['diabetes'].mean() * 100
    ax.bar(x + i*w, [pct.get(0, 0), pct.get(1, 0)], w,
           label=nom, alpha=0.85, color=[AZUL, ROJO, VERDE][i])
ax.set_xticks(x + w); ax.set_xticklabels(['Sin comorbilidad', 'Con comorbilidad'])
ax.set_ylabel('% con diabetes'); ax.set_title('Diabetes según comorbilidades')
ax.legend(fontsize=8)

ax = axes[1, 2]
ing_lbl = {1:'<$10k',2:'$10-15k',3:'$15-20k',4:'$20-35k',
           5:'$35-50k',6:'$50-75k',7:'$75-100k',8:'$100-200k',9:'>$200k'}
pct_ing = df_ml.groupby('ingresos')['diabetes'].mean() * 100
pct_ing.index = [ing_lbl.get(i, i) for i in pct_ing.index]
pct_ing.plot(kind='bar', ax=ax, color=VERDE, alpha=0.85, edgecolor='white')
ax.axhline(df_ml.diabetes.mean() * 100, color='red', ls='--', lw=1.5)
ax.set_title('% Diabetes por nivel de ingresos')
ax.set_xlabel('Ingreso anual'); ax.set_ylabel('%')
ax.tick_params(axis='x', rotation=45)

plt.tight_layout()
plt.savefig(OUT + 'eda_panel_principal.png', dpi=150, bbox_inches='tight')
plt.show()

fig, ax = plt.subplots(figsize=(13, 11))
cvars  = ['diabetes','IMC','edad','ejercicio_dias','horas_sentado',
          'frutas','verduras','sueno_sem','fumador','alcohol_sem',
          'PHQ4','aislam','ingresos','educacion','hta','depresion']
cnames = ['Diabetes','IMC','Edad','Ejercicio días','H. sentado',
          'Frutas','Verduras','Sueño sem','Fumador','Alcohol/sem',
          'PHQ-4','Aislamiento','Ingresos','Educación','Hipertensión','Depresión']
cm_corr = df_ml[cvars].corr()
cm_corr.index = cm_corr.columns = cnames
sns.heatmap(cm_corr, mask=np.triu(np.ones_like(cm_corr, dtype=bool)),
            annot=True, fmt='.2f', cmap='RdBu_r', center=0, ax=ax,
            vmin=-0.6, vmax=0.6, cbar_kws={'label': 'Correlación de Pearson'})
ax.set_title('Matriz de correlación — HINTS 7', fontsize=12)
plt.tight_layout()
plt.savefig(OUT + 'eda_correlacion.png', dpi=150, bbox_inches='tight')
plt.show()


# ═══════════════════════════════════════════════════════════════════════════════
# 4. PREPROCESAMIENTO
# ═══════════════════════════════════════════════════════════════════════════════

X = df_ml[FEATS].copy()
y = df_ml['diabetes'].copy()

# División 80/20 estratificada: preserva proporción de diabetes en ambos conjuntos
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
)

# Imputación por mediana: fit solo en train para evitar data leakage
imputer     = SimpleImputer(strategy='median')
X_train_imp = pd.DataFrame(imputer.fit_transform(X_train), columns=FEATS)
X_test_imp  = pd.DataFrame(imputer.transform(X_test),      columns=FEATS)

print(f"Train: {len(X_train):,} | Test: {len(X_test):,} | "
      f"Prevalencia train: {y_train.mean():.1%}")

# ── Comparación de estrategias de balanceo ────────────────────────────────────
# Criterio de selección: mayor sensibilidad con especificidad ≥ 0.65
# En cribado, un FN (diabético no detectado) tiene mayor coste que un FP

rf_tmp = RandomForestClassifier(n_estimators=100, max_depth=10,
                                 random_state=RANDOM_STATE, n_jobs=-1)

# A) Sin balanceo
rf_tmp.fit(X_train_imp, y_train)
prob_a = rf_tmp.predict_proba(X_test_imp)[:, 1]
pred_a = (prob_a >= 0.5).astype(int)
tn_a, fp_a, fn_a, tp_a = confusion_matrix(y_test, pred_a).ravel()

# B) class_weight='balanced'
rf_cw = RandomForestClassifier(n_estimators=100, max_depth=10,
                                class_weight='balanced',
                                random_state=RANDOM_STATE, n_jobs=-1)
rf_cw.fit(X_train_imp, y_train)
prob_b = rf_cw.predict_proba(X_test_imp)[:, 1]
pred_b = (prob_b >= 0.5).astype(int)
tn_b, fp_b, fn_b, tp_b = confusion_matrix(y_test, pred_b).ravel()

# C) SMOTE (solo en train)
smote = SMOTE(random_state=RANDOM_STATE, k_neighbors=5)
X_train_bal, y_train_bal = smote.fit_resample(X_train_imp, y_train)
X_train_bal = pd.DataFrame(X_train_bal, columns=FEATS)
rf_sm = RandomForestClassifier(n_estimators=100, max_depth=10,
                                random_state=RANDOM_STATE, n_jobs=-1)
rf_sm.fit(X_train_bal, y_train_bal)
prob_c = rf_sm.predict_proba(X_test_imp)[:, 1]
pred_c = (prob_c >= 0.5).astype(int)
tn_c, fp_c, fn_c, tp_c = confusion_matrix(y_test, pred_c).ravel()

resumen_bal = pd.DataFrame({
    'Estrategia':    ['Sin balanceo', 'class_weight', 'SMOTE'],
    'AUC':           [round(roc_auc_score(y_test, p), 3) for p in [prob_a, prob_b, prob_c]],
    'Sensibilidad':  [round(tp/(tp+fn), 3) for tp, fn in [(tp_a,fn_a),(tp_b,fn_b),(tp_c,fn_c)]],
    'Especificidad': [round(tn/(tn+fp), 3) for tn, fp in [(tn_a,fp_a),(tn_b,fp_b),(tn_c,fp_c)]],
    'VPP':           [round(tp/(tp+fp), 3) if (tp+fp)>0 else 0
                      for tp, fp in [(tp_a,fp_a),(tp_b,fp_b),(tp_c,fp_c)]],
})
print("\nComparación de estrategias de balanceo:")
print(resumen_bal.to_string(index=False))

fig, ax = plt.subplots(figsize=(10, 5))
x = np.arange(3); w = 0.2
for i, (met, col) in enumerate(zip(
    ['AUC', 'Sensibilidad', 'Especificidad', 'VPP'],
    [AZUL, ROJO, VERDE, '#FF8F00']
)):
    ax.bar(x + i*w, resumen_bal[met], w, label=met, color=col, alpha=0.85, edgecolor='white')
ax.set_xticks(x + 1.5*w); ax.set_xticklabels(['Sin balanceo', 'class_weight', 'SMOTE'])
ax.axhline(0.65, color='gray', ls=':', lw=1.5, label='Mín. especificidad (0.65)')
ax.set_ylim(0, 1.05); ax.set_ylabel('Valor')
ax.set_title('Comparación de estrategias de balanceo — RF (HINTS 7)', fontsize=12)
ax.legend(fontsize=9, loc='lower right')
plt.tight_layout()
plt.savefig(OUT + 'comparacion_balanceo.png', dpi=150, bbox_inches='tight')
plt.show()

mejor_bal = resumen_bal.loc[resumen_bal['Especificidad'] >= 0.65, 'Sensibilidad'].idxmax()
print(f"Estrategia seleccionada: {resumen_bal.loc[mejor_bal, 'Estrategia']} "
      f"(Sens={resumen_bal.loc[mejor_bal,'Sensibilidad']:.3f} | "
      f"Espe={resumen_bal.loc[mejor_bal,'Especificidad']:.3f})")

# Escalado para Regresión Logística (RF/GB/XGB no lo necesitan)
scaler     = StandardScaler()
X_train_sc = scaler.fit_transform(X_train_bal)
X_test_sc  = scaler.transform(X_test_imp)


# ═══════════════════════════════════════════════════════════════════════════════
# 5. ENTRENAMIENTO
# ═══════════════════════════════════════════════════════════════════════════════

print("\nEntrenando modelos...")

lr = LogisticRegression(C=0.1, max_iter=2000, random_state=RANDOM_STATE)
lr.fit(X_train_sc, y_train_bal)

rf = RandomForestClassifier(
    n_estimators=300, max_depth=12, min_samples_leaf=10,
    class_weight='balanced', random_state=RANDOM_STATE, n_jobs=-1
)
rf.fit(X_train_bal, y_train_bal)

gb = GradientBoostingClassifier(
    n_estimators=300, max_depth=4, learning_rate=0.05,
    subsample=0.8, random_state=RANDOM_STATE
)
gb.fit(X_train_bal, y_train_bal)

neg = (y_train == 0).sum(); pos = (y_train == 1).sum()
xgb = XGBClassifier(
    n_estimators=400, max_depth=5, learning_rate=0.03,
    subsample=0.8, colsample_bytree=0.8,
    scale_pos_weight=neg / pos,
    random_state=RANDOM_STATE, eval_metric='logloss', verbosity=0
)
xgb.fit(X_train_bal, y_train_bal)

print("Modelos entrenados: Logística | Random Forest | Gradient Boosting | XGBoost")


# ═══════════════════════════════════════════════════════════════════════════════
# 6. EVALUACIÓN, UMBRAL CLÍNICO Y CALIBRACIÓN
# ═══════════════════════════════════════════════════════════════════════════════

def evaluar(nombre, modelo, X_eval, y_eval, threshold=0.5):
    y_prob = modelo.predict_proba(X_eval)[:, 1]
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_eval, y_pred).ravel()
    auc  = roc_auc_score(y_eval, y_prob)
    sens = tp / (tp + fn)
    espe = tn / (tn + fp)
    vpp  = tp / (tp + fp) if (tp + fp) > 0 else 0
    vpn  = tn / (tn + fn) if (tn + fn) > 0 else 0
    print(f"  {nombre:<28} AUC={auc:.3f}  Sens={sens:.3f}  Espe={espe:.3f}  "
          f"VPP={vpp:.3f}  VPN={vpn:.3f}")
    return dict(nombre=nombre, auc=auc, sens=sens, espe=espe,
                vpp=vpp, vpn=vpn, y_prob=y_prob, threshold=threshold)

print("\nMétricas en test (umbral 0.5):")
resultados = [
    evaluar("Regresión Logística", lr,  X_test_sc,  y_test),
    evaluar("Random Forest",       rf,  X_test_imp, y_test),
    evaluar("Gradient Boosting",   gb,  X_test_imp, y_test),
    evaluar("XGBoost",             xgb, X_test_imp, y_test),
]

# ── Umbral clínico ────────────────────────────────────────────────────────────
# Criterio: maximizar sensibilidad con especificidad ≥ 0.65 sobre XGBoost
ESPE_MIN = 0.65

y_prob_xgb = xgb.predict_proba(X_test_imp)[:, 1]
fpr_v, tpr_v, umbrales = roc_curve(y_test, y_prob_xgb)
espe_v     = 1 - fpr_v
mask_crit  = espe_v >= ESPE_MIN

if mask_crit.any():
    idx_opt    = np.argmax(tpr_v[mask_crit])
    umbral_opt = umbrales[mask_crit][idx_opt]
    sens_opt   = tpr_v[mask_crit][idx_opt]
    espe_opt   = espe_v[mask_crit][idx_opt]
else:
    idx_y      = np.argmax(tpr_v - fpr_v)
    umbral_opt = umbrales[idx_y]
    sens_opt   = tpr_v[idx_y]
    espe_opt   = espe_v[idx_y]

print(f"\nUmbral clínico (Espe≥{ESPE_MIN}): {umbral_opt:.3f}  "
      f"→  Sens={sens_opt:.3f}  Espe={espe_opt:.3f}")

res_opt = evaluar("XGBoost (umbral clínico)", xgb, X_test_imp, y_test,
                  threshold=umbral_opt)

# Gráfico: curvas ROC + umbral clínico + tabla comparativa
paleta = ['#1565C0', '#2E7D32', '#BF360C', '#6A1B9A']
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle('Evaluación y selección de umbral clínico — HINTS 7', fontsize=13)

ax = axes[0]
for res, col in zip(resultados, paleta):
    fpr_r, tpr_r, _ = roc_curve(y_test, res['y_prob'])
    ax.plot(fpr_r, tpr_r, color=col, lw=2,
            label=f"{res['nombre']} (AUC={res['auc']:.3f})")
ax.plot([1 - espe_opt], [sens_opt], 'r*', ms=14,
        label=f'Umbral cribado ({umbral_opt:.2f})  Sens={sens_opt:.2f}')
fpr_5 = 1 - espe_v[np.argmin(np.abs(umbrales - 0.5))]
tpr_5 = tpr_v[np.argmin(np.abs(umbrales - 0.5))]
ax.plot([fpr_5], [tpr_5], 'ko', ms=9, label='Umbral 0.5')
ax.plot([0, 1], [0, 1], 'k--', alpha=0.4)
ax.axvline(1 - ESPE_MIN, color='gray', ls=':', lw=1, alpha=0.7,
           label=f'Mín. especificidad ({ESPE_MIN})')
ax.set_xlabel('Falsos Positivos'); ax.set_ylabel('Sensibilidad')
ax.set_title('Curvas ROC + umbral clínico')
ax.legend(loc='lower right', fontsize=8); ax.grid(True, alpha=0.3)

ax = axes[1]; ax.axis('off')
res_05 = next(r for r in resultados if r['nombre'] == 'XGBoost')
filas_t = [
    ['XGBoost  (0.5)',
     f"{res_05['auc']:.3f}", f"{res_05['sens']:.3f}",
     f"{res_05['espe']:.3f}", f"{res_05['vpp']:.3f}", f"{res_05['vpn']:.3f}"],
    [f'XGBoost  ({umbral_opt:.2f})',
     f"{res_opt['auc']:.3f}", f"{res_opt['sens']:.3f}",
     f"{res_opt['espe']:.3f}", f"{res_opt['vpp']:.3f}", f"{res_opt['vpn']:.3f}"],
]
tbl = ax.table(cellText=filas_t, colLabels=['Modelo','AUC','Sensib.','Especif.','VPP','VPN'],
               cellLoc='center', loc='center')
tbl.auto_set_font_size(False); tbl.set_fontsize(10); tbl.scale(1.0, 2.4)
for j in range(6):
    tbl[0, j].set_facecolor('#1565C0')
    tbl[0, j].set_text_props(color='white', fontweight='bold')
tbl[2, 2].set_facecolor('#E8F5E9')
ax.set_title('Umbral 0.5 vs umbral clínico (XGBoost)', pad=20)
plt.tight_layout()
plt.savefig(OUT + 'evaluacion_umbral_clinico.png', dpi=150, bbox_inches='tight')
plt.show()

# Tabla global de modelos
fig, axes = plt.subplots(1, 2, figsize=(15, 6))
fig.suptitle('Comparación de modelos — HINTS 7', fontsize=13)
ax = axes[0]
for res, col in zip(resultados, paleta):
    fpr_r, tpr_r, _ = roc_curve(y_test, res['y_prob'])
    ax.plot(fpr_r, tpr_r, color=col, lw=2.5,
            label=f"{res['nombre']} (AUC={res['auc']:.3f})")
ax.plot([0,1],[0,1],'k--',alpha=0.4,label='Azar (0.50)')
ax.set_xlabel('Falsos Positivos'); ax.set_ylabel('Sensibilidad')
ax.set_title('Curvas ROC'); ax.legend(loc='lower right', fontsize=9)
ax.grid(True, alpha=0.3)
ax = axes[1]; ax.axis('off')
filas = [[r['nombre'],f"{r['auc']:.3f}",f"{r['sens']:.3f}",
          f"{r['espe']:.3f}",f"{r['vpp']:.3f}",f"{r['vpn']:.3f}"]
         for r in resultados]
tbl = ax.table(cellText=filas, colLabels=['Modelo','AUC','Sensib.','Especif.','VPP','VPN'],
               cellLoc='center', loc='center')
tbl.auto_set_font_size(False); tbl.set_fontsize(10); tbl.scale(1.1, 2.0)
for j in range(6):
    tbl[0,j].set_facecolor('#1565C0')
    tbl[0,j].set_text_props(color='white', fontweight='bold')
ax.set_title('Métricas en test (umbral 0.5)', pad=20)
plt.tight_layout()
plt.savefig(OUT + 'evaluacion_modelos.png', dpi=150, bbox_inches='tight')
plt.show()

# ── Calibración ───────────────────────────────────────────────────────────────
# cv=None: calibra sobre el modelo ya entrenado sin reentrenar
xgb_iso = CalibratedClassifierCV(xgb, method='isotonic', cv=None)
xgb_iso.fit(X_train_bal, y_train_bal)
xgb_sig = CalibratedClassifierCV(xgb, method='sigmoid', cv=None)
xgb_sig.fit(X_train_bal, y_train_bal)

probs_raw = xgb.predict_proba(X_test_imp)[:, 1]
probs_iso = xgb_iso.predict_proba(X_test_imp)[:, 1]
probs_sig = xgb_sig.predict_proba(X_test_imp)[:, 1]

brier_raw = brier_score_loss(y_test, probs_raw)
brier_iso = brier_score_loss(y_test, probs_iso)
brier_sig = brier_score_loss(y_test, probs_sig)

print(f"\nBrier Score — Sin calibrar: {brier_raw:.4f} | "
      f"Isotónica: {brier_iso:.4f} | Sigmoid: {brier_sig:.4f}")
print(f"(Referencia modelo nulo: {y_test.mean()*(1-y_test.mean()):.4f})")

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle('Calibración de probabilidades — XGBoost (HINTS 7)', fontsize=13)

ax = axes[0]
for probs, lbl, col, ls in [
    (probs_raw, f'Sin calibrar  (Brier={brier_raw:.4f})', ROJO,  '-'),
    (probs_iso, f'Isotónica     (Brier={brier_iso:.4f})', AZUL,  '-'),
    (probs_sig, f'Sigmoid/Platt (Brier={brier_sig:.4f})', VERDE, '--'),
]:
    prob_true, prob_pred = calibration_curve(y_test, probs, n_bins=10)
    ax.plot(prob_pred, prob_true, marker='o', lw=2, color=col, ls=ls, label=lbl)
ax.plot([0,1],[0,1],'k--',alpha=0.5,label='Calibración perfecta')
ax.set_xlabel('Probabilidad predicha'); ax.set_ylabel('Fracción de positivos reales')
ax.set_title('Reliability Diagram'); ax.legend(fontsize=9); ax.grid(True, alpha=0.3)

ax = axes[1]
for val, lbl, col in zip([0,1],['Sin diabetes','Con diabetes'],[AZUL,ROJO]):
    ax.hist(probs_iso[y_test.values == val], bins=25, alpha=0.6, color=col,
            label=lbl, density=True)
ax.axvline(umbral_opt, color='black', ls='--', lw=2,
           label=f'Umbral cribado ({umbral_opt:.2f})')
ax.set_xlabel('Probabilidad predicha (isotónica)')
ax.set_ylabel('Densidad'); ax.set_title('Distribución por grupo')
ax.legend(fontsize=9)
plt.tight_layout()
plt.savefig(OUT + 'calibracion_probabilidades.png', dpi=150, bbox_inches='tight')
plt.show()


# ═══════════════════════════════════════════════════════════════════════════════
# 7. INTERPRETABILIDAD
# ═══════════════════════════════════════════════════════════════════════════════

# Coeficientes Regresión Logística
coef_df = pd.DataFrame({'Variable': NOMBRES, 'Coef': lr.coef_[0]}).sort_values('Coef')
fig, ax = plt.subplots(figsize=(10, 10))
ax.barh(coef_df['Variable'], coef_df['Coef'],
        color=['#C62828' if v > 0 else '#1565C0' for v in coef_df['Coef']],
        alpha=0.85, edgecolor='white')
ax.axvline(0, color='black', lw=1)
ax.set_title('Coeficientes — Regresión Logística\nRojo=aumenta riesgo | Azul=reduce riesgo', fontsize=12)
ax.set_xlabel('Coeficiente (variables estandarizadas)')
ax.grid(True, axis='x', alpha=0.3)
plt.tight_layout()
plt.savefig(OUT + 'coeficientes_logistica.png', dpi=150, bbox_inches='tight')
plt.show()

# Importancia Random Forest (Gini)
imp_rf = pd.Series(rf.feature_importances_, index=NOMBRES).sort_values(ascending=True).tail(20)
fig, ax = plt.subplots(figsize=(10, 8))
imp_rf.plot(kind='barh', ax=ax, color=AZUL, alpha=0.85, edgecolor='white')
ax.set_title('Top 20 variables — Random Forest (Gini, HINTS 7)', fontsize=12)
ax.set_xlabel('Importancia media'); ax.grid(True, axis='x', alpha=0.3)
plt.tight_layout()
plt.savefig(OUT + 'importancia_rf.png', dpi=150, bbox_inches='tight')
plt.show()

# SHAP — XGBoost
print("\nCalculando SHAP values...")
explainer   = shap.TreeExplainer(xgb)
shap_values = explainer.shap_values(X_test_imp)
X_test_plot = X_test_imp.copy(); X_test_plot.columns = NOMBRES

fig, ax = plt.subplots(figsize=(10, 10))
plt.sca(ax)
shap.summary_plot(shap_values, X_test_plot, feature_names=NOMBRES,
                  show=False, plot_size=None, max_display=20)
ax.set_title('SHAP — XGBoost (HINTS 7)', fontsize=12)
ax.set_xlabel('Valor SHAP')
plt.tight_layout()
plt.savefig(OUT + 'shap_beeswarm.png', dpi=150, bbox_inches='tight')
plt.show()

fig, ax = plt.subplots(figsize=(9, 8))
plt.sca(ax)
shap.summary_plot(shap_values, X_test_plot, feature_names=NOMBRES,
                  plot_type='bar', show=False, plot_size=None, max_display=20)
ax.set_title('Importancia media |SHAP| — XGBoost (HINTS 7)', fontsize=12)
plt.tight_layout()
plt.savefig(OUT + 'shap_barplot.png', dpi=150, bbox_inches='tight')
plt.show()

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
shap.dependence_plot('IMC', shap_values, X_test_plot,
                     feature_names=NOMBRES, interaction_index='Edad',
                     ax=axes[0], show=False)
axes[0].set_title('IMC → Diabetes (coloreado por Edad)', fontsize=11)
axes[0].axhline(0, color='black', ls='--', alpha=0.4)
shap.dependence_plot('Hipertensión', shap_values, X_test_plot,
                     feature_names=NOMBRES, interaction_index='IMC',
                     ax=axes[1], show=False)
axes[1].set_title('Hipertensión → Diabetes (coloreado por IMC)', fontsize=11)
axes[1].axhline(0, color='black', ls='--', alpha=0.4)
plt.suptitle('SHAP Dependence Plots — HINTS 7', fontsize=13, y=1.02)
plt.tight_layout()
plt.savefig(OUT + 'shap_dependence.png', dpi=150, bbox_inches='tight')
plt.show()


# ═══════════════════════════════════════════════════════════════════════════════
# 8. ANÁLISIS DE DISPARIDADES
# ═══════════════════════════════════════════════════════════════════════════════

auc_global = roc_auc_score(y_test, y_prob_xgb)
ev = X_test_imp.copy()
ev['diabetes'] = y_test.values
ev['y_prob']   = y_prob_xgb

def auc_sub(mask, nombre):
    m = mask & ev['diabetes'].notna()
    if m.sum() < 30 or ev.loc[m, 'diabetes'].nunique() < 2:
        return None
    a = roc_auc_score(ev.loc[m, 'diabetes'], ev.loc[m, 'y_prob'])
    return dict(Subgrupo=nombre, N=int(m.sum()),
                Prevalencia=f"{ev.loc[m,'diabetes'].mean():.1%}",
                AUC=round(a, 3), Delta=round(a - auc_global, 3))

grupos = [
    auc_sub(ev['hispano'] == 0,    'No Hispano'),
    auc_sub(ev['hispano'] == 1,    'Hispano/Latino'),
    auc_sub(ev['sexo_mujer'] == 0, 'Hombre'),
    auc_sub(ev['sexo_mujer'] == 1, 'Mujer'),
    auc_sub(ev['seguro'] == 1,     'Con seguro médico'),
    auc_sub(ev['seguro'] == 0,     'Sin seguro médico'),
]
ev['age_g'] = pd.cut(ev['edad'], [17, 40, 60, 102], labels=['18-40', '41-60', '61+'])
grupos += [auc_sub(ev['age_g'] == g, f'Edad {g}') for g in ['18-40', '41-60', '61+']]
ev['ing_g'] = pd.cut(ev['ingresos'], [0, 3, 6, 9],
                      labels=['Bajo (<$20k)', 'Medio ($20-75k)', 'Alto (>$75k)'])
grupos += [auc_sub(ev['ing_g'] == g, f'Ingreso {g}')
           for g in ['Bajo (<$20k)', 'Medio ($20-75k)', 'Alto (>$75k)']]

disp = pd.DataFrame([g for g in grupos if g])
print("\nAUC por subgrupo:")
print(disp.to_string(index=False))

fig, ax = plt.subplots(figsize=(10, 7))
colores_bar = ['#C62828' if d < -0.05 else ('#FF8F00' if d < 0 else AZUL)
               for d in disp['Delta']]
bars = ax.barh(disp['Subgrupo'], disp['AUC'],
               color=colores_bar, alpha=0.85, edgecolor='white')
ax.axvline(auc_global, color='black', ls='--', lw=2,
           label=f'AUC Global = {auc_global:.3f}')
ax.axvline(auc_global - 0.05, color='red', ls=':', lw=1.5,
           label='Umbral sesgo (−0.05)')
for bar, val in zip(bars, disp['AUC']):
    ax.text(val + 0.003, bar.get_y() + bar.get_height()/2,
            f'{val:.3f}', va='center', fontsize=10)
ax.set_xlabel('AUC-ROC')
ax.set_title('Equidad del modelo — AUC por subgrupo\n'
             'Rojo = sesgo relevante (Δ < −0.05)', fontsize=12)
ax.legend(fontsize=9); ax.set_xlim(0.45, 1.0)
ax.grid(True, axis='x', alpha=0.3)
plt.tight_layout()
plt.savefig(OUT + 'disparidades_subgrupos.png', dpi=150, bbox_inches='tight')
plt.show()


# ═══════════════════════════════════════════════════════════════════════════════
# 9. RESUMEN
# ═══════════════════════════════════════════════════════════════════════════════

mejor = max(resultados, key=lambda x: x['auc'])
print(f"\nMejor modelo: {mejor['nombre']}  "
      f"AUC={mejor['auc']:.3f}  Sens={mejor['sens']:.3f}  "
      f"Espe={mejor['espe']:.3f}  VPP={mejor['vpp']:.3f}  VPN={mejor['vpn']:.3f}")

print("\nTodos los modelos:")
print(f"  {'Modelo':<28} {'AUC':>6} {'Sensib.':>8} {'Especif.':>9}")
print(f"  {'─'*55}")
for r in resultados:
    print(f"  {r['nombre']:<28} {r['auc']:>6.3f} {r['sens']:>8.3f} {r['espe']:>9.3f}")
