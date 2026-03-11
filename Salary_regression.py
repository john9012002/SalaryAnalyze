import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.inspection import permutation_importance
import warnings
warnings.filterwarnings('ignore')

# ═══════════════════════════════════════════════════════════════
# 1. LOAD & PREPROCESS
# ═══════════════════════════════════════════════════════════════
df = pd.read_csv('salary_data.csv')
df.columns = ['MaNV','ThanhPho','PhongBan','ChucVu','GioiTinh','Tuoi','KinhNghiem','HocVan','Luong']

print("="*65)
print("  DỰ ĐOÁN MỨC LƯƠNG – SALARY REGRESSION PIPELINE")
print("="*65)
print(f"Dữ liệu: {len(df):,} nhân viên | {df['PhongBan'].nunique()} phòng ban")
print(f"Lương: min={df['Luong'].min():.1f} | mean={df['Luong'].mean():.1f} | max={df['Luong'].max():.1f} (triệu VND)")

# Encoding
hocvan_map = {'Trung cap':1,'Cao dang':2,'Dai hoc':3,'Thac si':4,'Tien si':5}
df['HocVan_num'] = df['HocVan'].map(hocvan_map)

le_city   = LabelEncoder(); df['ThanhPho_enc']  = le_city.fit_transform(df['ThanhPho'])
le_dept   = LabelEncoder(); df['PhongBan_enc']  = le_dept.fit_transform(df['PhongBan'])
le_pos    = LabelEncoder(); df['ChucVu_enc']    = le_pos.fit_transform(df['ChucVu'])
le_gender = LabelEncoder(); df['GioiTinh_enc']  = le_gender.fit_transform(df['GioiTinh'])

# Features & Target
FEATURES = ['Tuoi','KinhNghiem','HocVan_num','PhongBan_enc','ThanhPho_enc','ChucVu_enc','GioiTinh_enc']
FEAT_LABELS = ['Tuổi','Kinh Nghiệm','Học Vấn','Phòng Ban','Thành Phố','Chức Vụ','Giới Tính']

X = df[FEATURES].values
y = df['Luong'].values

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)

# ═══════════════════════════════════════════════════════════════
# 2. DEFINE MODELS
# ═══════════════════════════════════════════════════════════════
# Note: XGBoost / LightGBM not available offline → use sklearn equivalents
# GradientBoostingRegressor ≈ XGBoost behaviour
# HistGradientBoostingRegressor ≈ LightGBM behaviour (histogram-based, fast)

models = {
    'Linear Regression'       : (LinearRegression(),          True),
    'Ridge (α=10)'            : (Ridge(alpha=10),             True),
    'Lasso (α=0.5)'           : (Lasso(alpha=0.5),            True),
    'Random Forest'           : (RandomForestRegressor(n_estimators=300, max_depth=None,
                                                        min_samples_leaf=2, random_state=42), False),
    'Gradient Boosting\n(≈XGBoost)': (GradientBoostingRegressor(n_estimators=300, learning_rate=0.05,
                                                                  max_depth=5, subsample=0.8,
                                                                  random_state=42),              False),
    'HistGradient\n(≈LightGBM)': (HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05,
                                                                   max_depth=6, random_state=42), False),
}

# ═══════════════════════════════════════════════════════════════
# 3. TRAIN & EVALUATE
# ═══════════════════════════════════════════════════════════════
results = {}
kf = KFold(n_splits=5, shuffle=True, random_state=42)

print(f"\n{'Mô hình':<30} {'MAE':>8} {'RMSE':>8} {'R²':>8} {'CV R²':>10}")
print("-"*65)

for name, (model, needs_scale) in models.items():
    Xtr = X_train_s if needs_scale else X_train
    Xte = X_test_s  if needs_scale else X_test
    Xall = scaler.transform(X) if needs_scale else X

    model.fit(Xtr, y_train)
    y_pred = model.predict(Xte)

    mae  = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2   = r2_score(y_test, y_pred)
    cv_r2 = cross_val_score(model, Xall, y, cv=kf, scoring='r2').mean()

    results[name] = {'model': model, 'y_pred': y_pred,
                     'mae': mae, 'rmse': rmse, 'r2': r2, 'cv_r2': cv_r2,
                     'needs_scale': needs_scale}

    label = name.replace('\n',' ')
    print(f"{label:<30} {mae:>8.2f} {rmse:>8.2f} {r2:>8.4f} {cv_r2:>10.4f}")

best_name = max(results, key=lambda k: results[k]['r2'])
best = results[best_name]
print(f"\n✓ Best model: {best_name.replace(chr(10),' ')}  |  R²={best['r2']:.4f}  |  MAE={best['mae']:.2f}M  |  RMSE={best['rmse']:.2f}M")

# ═══════════════════════════════════════════════════════════════
# 4. VISUALIZATIONS  (3×3 dashboard)
# ═══════════════════════════════════════════════════════════════
fig = plt.figure(figsize=(22, 20))
fig.patch.set_facecolor('#F8F9FA')
gs  = gridspec.GridSpec(3, 3, figure=fig, hspace=0.42, wspace=0.35)

BLUE   = '#1565C0'; TEAL  = '#00796B'; ORANGE = '#E65100'
RED    = '#C62828'; GREEN = '#2E7D32'; PURPLE = '#6A1B9A'
GREY   = '#546E7A'

model_colors = {
    'Linear Regression'            : TEAL,
    'Ridge (α=10)'                 : BLUE,
    'Lasso (α=0.5)'                : PURPLE,
    'Random Forest'                : ORANGE,
    'Gradient Boosting\n(≈XGBoost)': RED,
    'HistGradient\n(≈LightGBM)'    : GREEN,
}

def fmt_ax(ax, title, xlabel='', ylabel=''):
    ax.set_facecolor('#FFFFFF')
    ax.set_title(title, fontsize=11, fontweight='bold', pad=8, color='#212121')
    if xlabel: ax.set_xlabel(xlabel, fontsize=9, color='#424242')
    if ylabel: ax.set_ylabel(ylabel, fontsize=9, color='#424242')
    ax.tick_params(labelsize=8, colors='#424242')
    for spine in ax.spines.values(): spine.set_color('#E0E0E0')
    ax.grid(True, linestyle='--', alpha=0.4, color='#BDBDBD')

# ── A. Model Comparison: R² bar ─────────────────────────────────
ax0 = fig.add_subplot(gs[0, 0])
names_short = [n.replace('\n',' ') for n in results]
r2s   = [results[n]['r2']   for n in results]
cv_r2s= [results[n]['cv_r2']for n in results]
x = np.arange(len(names_short)); w = 0.38
bars_a = ax0.bar(x-w/2, r2s,    w, color=[model_colors[n] for n in results], alpha=0.85, label='Test R²')
bars_b = ax0.bar(x+w/2, cv_r2s, w, color=[model_colors[n] for n in results], alpha=0.45, label='CV R²', hatch='//')
for b, v in zip(bars_a, r2s):   ax0.text(b.get_x()+b.get_width()/2, v+0.005, f'{v:.3f}', ha='center', fontsize=7, fontweight='bold')
ax0.set_xticks(x)
ax0.set_xticklabels(names_short, fontsize=7, rotation=20, ha='right')
ax0.set_ylim(0, 1.0)
fmt_ax(ax0, 'R² Score – So Sánh Mô Hình', ylabel='R²')
ax0.legend(fontsize=8)

# ── B. Model Comparison: MAE & RMSE ─────────────────────────────
ax1 = fig.add_subplot(gs[0, 1])
maes  = [results[n]['mae']  for n in results]
rmses = [results[n]['rmse'] for n in results]
ax1.plot(names_short, maes,  'o-', color=BLUE,   linewidth=2, markersize=7, label='MAE')
ax1.plot(names_short, rmses, 's--',color=ORANGE, linewidth=2, markersize=7, label='RMSE')
for i,(m,r) in enumerate(zip(maes,rmses)):
    ax1.annotate(f'{m:.1f}', (i,m), textcoords='offset points', xytext=(0,6), ha='center', fontsize=7, color=BLUE)
    ax1.annotate(f'{r:.1f}', (i,r), textcoords='offset points', xytext=(0,-12),ha='center', fontsize=7, color=ORANGE)
ax1.set_xticks(range(len(names_short)))
ax1.set_xticklabels(names_short, fontsize=7, rotation=20, ha='right')
fmt_ax(ax1, 'MAE & RMSE (triệu VND)', ylabel='Triệu VND')
ax1.legend(fontsize=8)

# ── C. Actual vs Predicted – Best model ─────────────────────────
ax2 = fig.add_subplot(gs[0, 2])
y_pred_best = best['y_pred']
mn, mx = min(y_test.min(), y_pred_best.min()), max(y_test.max(), y_pred_best.max())
ax2.scatter(y_test, y_pred_best, alpha=0.4, s=18, color=model_colors[best_name], edgecolors='none')
ax2.plot([mn,mx],[mn,mx], 'r--', linewidth=2, label='Perfect Fit')
ax2.set_xlabel('Thực Tế (triệu VND)', fontsize=9)
ax2.set_ylabel('Dự Đoán (triệu VND)', fontsize=9)
fmt_ax(ax2, f'Thực Tế vs Dự Đoán\n({best_name.replace(chr(10)," ")})')
ax2.text(0.05,0.92,f'R²={best["r2"]:.3f}\nMAE={best["mae"]:.2f}M', transform=ax2.transAxes,
         fontsize=9, bbox=dict(boxstyle='round',facecolor='white',alpha=0.8))
ax2.legend(fontsize=8)

# ── D. Residual Distribution – Best model ───────────────────────
ax3 = fig.add_subplot(gs[1, 0])
residuals = y_test - y_pred_best
ax3.hist(residuals, bins=35, color=model_colors[best_name], edgecolor='white', alpha=0.8)
ax3.axvline(0, color='red', linewidth=2, linestyle='--')
ax3.axvline(residuals.mean(), color=ORANGE, linewidth=1.5, linestyle=':',
            label=f'Mean={residuals.mean():.2f}')
fmt_ax(ax3, 'Phân Phối Phần Dư (Residuals)', 'Sai Số (triệu VND)', 'Tần Số')
ax3.legend(fontsize=8)

# ── E. Residuals vs Predicted ────────────────────────────────────
ax4 = fig.add_subplot(gs[1, 1])
ax4.scatter(y_pred_best, residuals, alpha=0.35, s=16, color=TEAL)
ax4.axhline(0, color='red', linewidth=2, linestyle='--')
ax4.axhline(residuals.std(), color=ORANGE, linestyle=':', linewidth=1.2)
ax4.axhline(-residuals.std(), color=ORANGE, linestyle=':', linewidth=1.2, label=f'±1σ={residuals.std():.1f}M')
fmt_ax(ax4, 'Phần Dư vs Giá Trị Dự Đoán', 'Dự Đoán (triệu)', 'Phần Dư (triệu)')
ax4.legend(fontsize=8)

# ── F. Feature Importance – RF ──────────────────────────────────
ax5 = fig.add_subplot(gs[1, 2])
rf_model = results['Random Forest']['model']
fi = rf_model.feature_importances_
idx = np.argsort(fi)
cmap_vals = plt.cm.YlOrRd(np.linspace(0.3, 0.9, len(FEAT_LABELS)))
ax5.barh(range(len(FEAT_LABELS)), fi[idx], color=cmap_vals[idx], edgecolor='white')
ax5.set_yticks(range(len(FEAT_LABELS)))
ax5.set_yticklabels([FEAT_LABELS[i] for i in idx], fontsize=9)
for i, v in enumerate(fi[idx]):
    ax5.text(v+0.001, i, f'{v:.3f}', va='center', fontsize=8)
fmt_ax(ax5, 'Độ Quan Trọng Đặc Trưng\n(Random Forest)', 'Importance')
ax5.grid(axis='x', linestyle='--', alpha=0.4)

# ── G. Lương theo Chức Vụ – Actual vs RF Predicted ──────────────
ax6 = fig.add_subplot(gs[2, 0])
df_test = df.iloc[X_test.shape[0]*-1:].copy() if False else df.copy()
# Use full dataset predictions
rf_full_pred = rf_model.predict(X)
df['RF_Pred'] = rf_full_pred
chucvu_actual = df.groupby('ChucVu')['Luong'].mean().sort_values()
chucvu_pred   = df.groupby('ChucVu')['RF_Pred'].mean()[chucvu_actual.index]
x_cv = np.arange(len(chucvu_actual)); w2=0.38
ax6.bar(x_cv-w2/2, chucvu_actual.values, w2, color=BLUE,   alpha=0.8, label='Thực Tế')
ax6.bar(x_cv+w2/2, chucvu_pred.values,   w2, color=ORANGE, alpha=0.8, label='RF Dự Đoán')
ax6.set_xticks(x_cv)
ax6.set_xticklabels(chucvu_actual.index, rotation=20, ha='right', fontsize=8)
fmt_ax(ax6, 'Lương TB Theo Chức Vụ\n(Thực Tế vs Dự Đoán)', ylabel='Triệu VND')
ax6.legend(fontsize=8)

# ── H. Learning Curve – R² by Training Size ─────────────────────
ax7 = fig.add_subplot(gs[2, 1])
train_sizes = np.linspace(0.1, 1.0, 10)
train_r2s, val_r2s = [], []
for frac in train_sizes:
    n = max(50, int(frac * len(X_train)))
    Xi, yi = X_train[:n], y_train[:n]
    m = RandomForestRegressor(n_estimators=100, random_state=42)
    m.fit(Xi, yi)
    train_r2s.append(r2_score(yi, m.predict(Xi)))
    val_r2s.append(r2_score(y_test, m.predict(X_test)))
ax7.plot(train_sizes*100, train_r2s, 'o-', color=BLUE,  linewidth=2, label='Train R²')
ax7.plot(train_sizes*100, val_r2s,   's--',color=ORANGE,linewidth=2, label='Test R²')
ax7.fill_between(train_sizes*100, train_r2s, val_r2s, alpha=0.1, color=GREY)
fmt_ax(ax7, 'Learning Curve (Random Forest)', '% Dữ Liệu Huấn Luyện', 'R²')
ax7.legend(fontsize=8)
ax7.set_ylim(0, 1.05)

# ── I. Salary Distribution by Department ─────────────────────────
ax8 = fig.add_subplot(gs[2, 2])
dept_means = df.groupby('PhongBan')['Luong'].agg(['mean','std']).sort_values('mean')
colors_dept = plt.cm.Set2(np.linspace(0,1,len(dept_means)))
bars_dept = ax8.barh(dept_means.index, dept_means['mean'],
                     xerr=dept_means['std'], color=colors_dept,
                     edgecolor='white', capsize=4, error_kw={'elinewidth':1.2,'ecolor':'#555'})
for bar, val in zip(bars_dept, dept_means['mean']):
    ax8.text(val+0.5, bar.get_y()+bar.get_height()/2, f'{val:.1f}M',
             va='center', fontsize=8, fontweight='bold')
fmt_ax(ax8, 'Lương TB ± Std Theo Phòng Ban', 'Lương (triệu VND)')
ax8.set_xlim(0, dept_means['mean'].max()*1.3)

# ── Title ────────────────────────────────────────────────────────
fig.suptitle('SALARY REGRESSION – Dự Đoán Mức Lương Nhân Viên',
             fontsize=16, fontweight='bold', y=1.005, color='#1A237E')

plt.savefig('salary_regression.png', dpi=150,
            bbox_inches='tight', facecolor=fig.get_facecolor())
print("\n✓ Đã lưu: salary_regression.png")

# ═══════════════════════════════════════════════════════════════
# 5. EXPORT CSV với dự đoán từ best model
# ═══════════════════════════════════════════════════════════════
best_model_obj = best['model']
Xall = scaler.transform(X) if best['needs_scale'] else X
df['Luong_DuDoan'] = best_model_obj.predict(Xall).round(2)
df['Sai_So']       = (df['Luong'] - df['Luong_DuDoan']).round(2)
df['Sai_So_Pct']   = ((df['Sai_So'].abs() / df['Luong']) * 100).round(1)

out = df[['MaNV','ThanhPho','PhongBan','ChucVu','GioiTinh',
          'Tuoi','KinhNghiem','HocVan','Luong','Luong_DuDoan','Sai_So','Sai_So_Pct']]
out.to_csv('salary_regression.csv', index=False, encoding='utf-8-sig')
print("✓ Đã lưu: salary_regression.csv")

print("\n" + "="*65)
print("  TỔNG KẾT CUỐI CÙNG")
print("="*65)
for n, r in results.items():
    label = n.replace('\n',' ')
    star = " ← BEST" if n == best_name else ""
    print(f"  {label:<32}  R²={r['r2']:.4f}  MAE={r['mae']:.2f}M  RMSE={r['rmse']:.2f}M{star}")