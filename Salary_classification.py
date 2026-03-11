"""
Phân loại nhóm lương (Salary Group Classification)
Sử dụng: Random Forest, Decision Tree, Logistic Regression
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (classification_report, confusion_matrix,
                             accuracy_score, ConfusionMatrixDisplay)
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────
# 1. ĐỌC & KHÁM PHÁ DỮ LIỆU
# ─────────────────────────────────────────────
df = pd.read_csv('salary_data.csv')
df.columns = ['Ho_Ten','Thanh_Pho','Phong_Ban','Chuc_Vu','Gioi_Tinh',
               'Tuoi','Kinh_Nghiem','Hoc_Van','Luong']

print("=" * 60)
print("THÔNG TIN DỮ LIỆU")
print("=" * 60)
print(f"Số bản ghi: {len(df)}")
print(f"Số cột: {len(df.columns)}")
print(f"\nMô tả lương (triệu VND):")
print(df['Luong'].describe().round(2))

# ─────────────────────────────────────────────
# 2. TẠO NHÃN NHÓM LƯƠNG
# ─────────────────────────────────────────────
# Phân 3 nhóm bằng quantile (Thấp / Trung bình / Cao)
q1 = df['Luong'].quantile(0.33)
q2 = df['Luong'].quantile(0.66)

def phan_loai(luong):
    if luong <= q1:
        return 'Thấp'
    elif luong <= q2:
        return 'Trung bình'
    else:
        return 'Cao'

df['Nhom_Luong'] = df['Luong'].apply(phan_loai)
print(f"\nNgưỡng phân nhóm:")
print(f"  Thấp   : ≤ {q1:.2f} triệu VND")
print(f"  Trung bình: {q1:.2f} – {q2:.2f} triệu VND")
print(f"  Cao    : > {q2:.2f} triệu VND")
print(f"\nPhân bố nhóm lương:")
print(df['Nhom_Luong'].value_counts())

# ─────────────────────────────────────────────
# 3. TIỀN XỬ LÝ
# ─────────────────────────────────────────────
le_dict = {}
cat_cols = ['Thanh_Pho','Phong_Ban','Chuc_Vu','Gioi_Tinh','Hoc_Van']
df_enc = df.copy()

for col in cat_cols:
    le = LabelEncoder()
    df_enc[col] = le.fit_transform(df[col])
    le_dict[col] = le

features = ['Thanh_Pho','Phong_Ban','Chuc_Vu','Gioi_Tinh','Tuoi','Kinh_Nghiem','Hoc_Van']
X = df_enc[features]
y = df_enc['Nhom_Luong']

le_y = LabelEncoder()
y_enc = le_y.fit_transform(y)

X_train, X_test, y_train, y_test = train_test_split(
    X, y_enc, test_size=0.2, random_state=42, stratify=y_enc)

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)

print(f"\nTập huấn luyện: {len(X_train)} mẫu")
print(f"Tập kiểm tra : {len(X_test)} mẫu")

# ─────────────────────────────────────────────
# 4. HUẤN LUYỆN MÔ HÌNH
# ─────────────────────────────────────────────
models = {
    'Random Forest':      RandomForestClassifier(n_estimators=100, random_state=42),
    'Decision Tree':      DecisionTreeClassifier(max_depth=8, random_state=42),
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42)
}

results = {}
print("\n" + "=" * 60)
print("KẾT QUẢ HUẤN LUYỆN")
print("=" * 60)

for name, model in models.items():
    if name == 'Logistic Regression':
        model.fit(X_train_s, y_train)
        y_pred = model.predict(X_test_s)
        cv_scores = cross_val_score(model, X_train_s, y_train, cv=5)
    else:
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        cv_scores = cross_val_score(model, X_train, y_train, cv=5)

    acc = accuracy_score(y_test, y_pred)
    results[name] = {
        'model': model,
        'y_pred': y_pred,
        'accuracy': acc,
        'cv_mean': cv_scores.mean(),
        'cv_std': cv_scores.std()
    }
    print(f"\n{name}:")
    print(f"  Accuracy Test : {acc:.4f} ({acc*100:.2f}%)")
    print(f"  Cross-Val (5): {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

# ─────────────────────────────────────────────
# 5. VẼ BIỂU ĐỒ
# ─────────────────────────────────────────────
COLORS = {
    'Thấp': '#EF5350',
    'Trung bình': '#FFA726',
    'Cao': '#66BB6A'
}
CLASS_LABELS = le_y.classes_   # ['Cao', 'Thấp', 'Trung bình'] or similar

fig = plt.figure(figsize=(22, 20))
fig.patch.set_facecolor('#F8F9FA')

# ── Tiêu đề tổng ──
fig.suptitle('Phân Loại Nhóm Lương – Salary Group Classification',
             fontsize=20, fontweight='bold', y=0.98, color='#1A237E')

# ── A. Phân bố nhóm lương ──
ax1 = fig.add_subplot(3, 3, 1)
counts = df['Nhom_Luong'].value_counts().reindex(['Thấp','Trung bình','Cao'])
bars = ax1.bar(counts.index, counts.values,
               color=[COLORS[k] for k in counts.index],
               edgecolor='white', linewidth=1.5, width=0.6)
for bar, val in zip(bars, counts.values):
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5,
             f'{val}\n({val/len(df)*100:.1f}%)', ha='center', va='bottom',
             fontsize=10, fontweight='bold')
ax1.set_title('Phân Bố Nhóm Lương', fontweight='bold', fontsize=12)
ax1.set_xlabel('Nhóm Lương'); ax1.set_ylabel('Số Nhân Viên')
ax1.set_facecolor('#F8F9FA'); ax1.spines['top'].set_visible(False)
ax1.spines['right'].set_visible(False)

# ── B. Lương theo Chức vụ ──
ax2 = fig.add_subplot(3, 3, 2)
order_cv = df.groupby('Chuc_Vu')['Luong'].median().sort_values().index
palette_cv = sns.color_palette('RdYlGn', len(order_cv))
sns.boxplot(data=df, x='Luong', y='Chuc_Vu', order=order_cv,
            palette=palette_cv, ax=ax2)
ax2.set_title('Lương theo Chức Vụ', fontweight='bold', fontsize=12)
ax2.set_xlabel('Lương (triệu VND)'); ax2.set_ylabel('')
ax2.set_facecolor('#F8F9FA'); ax2.spines['top'].set_visible(False)
ax2.spines['right'].set_visible(False)
ax2.axvline(q1, color='#EF5350', linestyle='--', alpha=0.7, label=f'Q33={q1:.1f}')
ax2.axvline(q2, color='#66BB6A', linestyle='--', alpha=0.7, label=f'Q66={q2:.1f}')
ax2.legend(fontsize=8)

# ── C. Accuracy so sánh ──
ax3 = fig.add_subplot(3, 3, 3)
model_names = list(results.keys())
accs = [results[m]['accuracy'] for m in model_names]
cvs  = [results[m]['cv_mean']  for m in model_names]
x = np.arange(len(model_names))
w = 0.35
b1 = ax3.bar(x - w/2, accs, w, label='Test Accuracy',
             color=['#1565C0','#2196F3','#64B5F6'], edgecolor='white')
b2 = ax3.bar(x + w/2, cvs,  w, label='CV Accuracy',
             color=['#E65100','#FF9800','#FFCC80'], edgecolor='white')
for bar in list(b1) + list(b2):
    ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.003,
             f'{bar.get_height():.3f}', ha='center', va='bottom', fontsize=9)
ax3.set_xticks(x); ax3.set_xticklabels(['RF','DT','LR'], fontsize=11)
ax3.set_ylim(0, 1.1); ax3.set_title('So Sánh Độ Chính Xác', fontweight='bold', fontsize=12)
ax3.set_ylabel('Accuracy'); ax3.legend()
ax3.set_facecolor('#F8F9FA'); ax3.spines['top'].set_visible(False)
ax3.spines['right'].set_visible(False)

# ── D–F. Confusion Matrix cho 3 mô hình ──
for i, (name, res) in enumerate(results.items()):
    ax = fig.add_subplot(3, 3, 4 + i)
    cm = confusion_matrix(y_test, res['y_pred'])
    disp = ConfusionMatrixDisplay(cm, display_labels=CLASS_LABELS)
    disp.plot(ax=ax, colorbar=False, cmap='Blues')
    ax.set_title(f'Confusion Matrix\n{name}', fontweight='bold', fontsize=11)
    ax.set_facecolor('#F8F9FA')

# ── G. Feature Importance (RF) ──
ax7 = fig.add_subplot(3, 3, 7)
rf_model = results['Random Forest']['model']
importances = rf_model.feature_importances_
feat_df = pd.DataFrame({'Feature': features, 'Importance': importances})\
            .sort_values('Importance', ascending=True)
colors_fi = plt.cm.RdYlGn(np.linspace(0.2, 0.8, len(feat_df)))
bars_fi = ax7.barh(feat_df['Feature'], feat_df['Importance'],
                   color=colors_fi, edgecolor='white')
for bar, val in zip(bars_fi, feat_df['Importance']):
    ax7.text(val + 0.003, bar.get_y() + bar.get_height()/2,
             f'{val:.3f}', va='center', fontsize=9)
ax7.set_title('Feature Importance\n(Random Forest)', fontweight='bold', fontsize=12)
ax7.set_xlabel('Importance Score')
ax7.set_facecolor('#F8F9FA'); ax7.spines['top'].set_visible(False)
ax7.spines['right'].set_visible(False)

# ── H. Lương theo Học Vấn & Nhóm ──
ax8 = fig.add_subplot(3, 3, 8)
hoc_van_order = ['Trung cap','Cao dang','Dai hoc','Thac si','Tien si']
hv_group = df.groupby(['Hoc_Van','Nhom_Luong'])['Luong'].mean().unstack()
hv_group = hv_group.reindex(hoc_van_order)
hv_group[['Thấp','Trung bình','Cao']].plot(
    kind='bar', ax=ax8,
    color=[COLORS['Thấp'], COLORS['Trung bình'], COLORS['Cao']],
    edgecolor='white', width=0.75)
ax8.set_title('Lương TB theo Học Vấn & Nhóm', fontweight='bold', fontsize=12)
ax8.set_xlabel('Học Vấn'); ax8.set_ylabel('Lương TB (triệu VND)')
ax8.set_xticklabels(hoc_van_order, rotation=30, ha='right', fontsize=9)
ax8.legend(title='Nhóm', fontsize=8)
ax8.set_facecolor('#F8F9FA'); ax8.spines['top'].set_visible(False)
ax8.spines['right'].set_visible(False)

# ── I. Classification Report (RF) – bảng văn bản ──
ax9 = fig.add_subplot(3, 3, 9)
ax9.axis('off')
best = results['Random Forest']
report = classification_report(y_test, best['y_pred'],
                               target_names=CLASS_LABELS, output_dict=True)
rows = [['Nhóm','Precision','Recall','F1-Score','Support']]
for cls in CLASS_LABELS:
    r = report[cls]
    rows.append([cls,
                 f"{r['precision']:.3f}",
                 f"{r['recall']:.3f}",
                 f"{r['f1-score']:.3f}",
                 str(int(r['support']))])
rows.append(['Accuracy','','',f"{report['accuracy']:.3f}",''])

table = ax9.table(cellText=rows[1:], colLabels=rows[0],
                  cellLoc='center', loc='center',
                  bbox=[0, 0.05, 1, 0.9])
table.auto_set_font_size(False); table.set_fontsize(10)
for (r, c), cell in table.get_celld().items():
    if r == 0:
        cell.set_facecolor('#1565C0'); cell.set_text_props(color='white', fontweight='bold')
    elif r == len(rows) - 1:
        cell.set_facecolor('#E3F2FD'); cell.set_text_props(fontweight='bold')
    else:
        cell.set_facecolor('#F5F5F5' if r % 2 == 0 else 'white')
ax9.set_title('Classification Report\n(Random Forest)', fontweight='bold', fontsize=12)

plt.tight_layout(rect=[0, 0, 1, 0.97])
plt.savefig('salary_classification.png',
            dpi=150, bbox_inches='tight', facecolor='#F8F9FA')
plt.close()

# ─────────────────────────────────────────────
# 6. XUẤT KẾT QUẢ CUỐI
# ─────────────────────────────────────────────
df_out = df.copy()
rf = results['Random Forest']['model']
X_all_pred = rf.predict(X)
df_out['Nhom_Luong_DuDoan'] = le_y.inverse_transform(X_all_pred)
df_out.to_csv('salary_classified.csv', index=False, encoding='utf-8-sig')

print("\n" + "=" * 60)
print("HOÀN THÀNH!")
print("=" * 60)
best_name = max(results, key=lambda k: results[k]['accuracy'])
print(f"Mô hình tốt nhất: {best_name}")
print(f"  Accuracy: {results[best_name]['accuracy']*100:.2f}%")
print(f"\nFile đã xuất:")
print("  - salary_classification.png  (biểu đồ phân tích)")
print("  - salary_classified.csv      (dữ liệu + nhãn dự đoán)")