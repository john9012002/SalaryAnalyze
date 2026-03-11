"""
=============================================================
  PHÂN TÍCH LƯƠNG NHÂN VIÊN THÀNH PHỐ VIỆT NAM
  City Employee Salary Analysis - Vietnam
=============================================================
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# ── Cấu hình font & màu sắc ──────────────────────────────
plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'figure.dpi': 150,
    'axes.spines.top': False,
    'axes.spines.right': False,
})

PALETTE = ['#1A6B8A', '#E8834A', '#2DAA6E', '#C94F6D', '#7B5EA7',
           '#D4AC2B', '#4E9BB5', '#E56B42']

# ══════════════════════════════════════════════════════════
# 1. TẠO DỮ LIỆU MÔ PHỎNG
# ══════════════════════════════════════════════════════════
np.random.seed(42)
N = 1200

departments = {
    'Giao thong Van tai': {'base': 14, 'std': 4, 'n': 130},
    'Y te Cong dong':     {'base': 16, 'std': 5, 'n': 150},
    'Giao duc':           {'base': 13, 'std': 3, 'n': 200},
    'Cong an':            {'base': 18, 'std': 6, 'n': 160},
    'Quan ly Do thi':     {'base': 15, 'std': 4, 'n': 120},
    'Tai chinh':          {'base': 20, 'std': 7, 'n': 110},
    'Hanh chinh':         {'base': 12, 'std': 3, 'n': 180},
    'Moi truong':         {'base': 14, 'std': 4, 'n': 100},
    'CNTT':               {'base': 22, 'std': 6, 'n':  90},
    'Phap ly':            {'base': 19, 'std': 5, 'n':  80},
}

jobs = {
    'Nhan vien':       {'mult': 1.0, 'prob': 0.40},
    'Chuyen vien':     {'mult': 1.4, 'prob': 0.25},
    'Pho phong':       {'mult': 1.8, 'prob': 0.15},
    'Truong phong':    {'mult': 2.2, 'prob': 0.10},
    'Pho giam doc':    {'mult': 2.8, 'prob': 0.06},
    'Giam doc':        {'mult': 3.5, 'prob': 0.04},
}

cities = ['Ho Chi Minh', 'Ha Noi', 'Da Nang', 'Can Tho', 'Hai Phong']
city_mult = {'Ho Chi Minh': 1.15, 'Ha Noi': 1.10, 'Da Nang': 1.0,
             'Can Tho': 0.92, 'Hai Phong': 0.95}

records = []
for dept, cfg in departments.items():
    for _ in range(cfg['n']):
        job = np.random.choice(list(jobs.keys()),
                                p=[j['prob'] for j in jobs.values()])
        city = np.random.choice(cities)
        gender = np.random.choice(['Nam', 'Nu'], p=[0.55, 0.45])
        age = int(np.clip(np.random.normal(38, 10), 22, 65))
        exp = max(0, age - np.random.randint(22, 26))
        edu = np.random.choice(['Trung cap', 'Cao dang', 'Dai hoc', 'Thac si', 'Tien si'],
                                p=[0.05, 0.10, 0.50, 0.25, 0.10])
        edu_mult = {'Trung cap': 0.85, 'Cao dang': 0.92, 'Dai hoc': 1.0,
                    'Thac si': 1.15, 'Tien si': 1.35}[edu]

        base_sal = (cfg['base'] * jobs[job]['mult']
                    * city_mult[city] * edu_mult
                    * (1 + 0.01 * exp))
        salary = max(7.5, np.random.normal(base_sal, cfg['std'] * 0.4))
        # thêm outlier nhẹ
        if np.random.rand() < 0.02:
            salary *= np.random.uniform(1.8, 2.5)

        records.append({
            'Ho Ten': f'NV{len(records):04d}',
            'Thanh Pho': city,
            'Phong Ban': dept,
            'Chuc Vu': job,
            'Gioi Tinh': gender,
            'Tuoi': age,
            'Kinh Nghiem (nam)': exp,
            'Hoc Van': edu,
            'Luong (trieu VND)': round(salary, 2),
        })

df = pd.DataFrame(records)
df.to_csv('salary_data.csv', index=False, encoding='utf-8-sig')
print(f"Dataset: {df.shape[0]} records × {df.shape[1]} columns")
print(df.describe())


# ══════════════════════════════════════════════════════════
# 2. FIGURE 1 – SCATTER PLOT + DISTRIBUTION OVERVIEW
# ══════════════════════════════════════════════════════════
fig1, axes = plt.subplots(2, 2, figsize=(16, 12))
fig1.suptitle('Phân Tích Lương Nhân Viên Thành Phố Việt Nam\nCity Employee Salary Analysis',
              fontsize=16, fontweight='bold', y=1.01)

# -- 2a. Scatter: Kinh nghiệm vs Lương
ax = axes[0, 0]
dept_list = df['Phong Ban'].unique()
colors_map = {d: PALETTE[i % len(PALETTE)] for i, d in enumerate(dept_list)}
for dept in dept_list:
    sub = df[df['Phong Ban'] == dept]
    ax.scatter(sub['Kinh Nghiem (nam)'], sub['Luong (trieu VND)'],
               color=colors_map[dept], alpha=0.5, s=25, label=dept)
m, b, r, p, _ = stats.linregress(df['Kinh Nghiem (nam)'], df['Luong (trieu VND)'])
x_line = np.array([0, df['Kinh Nghiem (nam)'].max()])
ax.plot(x_line, m * x_line + b, 'k--', lw=2, label=f'Trend (R²={r**2:.2f})')
ax.set_xlabel('Kinh Nghiệm (năm)', fontsize=11)
ax.set_ylabel('Lương (triệu VNĐ)', fontsize=11)
ax.set_title('Kinh Nghiệm vs Lương theo Phòng Ban', fontsize=12, fontweight='bold')
ax.legend(fontsize=6.5, ncol=2, loc='upper left')

# -- 2b. Scatter: Tuổi vs Lương, tô màu theo Giới tính
ax = axes[0, 1]
for gender, col in zip(['Nam', 'Nu'], ['#1A6B8A', '#C94F6D']):
    sub = df[df['Gioi Tinh'] == gender]
    ax.scatter(sub['Tuoi'], sub['Luong (trieu VND)'],
               color=col, alpha=0.45, s=25, label=gender)
ax.set_xlabel('Tuổi', fontsize=11)
ax.set_ylabel('Lương (triệu VNĐ)', fontsize=11)
ax.set_title('Tuổi vs Lương theo Giới Tính', fontsize=12, fontweight='bold')
ax.legend(fontsize=10)

# -- 2c. Histogram + KDE tổng thể
ax = axes[1, 0]
ax.hist(df['Luong (trieu VND)'], bins=40, color='#1A6B8A',
        alpha=0.6, density=True, edgecolor='white', label='Histogram')
kde_x = np.linspace(df['Luong (trieu VND)'].min(), df['Luong (trieu VND)'].max(), 200)
kde = stats.gaussian_kde(df['Luong (trieu VND)'])
ax.plot(kde_x, kde(kde_x), color='#E8834A', lw=2.5, label='KDE')
ax.axvline(df['Luong (trieu VND)'].mean(), color='red', ls='--', lw=1.5,
           label=f"Mean={df['Luong (trieu VND)'].mean():.1f}M")
ax.axvline(df['Luong (trieu VND)'].median(), color='green', ls='--', lw=1.5,
           label=f"Median={df['Luong (trieu VND)'].median():.1f}M")
ax.set_xlabel('Lương (triệu VNĐ)', fontsize=11)
ax.set_ylabel('Mật độ', fontsize=11)
ax.set_title('Phân Phối Lương Tổng Thể', fontsize=12, fontweight='bold')
ax.legend(fontsize=9)

# -- 2d. Bar trung bình lương theo thành phố
ax = axes[1, 1]
city_avg = df.groupby('Thanh Pho')['Luong (trieu VND)'].mean().sort_values(ascending=False)
bars = ax.bar(city_avg.index, city_avg.values,
              color=PALETTE[:len(city_avg)], edgecolor='white', linewidth=0.8)
for bar, val in zip(bars, city_avg.values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
            f'{val:.1f}M', ha='center', va='bottom', fontsize=9, fontweight='bold')
ax.set_xlabel('Thành Phố', fontsize=11)
ax.set_ylabel('Lương TB (triệu VNĐ)', fontsize=11)
ax.set_title('Lương Trung Bình theo Thành Phố', fontsize=12, fontweight='bold')

plt.tight_layout()
fig1.savefig('fig1_scatter_overview.png', bbox_inches='tight', dpi=150)
plt.close()
print("✓ Figure 1 saved")


# ══════════════════════════════════════════════════════════
# 3. FIGURE 2 – DENSITY PLOTS (KDE) THEO NHÓM
# ══════════════════════════════════════════════════════════
fig2, axes = plt.subplots(2, 2, figsize=(16, 11))
fig2.suptitle('Density Plot – Phân Phối Lương theo Nhóm',
              fontsize=15, fontweight='bold')

# -- 3a. KDE theo Phòng Ban
ax = axes[0, 0]
for i, dept in enumerate(dept_list):
    sub = df[df['Phong Ban'] == dept]['Luong (trieu VND)']
    kde = stats.gaussian_kde(sub)
    x = np.linspace(5, 70, 300)
    ax.plot(x, kde(x), color=PALETTE[i % len(PALETTE)], lw=1.8, label=dept)
ax.set_xlabel('Lương (triệu VNĐ)', fontsize=10)
ax.set_ylabel('Mật độ', fontsize=10)
ax.set_title('KDE Lương theo Phòng Ban', fontsize=12, fontweight='bold')
ax.legend(fontsize=6.5, ncol=2)

# -- 3b. KDE theo Chức Vụ
ax = axes[0, 1]
for i, job in enumerate(jobs.keys()):
    sub = df[df['Chuc Vu'] == job]['Luong (trieu VND)']
    if len(sub) > 5:
        kde = stats.gaussian_kde(sub)
        x = np.linspace(5, 80, 300)
        ax.fill_between(x, kde(x), alpha=0.25, color=PALETTE[i])
        ax.plot(x, kde(x), color=PALETTE[i], lw=2, label=job)
ax.set_xlabel('Lương (triệu VNĐ)', fontsize=10)
ax.set_ylabel('Mật độ', fontsize=10)
ax.set_title('KDE Lương theo Chức Vụ', fontsize=12, fontweight='bold')
ax.legend(fontsize=8)

# -- 3c. KDE theo Giới Tính
ax = axes[1, 0]
for gender, col in zip(['Nam', 'Nu'], ['#1A6B8A', '#C94F6D']):
    sub = df[df['Gioi Tinh'] == gender]['Luong (trieu VND)']
    kde = stats.gaussian_kde(sub)
    x = np.linspace(5, 75, 300)
    ax.fill_between(x, kde(x), alpha=0.3, color=col)
    ax.plot(x, kde(x), color=col, lw=2.5,
            label=f"{gender} (TB={sub.mean():.1f}M)")
ax.set_xlabel('Lương (triệu VNĐ)', fontsize=10)
ax.set_ylabel('Mật độ', fontsize=10)
ax.set_title('KDE Lương theo Giới Tính', fontsize=12, fontweight='bold')
ax.legend(fontsize=10)

# -- 3d. KDE theo Học Vấn
ax = axes[1, 1]
edu_order = ['Trung cap', 'Cao dang', 'Dai hoc', 'Thac si', 'Tien si']
for i, edu in enumerate(edu_order):
    sub = df[df['Hoc Van'] == edu]['Luong (trieu VND)']
    if len(sub) > 5:
        kde = stats.gaussian_kde(sub)
        x = np.linspace(5, 75, 300)
        ax.plot(x, kde(x), color=PALETTE[i], lw=2, label=edu)
ax.set_xlabel('Lương (triệu VNĐ)', fontsize=10)
ax.set_ylabel('Mật độ', fontsize=10)
ax.set_title('KDE Lương theo Học Vấn', fontsize=12, fontweight='bold')
ax.legend(fontsize=8)

plt.tight_layout()
fig2.savefig('fig2_density_plots.png', bbox_inches='tight', dpi=150)
plt.close()
print("✓ Figure 2 saved")


# ══════════════════════════════════════════════════════════
# 4. FIGURE 3 – BOXPLOT & WHISKER
# ══════════════════════════════════════════════════════════
fig3, axes = plt.subplots(2, 2, figsize=(16, 12))
fig3.suptitle('Boxplot & Whisker – Phát Hiện Ngoại Lệ (Outliers)',
              fontsize=15, fontweight='bold')

# -- 4a. Box theo Phòng Ban
ax = axes[0, 0]
dept_order = df.groupby('Phong Ban')['Luong (trieu VND)'].median().sort_values(ascending=False).index
bp = ax.boxplot([df[df['Phong Ban'] == d]['Luong (trieu VND)'].values for d in dept_order],
                labels=dept_order, patch_artist=True, notch=True,
                medianprops={'color': 'red', 'lw': 2})
for patch, col in zip(bp['boxes'], PALETTE):
    patch.set_facecolor(col); patch.set_alpha(0.7)
ax.set_xticklabels(dept_order, rotation=30, ha='right', fontsize=8)
ax.set_ylabel('Lương (triệu VNĐ)', fontsize=10)
ax.set_title('Boxplot Lương theo Phòng Ban', fontsize=12, fontweight='bold')

# -- 4b. Box theo Chức Vụ
ax = axes[0, 1]
job_order = ['Nhan vien', 'Chuyen vien', 'Pho phong', 'Truong phong', 'Pho giam doc', 'Giam doc']
bp2 = ax.boxplot([df[df['Chuc Vu'] == j]['Luong (trieu VND)'].values for j in job_order],
                  labels=job_order, patch_artist=True, notch=True,
                  medianprops={'color': 'red', 'lw': 2})
for patch, col in zip(bp2['boxes'], PALETTE):
    patch.set_facecolor(col); patch.set_alpha(0.7)
ax.set_xticklabels(job_order, rotation=20, ha='right', fontsize=8)
ax.set_ylabel('Lương (triệu VNĐ)', fontsize=10)
ax.set_title('Boxplot Lương theo Chức Vụ', fontsize=12, fontweight='bold')

# -- 4c. Violin theo Thành Phố
ax = axes[1, 0]
city_order = df.groupby('Thanh Pho')['Luong (trieu VND)'].median().sort_values(ascending=False).index.tolist()
parts = ax.violinplot([df[df['Thanh Pho'] == c]['Luong (trieu VND)'].values for c in city_order],
                       positions=range(len(city_order)), showmedians=True, showextrema=True)
for i, pc in enumerate(parts['bodies']):
    pc.set_facecolor(PALETTE[i]); pc.set_alpha(0.7)
ax.set_xticks(range(len(city_order)))
ax.set_xticklabels(city_order, rotation=15, fontsize=9)
ax.set_ylabel('Lương (triệu VNĐ)', fontsize=10)
ax.set_title('Violin Plot Lương theo Thành Phố', fontsize=12, fontweight='bold')

# -- 4d. IQR Outlier Detection
ax = axes[1, 1]
Q1 = df['Luong (trieu VND)'].quantile(0.25)
Q3 = df['Luong (trieu VND)'].quantile(0.75)
IQR = Q3 - Q1
lower, upper = Q1 - 1.5*IQR, Q3 + 1.5*IQR
normal = df[df['Luong (trieu VND)'].between(lower, upper)]
outliers = df[~df['Luong (trieu VND)'].between(lower, upper)]

ax.scatter(normal.index, normal['Luong (trieu VND)'],
           color='#1A6B8A', alpha=0.4, s=15, label=f'Bình thường (n={len(normal)})')
ax.scatter(outliers.index, outliers['Luong (trieu VND)'],
           color='red', s=60, zorder=5, label=f'Ngoại lệ (n={len(outliers)})', marker='*')
ax.axhline(upper, color='orange', ls='--', lw=1.5, label=f'Upper={upper:.1f}M')
ax.axhline(lower, color='purple', ls='--', lw=1.5, label=f'Lower={lower:.1f}M')
ax.set_xlabel('Index nhân viên', fontsize=10)
ax.set_ylabel('Lương (triệu VNĐ)', fontsize=10)
ax.set_title('Phát Hiện Ngoại Lệ (IQR Method)', fontsize=12, fontweight='bold')
ax.legend(fontsize=9)

plt.tight_layout()
fig3.savefig('fig3_boxplot.png', bbox_inches='tight', dpi=150)
plt.close()
print("✓ Figure 3 saved")


# ══════════════════════════════════════════════════════════
# 5. FIGURE 4 – QUANTILE PLOT & NORMALITY CHECKS
# ══════════════════════════════════════════════════════════
fig4, axes = plt.subplots(2, 2, figsize=(15, 11))
fig4.suptitle('Quantile Plot – Kiểm Tra Tính Chuẩn (Normality Check)',
              fontsize=15, fontweight='bold')

sal = df['Luong (trieu VND)']

# -- 5a. Q-Q Plot gốc
ax = axes[0, 0]
(osm, osr), (slope, intercept, r) = stats.probplot(sal, dist='norm')
ax.scatter(osm, osr, color='#1A6B8A', alpha=0.5, s=18)
ax.plot(osm, slope*np.array(osm)+intercept, 'r-', lw=2)
ax.set_xlabel('Quantile lý thuyết (Normal)', fontsize=10)
ax.set_ylabel('Quantile thực nghiệm', fontsize=10)
ax.set_title(f'Q-Q Plot – Lương Gốc\n(R²={r**2:.3f})', fontsize=12, fontweight='bold')

# -- 5b. Q-Q Plot log-transformed
ax = axes[0, 1]
log_sal = np.log1p(sal)
(osm2, osr2), (slope2, intercept2, r2) = stats.probplot(log_sal, dist='norm')
ax.scatter(osm2, osr2, color='#2DAA6E', alpha=0.5, s=18)
ax.plot(osm2, slope2*np.array(osm2)+intercept2, 'r-', lw=2)
ax.set_xlabel('Quantile lý thuyết (Normal)', fontsize=10)
ax.set_ylabel('Quantile thực nghiệm', fontsize=10)
ax.set_title(f'Q-Q Plot – Log(Lương)\n(R²={r2**2:.3f})', fontsize=12, fontweight='bold')

# -- 5c. CDF Empirical vs Theoretical
ax = axes[1, 0]
x_sorted = np.sort(sal)
ecdf = np.arange(1, len(x_sorted)+1) / len(x_sorted)
ax.step(x_sorted, ecdf, color='#1A6B8A', lw=2, label='ECDF thực tế')
mu, sigma = sal.mean(), sal.std()
x_theo = np.linspace(sal.min(), sal.max(), 300)
ax.plot(x_theo, stats.norm.cdf(x_theo, mu, sigma),
        color='red', ls='--', lw=2, label='CDF Chuẩn')
ax.set_xlabel('Lương (triệu VNĐ)', fontsize=10)
ax.set_ylabel('Xác suất tích lũy', fontsize=10)
ax.set_title('ECDF vs CDF Lý Thuyết', fontsize=12, fontweight='bold')
ax.legend(fontsize=9)

# -- 5d. Skewness / Kurtosis visual
ax = axes[1, 1]
stat_w, p_w = stats.shapiro(sal.sample(200, random_state=42))
stat_k, p_k = stats.kstest(sal, 'norm', args=(mu, sigma))
skew = stats.skew(sal)
kurt = stats.kurtosis(sal)

stats_text = (f"Thống kê mô tả:\n\n"
              f"  Mean:      {mu:.2f} M VNĐ\n"
              f"  Median:    {sal.median():.2f} M VNĐ\n"
              f"  Std Dev:   {sigma:.2f} M VNĐ\n"
              f"  Skewness:  {skew:.3f}\n"
              f"  Kurtosis:  {kurt:.3f}\n\n"
              f"Kiểm định chuẩn:\n\n"
              f"  Shapiro-Wilk\n"
              f"    W = {stat_w:.4f},  p = {p_w:.4f}\n"
              f"    {'✗ Không chuẩn (p<0.05)' if p_w < 0.05 else '✓ Chuẩn'}\n\n"
              f"  KS Test\n"
              f"    D = {stat_k:.4f},  p = {p_k:.4f}\n"
              f"    {'✗ Không chuẩn (p<0.05)' if p_k < 0.05 else '✓ Chuẩn'}")

ax.text(0.05, 0.95, stats_text, transform=ax.transAxes,
        fontsize=10, va='top', fontfamily='monospace',
        bbox=dict(boxstyle='round', facecolor='#EEF4FA', alpha=0.9))
ax.axis('off')
ax.set_title('Bảng Thống Kê & Kiểm Định Chuẩn', fontsize=12, fontweight='bold')

plt.tight_layout()
fig4.savefig('fig4_quantile.png', bbox_inches='tight', dpi=150)
plt.close()
print("✓ Figure 4 saved")


# ══════════════════════════════════════════════════════════
# 6. FIGURE 5 – HEATMAP TƯƠNG QUAN & PHÂN TÍCH THÊM
# ══════════════════════════════════════════════════════════
fig5, axes = plt.subplots(1, 2, figsize=(16, 7))
fig5.suptitle('Heatmap & Phân Tích Bổ Sung', fontsize=15, fontweight='bold')

# -- 6a. Heatmap lương TB theo Phòng Ban × Chức Vụ
pivot = df.pivot_table(values='Luong (trieu VND)', index='Phong Ban',
                        columns='Chuc Vu', aggfunc='mean')
pivot = pivot[['Nhan vien', 'Chuyen vien', 'Pho phong', 'Truong phong', 'Pho giam doc', 'Giam doc']]
ax = axes[0]
im = ax.imshow(pivot.values, cmap='YlOrRd', aspect='auto')
ax.set_xticks(range(len(pivot.columns)))
ax.set_xticklabels(pivot.columns, rotation=30, ha='right', fontsize=8)
ax.set_yticks(range(len(pivot.index)))
ax.set_yticklabels(pivot.index, fontsize=8)
for i in range(pivot.shape[0]):
    for j in range(pivot.shape[1]):
        v = pivot.values[i, j]
        if not np.isnan(v):
            ax.text(j, i, f'{v:.0f}M', ha='center', va='center',
                    fontsize=7, color='black' if v < 35 else 'white')
plt.colorbar(im, ax=ax, label='Lương TB (triệu VNĐ)', shrink=0.8)
ax.set_title('Lương TB: Phòng Ban × Chức Vụ', fontsize=12, fontweight='bold')

# -- 6b. Bar chart lương TB theo Học Vấn & Giới tính (grouped)
ax = axes[1]
edu_gender = df.groupby(['Hoc Van', 'Gioi Tinh'])['Luong (trieu VND)'].mean().unstack()
x = np.arange(len(edu_order))
w = 0.35
bars1 = ax.bar(x - w/2, [edu_gender.loc[e, 'Nam'] if e in edu_gender.index else 0 for e in edu_order],
               w, label='Nam', color='#1A6B8A', alpha=0.85, edgecolor='white')
bars2 = ax.bar(x + w/2, [edu_gender.loc[e, 'Nu'] if e in edu_gender.index else 0 for e in edu_order],
               w, label='Nữ', color='#C94F6D', alpha=0.85, edgecolor='white')
ax.set_xticks(x); ax.set_xticklabels(edu_order, fontsize=9)
ax.set_ylabel('Lương TB (triệu VNĐ)', fontsize=10)
ax.set_title('Lương TB theo Học Vấn & Giới Tính', fontsize=12, fontweight='bold')
ax.legend(fontsize=10)

plt.tight_layout()
fig5.savefig('fig5_heatmap.png', bbox_inches='tight', dpi=150)
plt.close()
print("✓ Figure 5 saved")

print("\n=== HOÀN THÀNH PHÂN TÍCH ===")
print(f"Tổng số nhân viên: {len(df)}")
print(f"Lương TB: {df['Luong (trieu VND)'].mean():.2f} triệu VNĐ")
print(f"Lương cao nhất: {df['Luong (trieu VND)'].max():.2f} triệu VNĐ")
print(f"Lương thấp nhất: {df['Luong (trieu VND)'].min():.2f} triệu VNĐ")