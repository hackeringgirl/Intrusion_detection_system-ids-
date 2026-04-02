"""
Intrusion Detection System (IDS)
==================================
Detects malicious network traffic using machine learning.
Classifies connections as Normal or Attack types.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import warnings
warnings.filterwarnings('ignore')

# ── 1. GENERATE NETWORK TRAFFIC DATA ─────────────────────────────────────────

np.random.seed(42)
n = 5000

attack_types = ['Normal', 'DoS', 'Probe', 'R2L', 'U2R']

def generate_traffic(attack_type, n_samples):
    base = {
        'Normal': {
            'duration': np.random.exponential(5, n_samples),
            'src_bytes': np.random.lognormal(7, 2, n_samples).astype(int),
            'dst_bytes': np.random.lognormal(7, 2, n_samples).astype(int),
            'num_failed_logins': np.zeros(n_samples),
            'logged_in': np.ones(n_samples),
            'num_compromised': np.zeros(n_samples),
            'count': np.random.randint(1, 20, n_samples),
            'srv_count': np.random.randint(1, 15, n_samples),
            'serror_rate': np.random.uniform(0, 0.1, n_samples),
            'dst_host_count': np.random.randint(50, 255, n_samples),
        },
        'DoS': {  # Denial of Service - floods with traffic
            'duration': np.zeros(n_samples),
            'src_bytes': np.random.lognormal(3, 1, n_samples).astype(int),
            'dst_bytes': np.zeros(n_samples),
            'num_failed_logins': np.zeros(n_samples),
            'logged_in': np.zeros(n_samples),
            'num_compromised': np.zeros(n_samples),
            'count': np.random.randint(200, 511, n_samples),
            'srv_count': np.random.randint(200, 511, n_samples),
            'serror_rate': np.random.uniform(0.8, 1.0, n_samples),
            'dst_host_count': np.random.randint(200, 255, n_samples),
        },
        'Probe': {  # Port scanning
            'duration': np.random.exponential(1, n_samples),
            'src_bytes': np.random.randint(0, 500, n_samples),
            'dst_bytes': np.random.randint(0, 500, n_samples),
            'num_failed_logins': np.zeros(n_samples),
            'logged_in': np.zeros(n_samples),
            'num_compromised': np.zeros(n_samples),
            'count': np.random.randint(100, 511, n_samples),
            'srv_count': np.random.randint(1, 30, n_samples),
            'serror_rate': np.random.uniform(0.0, 0.3, n_samples),
            'dst_host_count': np.random.randint(1, 100, n_samples),
        },
        'R2L': {  # Remote to Local
            'duration': np.random.exponential(10, n_samples),
            'src_bytes': np.random.lognormal(6, 2, n_samples).astype(int),
            'dst_bytes': np.random.lognormal(5, 2, n_samples).astype(int),
            'num_failed_logins': np.random.randint(1, 10, n_samples),
            'logged_in': np.random.choice([0, 1], n_samples, p=[0.7, 0.3]),
            'num_compromised': np.random.randint(0, 3, n_samples),
            'count': np.random.randint(1, 50, n_samples),
            'srv_count': np.random.randint(1, 30, n_samples),
            'serror_rate': np.random.uniform(0.0, 0.5, n_samples),
            'dst_host_count': np.random.randint(10, 100, n_samples),
        },
        'U2R': {  # User to Root (privilege escalation)
            'duration': np.random.exponential(15, n_samples),
            'src_bytes': np.random.lognormal(8, 2, n_samples).astype(int),
            'dst_bytes': np.random.lognormal(7, 2, n_samples).astype(int),
            'num_failed_logins': np.random.randint(0, 5, n_samples),
            'logged_in': np.ones(n_samples),
            'num_compromised': np.random.randint(5, 50, n_samples),
            'count': np.random.randint(1, 10, n_samples),
            'srv_count': np.random.randint(1, 10, n_samples),
            'serror_rate': np.random.uniform(0.0, 0.2, n_samples),
            'dst_host_count': np.random.randint(1, 50, n_samples),
        }
    }
    records = base[attack_type]
    df = pd.DataFrame(records)
    df['label'] = attack_type
    return df

# Generate samples per attack type
sizes = {'Normal': 2500, 'DoS': 1000, 'Probe': 700, 'R2L': 500, 'U2R': 300}
dfs = [generate_traffic(atk, sz) for atk, sz in sizes.items()]
df = pd.concat(dfs, ignore_index=True).sample(frac=1, random_state=42)

df.to_csv('network_traffic.csv', index=False)
print("✅ Network traffic dataset created:", df.shape)
print("\nClass distribution:")
print(df['label'].value_counts())

# ── 2. PREPROCESSING ─────────────────────────────────────────────────────────

le = LabelEncoder()
df['label_encoded'] = le.fit_transform(df['label'])

# Binary: Normal vs Attack
df['is_attack'] = (df['label'] != 'Normal').astype(int)

features = ['duration', 'src_bytes', 'dst_bytes', 'num_failed_logins', 'logged_in',
            'num_compromised', 'count', 'srv_count', 'serror_rate', 'dst_host_count']
X = df[features]
y = df['is_attack']

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2,
                                                      random_state=42, stratify=y)

# ── 3. TRAIN MODEL ───────────────────────────────────────────────────────────

model = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=10)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
print(f"\n🎯 IDS Model Accuracy: {accuracy*100:.2f}%")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['Normal', 'Attack']))

# ── 4. VISUALIZATIONS ────────────────────────────────────────────────────────

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Intrusion Detection System Dashboard', fontsize=16, fontweight='bold')

# 4a. Traffic Distribution
traffic_counts = df['label'].value_counts()
colors = ['#4CAF50', '#F44336', '#FF9800', '#9C27B0', '#2196F3']
axes[0, 0].pie(traffic_counts, labels=traffic_counts.index, autopct='%1.1f%%',
               colors=colors, startangle=90)
axes[0, 0].set_title('Network Traffic Distribution')

# 4b. Feature Importance
feat_imp = pd.DataFrame({
    'feature': features,
    'importance': model.feature_importances_
}).sort_values('importance', ascending=False)
axes[0, 1].barh(feat_imp['feature'][::-1], feat_imp['importance'][::-1],
                color='#F44336', alpha=0.85)
axes[0, 1].set_title('Top Features for Attack Detection')
axes[0, 1].set_xlabel('Importance Score')

# 4c. Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Reds', ax=axes[1, 0],
            xticklabels=['Normal', 'Attack'], yticklabels=['Normal', 'Attack'])
axes[1, 0].set_title(f'Confusion Matrix (Accuracy: {accuracy*100:.1f}%)')
axes[1, 0].set_xlabel('Predicted')
axes[1, 0].set_ylabel('Actual')

# 4d. Src bytes by attack type
df_plot = df.copy()
df_plot['src_bytes_log'] = np.log1p(df_plot['src_bytes'])
for label in df['label'].unique():
    subset = df_plot[df_plot['label'] == label]['src_bytes_log']
    axes[1, 1].hist(subset, bins=30, alpha=0.5, label=label)
axes[1, 1].set_title('Source Bytes Distribution by Attack Type')
axes[1, 1].set_xlabel('Log(Source Bytes)')
axes[1, 1].set_ylabel('Count')
axes[1, 1].legend(fontsize=7)

plt.tight_layout()
plt.savefig('ids_dashboard.png', dpi=150, bbox_inches='tight')
print("\n✅ Dashboard saved as ids_dashboard.png")
plt.show()

# ── 5. REAL-TIME DETECTION SIMULATION ────────────────────────────────────────

print("\n" + "="*55)
print("🔴 REAL-TIME INTRUSION DETECTION SIMULATION")
print("="*55)
# Simulate 5 new connections
test_connections = [
    [0, 100, 200, 0, 1, 0, 5, 4, 0.02, 150],    # Normal
    [0, 200, 0, 0, 0, 0, 511, 511, 0.99, 255],   # DoS
    [1, 500, 400, 3, 0, 1, 20, 10, 0.10, 30],    # R2L
    [0, 50, 50, 0, 0, 0, 400, 5, 0.05, 80],      # Probe
    [12, 5000, 3000, 2, 1, 20, 3, 2, 0.01, 15],  # U2R
]
test_labels = ['Normal', 'DoS Attack', 'R2L Attack', 'Probe Attack', 'U2R Attack']

test_scaled = scaler.transform(test_connections)
preds = model.predict(test_scaled)
probs = model.predict_proba(test_scaled)[:, 1]

for label, pred, prob in zip(test_labels, preds, probs):
    status = "🚨 ALERT" if pred == 1 else "✅ SAFE "
    print(f"{status} | Connection: {label:<15} | Risk: {prob*100:.1f}%")
