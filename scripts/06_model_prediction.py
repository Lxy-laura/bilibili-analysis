"""模型预测模块 —— 修正数据泄漏 + 完善评估"""
import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.metrics import (accuracy_score, classification_report,
                              roc_auc_score, roc_curve, confusion_matrix,
                              mean_squared_error, r2_score)
from sklearn.preprocessing import StandardScaler

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, 'data')
OUTPUT_DIR = os.path.join(BASE_DIR, 'output')

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

def define_features():
    prior_numeric = ['duration_min', 'publish_hour', 'title_length']
    categorical = ['tname']
    return prior_numeric, categorical

def prepare_features(df):
    prior_numeric, categorical = define_features()

    df['publish_hour'] = df['publish_hour'].fillna(df['publish_hour'].median())
    df['duration_min'] = df['duration_min'].fillna(df['duration_min'].median())
    df['title_length'] = df['title_length'].fillna(0)

    df_encoded = pd.get_dummies(df[prior_numeric + categorical],
                                 columns=categorical, drop_first=True)
    return df_encoded

def define_label(df):
    threshold = df['view'].quantile(0.75)
    y = (df['view'] > threshold).astype(int)
    print(f"爆款定义: 播放量 > {threshold:,.0f} (75分位数)")
    print(f"正样本(爆款): {y.sum()} ({y.mean()*100:.1f}%)")
    print(f"负样本(非爆款): {(1-y).sum()} ({(1-y.mean())*100:.1f}%)")
    return y

def cross_validate_model(X, y, model, name="模型"):
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(model, X, y, cv=kf, scoring='roc_auc')
    print(f"\n{name} 5折交叉验证 ROC-AUC:")
    print(f"  各折: {[f'{s:.4f}' for s in cv_scores]}")
    print(f"  均值: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
    return cv_scores

def evaluate_model(y_test, y_pred, y_proba, name="模型"):
    print(f"\n--- {name} 评估 ---")
    print(f"准确率: {accuracy_score(y_test, y_pred):.4f}")
    print("\n分类报告:")
    print(classification_report(y_test, y_pred))

    auc = roc_auc_score(y_test, y_proba)
    print(f"ROC-AUC: {auc:.4f}")

    cm = confusion_matrix(y_test, y_pred)
    print(f"\n混淆矩阵:")
    print(f"  真负(TN): {cm[0,0]}  假正(FP): {cm[0,1]}")
    print(f"  假负(FN): {cm[1,0]}  真正(TP): {cm[1,1]}")

    if cm[1,1] + cm[0,1] > 0:
        precision = cm[1,1] / (cm[1,1] + cm[0,1])
        print(f"精确率(Precision): {precision:.4f}")
    if cm[1,1] + cm[1,0] > 0:
        recall = cm[1,1] / (cm[1,1] + cm[1,0])
        print(f"召回率(Recall): {recall:.4f}")

    return auc

def plot_roc_curve(y_test, y_proba_rf, y_proba_lr):
    plt.figure(figsize=(8, 6))
    for name, y_proba in [('随机森林', y_proba_rf), ('逻辑回归', y_proba_lr)]:
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        auc = roc_auc_score(y_test, y_proba)
        plt.plot(fpr, tpr, label=f'{name} (AUC={auc:.3f})')
    plt.plot([0, 1], [0, 1], 'k--', label='随机猜测 (AUC=0.5)')
    plt.xlabel('假正率 (FPR)')
    plt.ylabel('真正率 (TPR)')
    plt.title('ROC曲线对比')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'roc_curve.png'), dpi=300)
    plt.close()
    print("ROC曲线已保存")

def plot_confusion_matrix(cm, name="模型"):
    plt.figure(figsize=(6, 5))
    plt.imshow(cm, cmap='Blues')
    plt.colorbar()
    for i in range(2):
        for j in range(2):
            plt.text(j, i, cm[i, j], ha='center', va='center',
                     color='white' if cm[i, j] > cm.max()/2 else 'black', fontsize=16)
    plt.xticks([0, 1], ['非爆款', '爆款'])
    plt.yticks([0, 1], ['非爆款', '爆款'])
    plt.xlabel('预测')
    plt.ylabel('实际')
    plt.title(f'{name} 混淆矩阵')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'confusion_matrix.png'), dpi=300)
    plt.close()
    print("混淆矩阵图已保存")

def plot_feature_importance(model, feature_names):
    importance = pd.DataFrame({
        'feature': feature_names,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False).head(15)

    plt.figure(figsize=(10, 6))
    plt.barh(importance['feature'][::-1], importance['importance'][::-1], color='skyblue')
    plt.title('特征重要性排名（爆款预测 - 仅先验特征）')
    plt.xlabel('重要性')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'feature_importance.png'), dpi=300)
    plt.close()
    print("\n特征重要性 TOP15:")
    print(importance)

def temporal_split(df, X, y, test_size=0.2):
    df_sorted = df.sort_values('pubdate').reset_index(drop=True)
    split_idx = int(len(df_sorted) * (1 - test_size))
    X_train = X.loc[df_sorted.index[:split_idx]]
    X_test = X.loc[df_sorted.index[split_idx:]]
    y_train = y.loc[df_sorted.index[:split_idx]]
    y_test = y.loc[df_sorted.index[split_idx:]]
    return X_train, X_test, y_train, y_test

def multiple_regression(X, y):
    print("\n" + "=" * 60)
    print("多元线性回归分析（解释播放量的变异）")
    print("=" * 60)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    y_log = np.log1p(y)
    model = LinearRegression()
    model.fit(X_scaled, y_log)
    y_pred = model.predict(X_scaled)

    r2 = r2_score(y_log, y_pred)
    rmse = np.sqrt(mean_squared_error(y_log, y_pred))

    print(f"R² (决定系数): {r2:.4f}")
    print(f"  解读: 先验特征能解释播放量变异的 {r2*100:.1f}%")
    print(f"RMSE: {rmse:.4f}")
    print(f"\n回归系数（标准化后）:")
    coef_df = pd.DataFrame({
        'feature': X.columns,
        'coef': model.coef_
    }).sort_values('coef', key=abs, ascending=False).head(10)
    print(coef_df)

    if r2 < 0.3:
        print("\n解读: R²较低，说明先验特征对播放量的线性解释力有限。")

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    data_file = os.path.join(DATA_DIR, "bilibili_hot_videos_clean.csv")
    df = pd.read_csv(data_file, encoding="utf-8-sig")
    print(f"加载数据: {len(df)} 条\n")

    X = prepare_features(df)
    y = define_label(df)

    print(f"\n使用的先验特征 ({X.shape[1]}个):")
    print(f"  数值特征: duration_min, publish_hour, title_length")
    print(f"  独热特征: tname (分区)")
    print(f"  已删除后验特征: favorite, coin, share, like, danmaku 等")

    multiple_regression(X, df['view'])

    print("\n" + "=" * 60)
    print("爆款预测分类模型")
    print("=" * 60)

    X_train, X_test, y_train, y_test = temporal_split(df, X, y)
    print(f"\n时序分割: 训练集 {len(X_train)} 条, 测试集 {len(X_test)} 条")

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    print("\n" + "-" * 40)
    print("模型1: 随机森林")
    print("-" * 40)
    rf = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
    cross_validate_model(X, y, rf, "随机森林")
    rf.fit(X_train, y_train)
    y_pred_rf = rf.predict(X_test)
    y_proba_rf = rf.predict_proba(X_test)[:, 1]
    auc_rf = evaluate_model(y_test, y_pred_rf, y_proba_rf, "随机森林")
    plot_feature_importance(rf, X.columns)

    print("\n" + "-" * 40)
    print("模型2: 逻辑回归（基线）")
    print("-" * 40)
    lr = LogisticRegression(max_iter=1000, random_state=42)
    cross_validate_model(X, y, lr, "逻辑回归")
    lr.fit(X_train_scaled, y_train)
    y_pred_lr = lr.predict(X_test_scaled)
    y_proba_lr = lr.predict_proba(X_test_scaled)[:, 1]
    auc_lr = evaluate_model(y_test, y_pred_lr, y_proba_lr, "逻辑回归")

    plot_roc_curve(y_test, y_proba_rf, y_proba_lr)

    cm = confusion_matrix(y_test, y_pred_rf)
    plot_confusion_matrix(cm, "随机森林")

    print("\n" + "=" * 60)
    print("总结")
    print("=" * 60)
    print(f"随机森林 AUC: {auc_rf:.4f}")
    print(f"逻辑回归 AUC: {auc_lr:.4f}")

if __name__ == "__main__":
    main()