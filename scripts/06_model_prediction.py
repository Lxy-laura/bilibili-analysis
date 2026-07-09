import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import matplotlib.pyplot as plt


def main():
    df = pd.read_csv("../data/bilibili_hot_videos_clean.csv", encoding="utf-8-sig")

    df['is_hot'] = (df['view'] > df['view'].quantile(0.75)).astype(int)

    features = ['duration_min', 'danmaku_rate', 'like_rate', 'favorite', 'coin', 'share']
    X = df[features]
    y = df['is_hot']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    print(f"准确率: {accuracy_score(y_test, y_pred):.2f}")
    print("\n分类报告:")
    print(classification_report(y_test, y_pred))

    feature_importance = pd.DataFrame({
        'feature': features,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)

    plt.figure(figsize=(10, 6))
    plt.barh(feature_importance['feature'], feature_importance['importance'], color='skyblue')
    plt.title('特征重要性排名（爆款预测模型）')
    plt.xlabel('重要性')
    plt.tight_layout()
    plt.savefig('../output/feature_importance.png', dpi=300)
    plt.close()

    print("\n特征重要性:")
    print(feature_importance)


if __name__ == "__main__":
    main()