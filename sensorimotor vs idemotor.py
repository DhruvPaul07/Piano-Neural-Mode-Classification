import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
    auc
)
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA

RANDOM_STATE = 42
sns.set(style="whitegrid")

#load datasets
music_education = pd.read_csv("music_education_dataset.csv")
personalized_piano = pd.read_csv("personalized_piano_learning_dataset.csv")
piano_practice = pd.read_csv("piano_practice_dataset.csv")

#clean column names
def clean_columns(df):
    df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")
    return df

music_education = clean_columns(music_education)
personalized_piano = clean_columns(personalized_piano)
piano_practice = clean_columns(piano_practice)

#feature extraction
def extract_core_features(df):
    """
    Extract features theoretically tied to sensorimotor vs ideomotor learning.
    Works flexibly across heterogeneous datasets via keyword matching.
    """

    feature_map = {}

    for col in df.columns:
        if any(k in col for k in ["accuracy", "score", "correct"]):
            feature_map["accuracy"] = col
        if any(k in col for k in ["timing", "tempo", "rhythm"]):
            feature_map["timing_error"] = col
        if any(k in col for k in ["pitch"]):
            feature_map["pitch_error"] = col
        if any(k in col for k in ["repeat", "retry", "attempt"]):
            feature_map["repetitions"] = col
        if any(k in col for k in ["pause", "break", "hesitation"]):
            feature_map["pauses"] = col
        if any(k in col for k in ["duration", "time_spent", "session"]):
            feature_map["session_time"] = col
        if any(k in col for k in ["heart", "hr", "eda", "physio"]):
            feature_map["physiology"] = col

    selected = list(feature_map.values())
    extracted = df[selected].copy()
    extracted.columns = list(feature_map.keys())
    return extracted

X1 = extract_core_features(music_education)
X2 = extract_core_features(personalized_piano)
X3 = extract_core_features(piano_practice)

#merge datasets
X = pd.concat([X1, X2, X3], axis=0, ignore_index=True)

#theory-guided proxy labeling
def proxy_label(df):
    """
    Sensorimotor: high correction, instability, retries
    Ideomotor: stable execution, long sessions, low corrective dependence
    """

    df = df.copy()

    z = (df - df.mean()) / df.std()

    sensorimotor_score = (
        z.get("timing_error", 0) +
        z.get("pitch_error", 0) +
        z.get("repetitions", 0) +
        z.get("pauses", 0)
    )

    ideomotor_score = (
        -z.get("timing_error", 0) +
        -z.get("pitch_error", 0) +
        z.get("session_time", 0) +
        -z.get("repetitions", 0)
    )

    df["learning_mode_score"] = ideomotor_score - sensorimotor_score

    # Median threshold for balanced classes
    df["label"] = (df["learning_mode_score"] > df["learning_mode_score"].median()).astype(int)
    # 1 = Ideomotor, 0 = Sensorimotor

    return df

X = proxy_label(X)
y = X["label"]
X = X.drop(columns=["learning_mode_score", "label"])

#train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.25,
    random_state=RANDOM_STATE,
    stratify=y
)

#preprocessing pipeline
numeric_features = X.columns.tolist()

numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features)
    ]
)

#models
models = {
    "Logistic Regression": LogisticRegression(max_iter=2000),
    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        max_depth=8,
        random_state=RANDOM_STATE,
        class_weight="balanced"
    )
}

results = {}

for name, model in models.items():
    clf = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", model)
    ])

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scores = cross_val_score(clf, X_train, y_train, cv=cv, scoring="roc_auc")

    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    y_prob = clf.predict_proba(X_test)[:, 1]

    results[name] = {
        "cv_auc": scores.mean(),
        "test_auc": roc_auc_score(y_test, y_prob),
        "report": classification_report(y_test, y_pred),
        "confusion_matrix": confusion_matrix(y_test, y_pred),
        "model": clf
    }

#print model results
for name, res in results.items():
    print(f"\n===== {name} =====")
    print("CV AUC:", round(res["cv_auc"], 3))
    print("Test AUC:", round(res["test_auc"], 3))
    print(res["report"])
    print("Confusion Matrix:\n", res["confusion_matrix"])

#feature importance (random forest)
rf_model = results["Random Forest"]["model"]
rf = rf_model.named_steps["classifier"]

importances = rf.feature_importances_
features = X.columns

fi = pd.DataFrame({
    "feature": features,
    "importance": importances
}).sort_values(by="importance", ascending=False)

print("\nFeature Importances:")
print(fi)

#visual analysis
df_plot = X.copy()
df_plot["Learning Mode"] = y.map({0: "Sensorimotor", 1: "Ideomotor"})

#feature distribution by learning mode
for col in X.columns:
    plt.figure(figsize=(6,4))
    sns.kdeplot(
        data=df_plot,
        x=col,
        hue="Learning Mode",
        fill=True,
        common_norm=False,
        alpha=0.4
    )
    plt.title(f"Distribution of {col} by Learning Mode")
    plt.tight_layout()
    plt.show()

#Pairwise feature relationships
sns.pairplot(df_plot, hue="Learning Mode", corner=True,
             plot_kws={"alpha": 0.5})
plt.show()

#Feature importance plot
plt.figure(figsize=(7,4))
sns.barplot(data=fi, x="importance", y="feature")
plt.title("Random Forest Feature Importance")
plt.tight_layout()
plt.show()

# ROC curve-
y_probs = rf_model.predict_proba(X_test)[:, 1]
fpr, tpr, _ = roc_curve(y_test, y_probs)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(5,5))
plt.plot(fpr, tpr, label=f"ROC curve (AUC = {roc_auc:.2f})")
plt.plot([0, 1], [0, 1], linestyle="--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.tight_layout()
plt.show()

#  Confusion matrix
y_pred = rf_model.predict(X_test)
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(4,4))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Sensorimotor", "Ideomotor"],
    yticklabels=["Sensorimotor", "Ideomotor"]
)
plt.xlabel("Predicted")
plt.ylabel("True")
plt.title("Confusion Matrix")
plt.tight_layout()
plt.show()

# Feature correlation matrix
plt.figure(figsize=(7,5))
sns.heatmap(X.corr(), annot=True, cmap="coolwarm", center=0)
plt.title("Feature Correlation Matrix")
plt.tight_layout()
plt.show()
