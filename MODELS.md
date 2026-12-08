# النماذج المدربة

يتضمن المستودع نموذجًا تجريبيًا مدربًا على مجموعة
`sklearn.datasets.load_breast_cancer`.

## إعادة التدريب

```bash
python -m pip install -e .
python examples/train_breast_cancer.py
```

يقارن البرنامج Logistic Regression وSVM وRandom Forest وGradient Boosting
ومدخلاً Ensemble باستخدام التصويت soft، ويختار النموذج الأعلى وفق F1 macro عبر
Cross-Validation.

## الملفات الناتجة

| الملف | الوصف |
|---|---|
| `models/breast_cancer.joblib` | pipeline النهائي للمميزات والمعالجة والتصنيف |
| `models/breast_cancer_metrics.json` | المقاييس ونتائج التحقق ومعلومات النموذج |
| `models/breast_cancer_feature_importance.csv` | أهمية الميزات بطريقة Permutation Importance |

## إعادة استخدام النموذج

```python
from bcpipeline import BinaryClassifier

model = BinaryClassifier.load("models/breast_cancer.joblib")
predictions = model.predict(X_new)
probabilities = model.predict_proba(X_new)
```

ملاحظة: ملف `joblib` يحفظ pipeline النهائي فقط. العتبة المحسّنة موجودة في
`models/breast_cancer_metrics.json` ويجب تطبيقها عند التعامل مباشرةً مع
`probabilities[:, 1]`.
