"""SVM and KNN classifiers that use fitted circuit values as features."""
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def train_svm(features, data):
    """Tune an RBF SVM; cross-validation also keeps repeats of a test together."""
    folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
    grid = {"svc__C": [1, 10, 100, 1000], "svc__gamma": [0.001, 0.01, 0.1, 1]}
    search = GridSearchCV(make_pipeline(StandardScaler(), SVC()), grid, cv=folds)
    return search.fit(features, data.label, groups=data.test_id).best_estimator_


def train_knn(features, data, neighbours=5):
    model = make_pipeline(StandardScaler(), KNeighborsClassifier(neighbours))
    return model.fit(features, data.label)
