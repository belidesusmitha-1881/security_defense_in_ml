from sklearn.metrics import roc_auc_score,accuracy_score,confusion_matrix,classification_report
def evaluate_model(name,y_pred, y_test):
    if name=="SVM":
        roc_auc_svm = roc_auc_score(y_test, y_pred)
        print("SVM ROC-AUC score: {0:.3f}".format(roc_auc_svm))
        
    