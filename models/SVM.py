from sklearn.svm import LinearSVC
def binarySVM(X_train,X_test,y_train,y_test):
    svm = LinearSVC(class_weight='balanced', random_state=31, loss="hinge", fit_intercept=False)
    svm.fit(X_train, y_train)
    y_pred_svm = svm.decision_function(X_test)
    # Convert to class labels using 0 threshold
    y_pred_labels = (y_pred_svm >= 0).astype(int)

    
    return y_pred_svm,y_test,svm


    