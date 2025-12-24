import numpy as np
def fgsm(name,model,X_s,y,eps=0.1):
    if name=="svm":
        w =model.coef_.ravel()  # (n_features,)
        y_signed = 2*y - 1     # Convert to -1, +1
        grad = -np.outer(y_signed, w)  # Shape (n_samples, n_features)

        # Sign of gradient
        grad_sign = np.sign(grad)

        # Apply perturbation
        X_adv = X_s + eps * grad_sign

        # Re-normalize each row to L1 norm = 1
        abs_sums = np.sum(np.abs(X_adv), axis=1, keepdims=True)
        abs_sums[abs_sums == 0] = 1.0  # prevent division by zero
        X_adv_normed = X_adv / abs_sums

        return X_adv_normed
    