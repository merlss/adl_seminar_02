1. Use more training data (the most direct fix)
pythonN_TRAIN = 10000   →   N_TRAIN = 30000   # or up to 50000
More examples relative to the encoder's ~1.2M parameters directly reduces overfitting room. Cost: longer ResNet-18/34 feature extraction (one-time, now cached) and slightly longer encoder training.
2. Add weight decay (L2 regularization)
In train.py, train_regressor():
pythonopt = torch.optim.Adam(model.parameters(), lr=lr)
→
pythonopt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
Penalizes large weights, a standard and cheap anti-overfitting tool. Easy to try a few values (1e-5, 1e-4, 1e-3).



3. Increase dropout
In models.py, Encoder:
pythonnn.Dropout(0.2)   →   nn.Dropout(0.4)  # or 0.5
Already wired in, just bump the rate.
4. Reduce model capacity
Shrink the hidden layers so the encoder can't simply memorize:
pythonnn.Linear(feature_dim, 1024), ...
nn.Linear(1024, 512), ...
nn.Linear(512, voxel_dim)
→ e.g.
pythonnn.Linear(feature_dim, 512), ...
nn.Linear(512, 256), ...
nn.Linear(256, voxel_dim)
Fewer parameters, less room to overfit on 10k examples — though this trades off some train-set fit quality too.
5. Early stopping
Track test MSE during training (you already compute regressor_mse for this) and stop once it stops improving, rather than running a fixed 60 epochs regardless. This avoids the case where train MSE keeps dropping past the point where test MSE has plateaued or started rising.
6. Reduce ENC_EPOCHS, as a blunt version of #5
If test MSE bottoms out earlier than epoch 60, just lowering ENC_EPOCHS to that point gets some of early stopping's benefit without the extra tracking code.