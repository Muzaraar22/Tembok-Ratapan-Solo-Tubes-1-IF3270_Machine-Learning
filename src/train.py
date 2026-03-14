import numpy as np

from autograd.tensor import Tensor


def _regularization_step(params, l1_lambda=0.0, l2_lambda=0.0):
    reg_loss = 0.0

    for p in params:
        if l1_lambda > 0.0:
            reg_loss += l1_lambda * np.sum(np.abs(p.data))
            p.grad += l1_lambda * np.sign(p.data)

        if l2_lambda > 0.0:
            reg_loss += l2_lambda * np.sum(p.data ** 2)
            p.grad += 2.0 * l2_lambda * p.data

    return reg_loss


def train(
    model,
    X,
    y,
    loss_fn,
    optimizer,
    epochs=100,
    verbose=1,
    l1_lambda=0.0,
    l2_lambda=0.0,
):
    if verbose not in (0, 1):
        raise ValueError("verbose harus 0 atau 1")

    if l1_lambda < 0.0 or l2_lambda < 0.0:
        raise ValueError("l1_lambda dan l2_lambda harus >= 0")

    X = Tensor(X)
    params = model.parameters() if hasattr(model, "parameters") else []
    history = []

    for epoch in range(epochs):
        pred = model.forward(X)
        loss = loss_fn(pred, y)

        data_loss = float(loss.data)

        optimizer.zero_grad()
        loss.backward()

        reg_loss = _regularization_step(params, l1_lambda=l1_lambda, l2_lambda=l2_lambda)
        optimizer.step()

        total_loss = data_loss + reg_loss
        history.append(total_loss)

        if verbose == 1:
            print(
                f"epoch {epoch} | data_loss={data_loss:.6f} "
                f"| reg_loss={reg_loss:.6f} | total_loss={total_loss:.6f}"
            )

    return history